# Lab 1 — GPU Basics (Roofline, Attention, Kernel Fusion)

**Status:** completed — Parts 1–4 on Kaggle T4 (2026-12-10); Part 3.3 + Part 5 (prefill/decode latency, flash-attn) on an A100-80GB (2026-12-11)
**Official material:** https://www.dropbox.com/scl/fi/y2zmly5aoekmsg7jq4954/lab1_gpu_basics.zip (Fall 2026 course page)
**Completed notebooks:** [`lab1.ipynb`](lab1.ipynb) (T4, Parts 1–4, all written answers) · [`lab1-part5-A100.ipynb`](lab1-part5-A100.ipynb) (A100-80GB, the Ampere-only Part 3.3 + Part 5, 0 errors)
**Platforms:** Kaggle T4 (Turing, 16 GB) + rented A100-SXM4-80GB (Ampere)

## Abstract

This lab is built around one idea: **nothing on a GPU is slow for mysterious reasons —
it is slow in exactly one of two ways**, starved for math or starved for bytes, and a
single division (FLOPs over bytes moved) tells you which. Everything here is that
division, applied and then verified by measurement: a pure-Python GEMM pays **~74,000×**
for ignoring the hardware; the *same* MLP flips from compute-bound to memory-bound
purely because its input shape changed (prefill vs decode, AI 215 → 1.0); a KV cache
buys back **3.09×** of decode latency; and FlashAttention beats standard attention by
**5.08× at N=8192 with 16× less memory** — not by doing less math, but by moving fewer
bytes. The O(N²) wall is not quoted from the paper; it is measured, up to **69.3 GB**
on an 80 GB card.

## 1. Goal

Learn to do the accounting before touching the profiler: count MACs and bytes for GEMM
and attention by hand, derive arithmetic intensity, place each operator on the
roofline — then check every prediction with CUDA-event timings and the PyTorch
profiler, implementing scaled-dot-product attention from scratch along the way.
80 points + 20 bonus; all graded questions answered, all public testcases pass.

## 2. Method — the problems, and what each one actually teaches

**Timing a GPU without lying to yourself.** CUDA kernels launch asynchronously —
`time.time()` around a kernel measures the *launch*, not the work. So the harness uses
events stamped on the GPU's own timeline, synchronized before reading, after a warmup
that absorbs one-time setup:

```python
start.record(); fn(*args, **kwargs); end.record()
torch.cuda.synchronize()
times.append(start.elapsed_time(end))
```

The warmup isn't a superstition, it's measured: first run 34.07 ms, every run after
~18 ms. Single measurements of GPUs are fiction.

**The tri-loop GEMM.** Three nested Python loops — deliberately the slowest correct
matmul you can write — to put a number on what optimized kernels are worth:
**11.88 s vs 0.16 ms** at N=512. You read "~74,000×" differently once you've waited
those 12 seconds yourself.

**Roofline accounting.** FLOPs = 2·MACs by hand; bytes = every tensor read plus
written, at its dtype width. Two formulas then explain most of LLM inference before
any measurement: square GEMM has AI = N/6 — compute-bound almost immediately — while
GEMV sits at AI ≈ 0.5 **forever**, no matter how big the matrix. Prefill is GEMM-land,
decode is GEMV-land. That asymmetry is the entire reason inference engines exist.

**SDPA from scratch.** Four lines — scale, QKᵀ, softmax, ×V — with torch's own
implementation as the correctness oracle, and a MAC-accounting testcase
(`calc_attn_mac(1,4,173,256,128) = 45,350,912`) that pins the arithmetic down to the
GQA head-sharing factor. If your count is off by one head group, this test knows.

**Fusion, seen rather than believed.** A hand-written tanh-GeLU costs ~8 elementwise
kernel launches per call; PyTorch's fused one costs 1. Then `torch.compile` on the
Gemma MLP, reading the profiler to see *which* kernels fused (the elementwise tail,
into one triton kernel) and which didn't (the GEMMs — Turing lacks the SMs for
autotuned matmuls, and the profiler says so out loud).

**The A100 part.** Prefill vs decode on a real Gemma-3 decoder layer with and without
a KV cache; the SDPA peak-memory sweep until the O(N²) wall; `flash_attn_func` vs SDPA
at matched shapes; kernel counts for both attention paths. flash-attn needs sm_80+, so
these cells ran on a rented A100-80GB — the full notebook re-executed there headless,
109 cells, 0 errors.

## 3. Setup

- **Kaggle, Tesla T4 (15.6 GB)** for Parts 1–4 — Colab quota was reserved for the
  other labs. Adaptations: Drive mount replaced with a direct fetch of the official
  Dropbox zip, `gpu_name = "T4"`, A100-only cells guarded so a T4 "run all" completes
  cleanly. PyTorch 2.11.0+cu130, pinned `transformers==4.57.6` per the handout.
- T4 is compute capability 7.5: no bf16 tensor cores (the notebook auto-selects fp16
  for Part 4) and no flash SDPA backend — the honest caveat that forced the A100 trip.
- **RunPod A100-SXM4-80GB** for Part 3.3 + Part 5: bare PyTorch 2.8.0+cu128 image;
  installed `transformers==4.57.6` + matplotlib/pandas and `flash-attn 2.8.3`
  (prebuilt wheel), roofline key set to `"A100"` (2.0 TB/s, the 80 GB SXM part),
  executed headless with `jupyter nbconvert --execute`.

## 4. Results (measured)

**Warmup and the cost of Python.** Single-shot 64×64 GEMM: **34.07 ms** first run,
~**18 ms** after. Tri-loop vs `torch.matmul` at N=512: **11.88 s vs 0.16 ms (~74,000×)**.

**Roofline.** T4 fp32 ridge point = 8.1 TFLOPS / 0.32 TB/s = **25.3 FLOPs/byte**.
Square GEMMs from 1024 to 8192 sit at AI 171–1365 — deep in compute-bound territory.
GEMV: AI ≈ **0.5**, permanently memory-bound. This is the decode regime.

**Attention accounting on Gemma-3-270M (GQA).** Scratch SDPA matches
`F.scaled_dot_product_attention`; the MAC testcase passes. The MLP's arithmetic
intensity, measured with the lab's own formulas: decode (L=1) AI = **1.0 / 3.9 / 14.9
/ 49.3** at batch 1/4/16/64 — batching linearly amortizes the weight read; prefill
(B=32) AI = **194 → 215** for L = 64 → 4096, saturating at ≈ 215. Same layer, same
weights: prefill compute-bound, decode memory-bound (T4 fp16 ridge = 203.1).

**Fusion in the profiler.** Hand-written tanh-GeLU **0.334 ms** vs PyTorch fused
**0.051 ms (6.5×)** on 1M elements — fully explained by 8 launches vs 1.
`torch.compile`: elementwise tail fused into one `triton_poi_fused…gelu_mul` kernel
(~3.1 → ~1.8 ms), GEMMs untouched. CUDA-graph mode shows `cudaGraphLaunch` swallowing
the per-kernel launches (Bonus 4.4.2).

**Part 3.3 — prefill vs decode (A100-80GB, Gemma-3 decoder layer, batch 8, seq 4096,
bf16).** Mean over 100 timed iterations: prefill **0.754 s**; decode without KV cache
**0.133 s**; decode with KV cache **0.043 s** → **3.09×** for remembering what you
already computed.

**Part 5 — FlashAttention vs SDPA (A100-80GB, flash-attn 2.8.3, 16 heads, head-dim
128, fp16).** First the wall: SDPA peak memory 1.19 GB @ 4096 → 4.48 @ 8192 → 17.49 @
16384 → **69.30 GB @ 32768** — 87% of the card, and the next doubling OOMs. Then the
head-to-head:

| seq_len | SDPA (ms) | Flash (ms) | Speedup | SDPA mem (GB) | Flash mem (GB) |
|---|---|---|---|---|---|
| 256 | 0.302 | 0.340 | 0.89× | 0.059 | 0.059 |
| 512 | 0.307 | 0.334 | 0.92× | 0.080 | 0.080 |
| 1024 | 0.266 | 0.227 | 1.18× | 0.145 | 0.078 |
| 2048 | 0.758 | 0.306 | 2.48× | 0.374 | 0.105 |
| 4096 | 3.218 | 0.737 | 4.37× | 1.238 | 0.164 |
| 8192 | 13.381 | 2.632 | **5.08×** | 4.576 | **0.282** |

The profiler shows the mechanism in one line: SDPA launches **27 CUDA kernels**, flash
launches **6**. Written analysis in Bonus 5.1 / 5.2 of `lab1-part5-A100.ipynb`.

(The earlier T4 run hit the same O(N²) wall at **16384 on its 16 GB**, and torch's
"flash" backend on Turing silently fell back to a 120-kernel path — which is exactly
why Part 5 needed Ampere, and why I rented one instead of reporting the fallback as if
it were flash.)

## 5. Analysis

- **The bottleneck is a property of the shapes, not the layer.** The identical MLP
  flips from compute-bound to memory-bound because L went to 1. Nobody rewrote the
  layer; the *workload* changed regime. Batch size is the lever that buys decode
  bandwidth back — measured, not asserted.
- **Flash's crossover is itself a roofline lesson.** Below N=512 flash is marginally
  *slower* (0.89×) — launch overhead dominates while the avoidable traffic is still
  tiny. The speedup then grows monotonically, because SDPA's HBM traffic grows O(N²)
  against flash's O(N). The memory column is the stronger result anyway: near-flat vs
  quadratic. Flash doesn't do less math — it refuses to write the N×N matrix to HBM.
- **Kernel count is a first-class metric.** The GeLU's 6.5× is 8-vs-1 launches; flash's
  win is 27-vs-6; `torch.compile`'s entire benefit on this GPU is launch fusion. Three
  results, one mechanism.

## 6. Lessons learned

- **Report what the hardware actually did.** Turing's "flash attention" is a silent
  fallback to a slower path — a result that looks wrong until you know the backend
  matrix. Recording the caveat and then renting the right GPU beats publishing a
  prettier, falser number.
- **A bare GPU image is not a notebook environment.** RunPod's PyTorch image ships
  without matplotlib/pandas/transformers and PEP 668 blocks naive pip — budget setup
  time before assuming "upload and run" works.
- Ops: Kaggle's idle watchdog ignores scrolling (only real cell activity counts);
  Kaggle's batch queue can exceed 2.5 h while an interactive session starts in
  minutes; headless `nbconvert --execute` over SSH beats babysitting a browser tab.

## 7. Evidence

- Executed notebooks with all outputs: [`lab1.ipynb`](lab1.ipynb) (48/48 code cells,
  0 errors, Kaggle T4) and [`lab1-part5-A100.ipynb`](lab1-part5-A100.ipynb) (full
  re-run on A100-80GB, 0 errors).
- Key measured lines (T4): single-shot runs (cell 12), tri-loop vs matmul (cell 18),
  ridge point 203.1 (cell 57), GeLU latencies (cell 81), fused triton kernel (cell 91).
- Key measured lines (A100): prefill/decode latency (cells 52–54), O(N²) scan to
  69.30 GB (cell 99), flash-vs-SDPA table (cell 104), kernel counts 27 vs 6 (cell 106).
- Solutions were validated on CPU against the public testcases before any GPU run
  (gemm ≈ A@B, MAC/IO exact values, SDPA ≈ torch reference, GeLU ≈ torch tanh-GeLU).
