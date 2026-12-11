# Lab 1 — GPU Basics (Roofline, Attention, Kernel Fusion)

**Status:** completed — Parts 1–4 on Kaggle T4 (2026-12-10); Part 3.3 + Part 5 (prefill/decode latency, flash-attn) on an A100-80GB (2026-12-11)
**Official material:** https://www.dropbox.com/scl/fi/y2zmly5aoekmsg7jq4954/lab1_gpu_basics.zip (Fall 2026 course page)
**Completed notebooks:** [`lab1.ipynb`](lab1.ipynb) (T4, Parts 1–4, all written answers) · [`lab1-part5-A100.ipynb`](lab1-part5-A100.ipynb) (A100-80GB, the Ampere-only Part 3.3 + Part 5, run end to end with 0 errors)

## Goal

The fundamentals lab of the course, and the heart of the inference-efficiency story: measure latency / MACs / I/O for GEMM and attention by hand, place them on a roofline model, implement scaled-dot-product attention and its MAC/I/O accounting from scratch for a Gemma-3 decoder layer, and use the PyTorch profiler to see kernel fusion (`torch.compile`, CUDA graphs) actually reduce kernel launches. 80 points + 20 bonus; all graded questions answered, all public testcases pass.

## Setup

- **Kaggle, Tesla T4 (15.6 GB)** instead of Colab — Colab quota was reserved for the other labs. The Colab notebook was adapted: Drive mount replaced with a direct fetch of the official Dropbox zip, `gpu_name = "T4"`, and the A100-only cells (Part 3.3 prefill/decode latency; flash-attn install+benchmark) guarded with `%%script` skips so a T4 "run all" completes cleanly. PyTorch 2.11.0+cu130, pinned `transformers==4.57.6` per the handout (newer versions break `utils/config.py`).
- T4 is compute capability 7.5 → no bf16 tensor cores; the notebook auto-selects fp16 for Part 4, and torch's flash SDPA backend is unavailable (see the honest caveat in Bonus 5.2).
- Run executed end to end on Kaggle (48/48 code cells, 0 errors). A first interactive session was killed by Kaggle's 40-minute idle watchdog mid-run; lesson recorded below.

## Results (measured)

**Q1 — why we warm up, and what optimized kernels buy.** Single-shot CUDA-event timing of a 64×64 GEMM: first run **34.07 ms**, subsequent runs ~**18 ms** — the one-time context/kernel-cache cost makes single measurements meaningless. Pure-Python tri-loop GEMM vs `torch.matmul` at N=512: **11.88 s vs 0.16 ms (~74,000×)**.

**Q2 — roofline.** T4 fp32 ridge point = 8.1 TFLOPS / 0.32 TB/s = **25.3 FLOPs/byte**. Square GEMM has AI = N/6 → compute-bound from N ≈ 152; all plotted sizes (1024–8192, AI 171–1365) are deep in the compute-bound region. GEMV has AI ≈ **0.5 regardless of N** → permanently memory-bound; this is the decode regime.

**Q3 — attention accounting on Gemma-3-270M (GQA).** Scratch SDPA matches `F.scaled_dot_product_attention`; MAC testcase `calc_attn_mac(1,4,173,256,128) = 45,350,912` passes. MLP arithmetic intensity measured with the lab's own formulas: decode (L=1) AI = **1.0 / 3.9 / 14.9 / 49.3** at B = 1/4/16/64 — batching linearly amortizes the weight read; prefill (B=32) AI = **194 → 215** for L = 64 → 4096, saturating at 6DI/(16I+6D) ≈ 215. Same layer, same weights: prefill compute-bound, decode memory-bound (T4 fp16 ridge = 203.1 FLOPs/byte printed by the roofline cell).

**Q4 — kernel fusion, observed in the profiler.** Hand-written tanh-GeLU **0.334 ms** vs PyTorch fused **0.051 ms (6.5×)** on 1M fp32 elements: ~8 elementwise kernel launches per call vs 1. `torch.compile` on the Gemma MLP fuses the elementwise tail into a single `triton_poi_fused__unsafe_view_gelu_mul` kernel (~3.1 ms → ~1.8 ms) while the GEMMs are untouched (`Not enough SMs to use max_autotune_gemm` on Turing) — on GEMM-dominated blocks the compile win is the cheap ops, not the matmuls. CUDA-graph mode shows `cudaGraphLaunch` replacing per-kernel launches (Bonus 4.4.2); decode-step profile of the full decoder layer completed as Bonus 4.2.

**Part 3.3 — prefill vs decode latency (A100-80GB, Gemma-3 decoder layer, batch 8, seq 4096, bf16).** Mean per-call latency over 100 timed CUDA-event iterations: prefill **0.754 s**, decode **without** KV cache **0.133 s**, decode **with** KV cache **0.043 s** → the KV cache gives a **3.09× decode speedup** by not recomputing attention over the full prefix every step. Prefill is the expensive one-off (it runs the whole context); decode-with-cache is the cheap per-token steady state.

**Part 5 — Flash Attention vs SDPA (A100-80GB, flash-attn 2.8.3, 16 heads, head-dim 128, fp16).** The O(N²) memory wall measured directly first: SDPA peak memory 1.19 GB @ 4096 → 4.48 GB @ 8192 → 17.49 GB @ 16384 → **69.30 GB @ 32768** (≈ 87% of the 80 GB card; next doubling OOMs). Then flash-vs-standard:

| seq_len | SDPA (ms) | Flash (ms) | Speedup | SDPA mem (GB) | Flash mem (GB) |
|---|---|---|---|---|---|
| 256 | 0.302 | 0.340 | 0.89× | 0.059 | 0.059 |
| 512 | 0.307 | 0.334 | 0.92× | 0.080 | 0.080 |
| 1024 | 0.266 | 0.227 | 1.18× | 0.145 | 0.078 |
| 2048 | 0.758 | 0.306 | 2.48× | 0.374 | 0.105 |
| 4096 | 3.218 | 0.737 | 4.37× | 1.238 | 0.164 |
| 8192 | 13.381 | 2.632 | **5.08×** | 4.576 | **0.282** |

Flash wins more as N grows (it is marginally *slower* at N≤512, where launch overhead dominates) and holds memory nearly flat — **16× less peak memory at N=8192** (4.58 → 0.28 GB) because it never materializes the N×N score matrix. The profiler confirms the mechanism: SDPA launches **27 CUDA kernels**, fused flash just **6** (21 fewer launches). Full written analysis in Bonus 5.1 / 5.2 of `lab1-part5-A100.ipynb`.

(For contrast, the earlier T4 run measured the same O(N²) wall hitting **OOM at 16384** on its 16 GB, and torch's SDPA falling back to a 120-kernel path with no real flash backend on Turing — which is exactly why Part 5 needed Ampere.)

## What I learned

- **The bottleneck is a property of the shapes, not the layer.** The identical MLP flips from compute-bound (prefill, AI ~215) to memory-bound (decode, AI ~1) purely because L goes to 1. Batch size is the lever that buys decode bandwidth back — measured, not asserted.
- **Kernel count is a first-class performance metric.** The 6.5× GeLU gap is fully explained by 8-vs-1 kernel launches re-reading HBM, and `torch.compile`'s benefit on this GPU is precisely the fusion of those launches.
- **Report what the hardware actually did.** On Turing, "flash attention" via torch silently falls back to a slower many-kernel path — a result that looks wrong until you know the backend matrix. Recording the caveat is worth more than a prettier number.
- Ops: Kaggle's idle watchdog ignores scrolling — only real console/cell activity counts; and Kaggle batch ("Save & Run All") queues can exceed 2.5 h while an interactive session starts in minutes.

## Evidence

- Executed notebooks with all outputs: [`lab1.ipynb`](lab1.ipynb) (Parts 1–4, 48/48 code cells, 0 errors, Kaggle T4, 2026-12-10) and [`lab1-part5-A100.ipynb`](lab1-part5-A100.ipynb) (full notebook re-run on A100-80GB, 0 errors, 2026-12-11, carrying the live Part 3.3 + Part 5 cells).
- Key measured lines (T4): single-shot runs (cell 12), tri-loop vs matmul latencies (cell 18), ridge point 203.1 (cell 57), GeLU latencies (cell 81), fused triton kernel in compiled profile (cell 91).
- Key measured lines (A100): prefill/decode latency (cells 52–54), SDPA peak-memory O(N²) scan to 69.30 GB (cell 99), flash-vs-SDPA speedup + memory table (cell 104), kernel-count 27 vs 6 (cell 106).
- Solutions were validated on CPU against the notebook's public testcases before the GPU run (gemm ≈ A@B, MAC/IO exact values, SDPA ≈ torch reference, GeLU ≈ torch tanh-GeLU).
