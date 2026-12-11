# Lab 4 — Quantization (AWQ)

**Status:** completed (2026-12-11)
**Official material:** https://colab.research.google.com/drive/1r26Togpim59OcHDCD2UInWYQZKz6_wSO (Fall 2026 course page)
**Completed notebook:** [`lab4.ipynb`](lab4.ipynb) (full, with figures + outputs + written answers)
**Reproducible copy:** [`lab4-kaggle.ipynb`](lab4-kaggle.ipynb) (<1 MB, figures stripped — for Kaggle Link-import)
**Platform:** Kaggle, Tesla T4, Internet ON

## Abstract

Squeeze OPT-1.3B from fp32 into 3-bit weights — **10.2× smaller, 5043 → 495 MiB** —
and watch what decides whether the result is a language model or a word salad. Naive
3-bit: PPL **121.90**, destroyed. Keep just the right 1% of channels in fp16: **17.15**,
alive. Keep a *random* 1% instead: **123.92** — no help at all. The lab's one-line
thesis, measured three ways: **the bits you don't quantize matter more than the ones
you do** — and "which bits" is decided by activations, not weights. AWQ is that
sentence turned into an algorithm, and its auto-search lands at **17.92** without
touching a single fp16 exception.

## 1. Goal

Build quantization from the integer arithmetic up: linear quantize/dequantize kernels,
per-channel scales, a fully-quantized INT8 linear layer — then go to 3-bit weight-only
and reproduce the AWQ result chain: naive fails, salient-protection recovers, random
protection proves the mechanism, scale-up replaces mixed precision, auto-search makes
it automatic. 6 questions (100 pts).

## 2. Method — the problems, and what each one actually teaches

**The quantize kernel.** The entire field in two lines — map floats onto a uniform
integer grid, then clamp to the representable range:

```python
zeros = (-torch.round(min_val / scales)).clamp_(0, max_int)
w = torch.clamp(torch.round(w / scales) + zeros, 0, max_int)
```

Everything that follows — group size, per-channel scales, saliency — is a fight over
one quantity hidden in these lines: the step size Δ. Bigger Δ, coarser grid, more
rounding error. The group's *maximum* weight sets Δ for everyone in the group. Hold
that thought; it becomes the U-curve.

**The quantized INT8 linear layer.** Integer GEMM with the scales folded back at the
end — `test_linear_quantize()` and `test_quantized_fc()` both report "Test passed."
This is the part that makes the memory savings *executable* rather than theoretical.

**Salient-channel protection.** Find the ~1% of weight channels that matter most and
keep them in fp16. The selection line is the entire AWQ insight:

```python
_, outlier_indices = torch.topk(importance, n_outlier)   # importance = activation scale
```

`importance` comes from **activations**, not weights — the channels that get
multiplied by big inputs are the ones that can't afford rounding error. Q5.2 is the
control experiment: protect a *random* 1% instead, get 123.92, prove it was never
about "some channels in fp16."

**The scale-up trick.** Mixed precision is ugly to deploy, so: multiply a salient
channel's weights by s before quantizing (its quant error shrinks by s), divide the
corresponding activations by s (the math is unchanged). Free lunch? Only until the
scaled weight becomes its group's new maximum — then Δ grows and *everyone else* in
the group quantizes worse. Hence the sweep in Q6.2, and the U.

**AWQ auto-scale.** Stop hand-picking s. Grid-search a per-channel exponent over the
activation scale and keep whatever minimizes the layer's output error:

```python
scales = s_x.pow(ratio)        # ratio swept over a grid
# keep the scales with minimal output MSE -> best_scales
```

That is the entire algorithm: the saliency principle, automated per layer, no fp16
exceptions left in the model.

## 3. Setup

- **Kaggle, T4, Internet ON** (downloads OPT-1.3B + WikiText-2 + the calibration split
  at runtime). OPT-1.3B is ungated — no token needed.
- Two **environment/version fixes**, neither a logic change (both committed with their
  reasoning):
  - `wikitext` → `Salesforce/wikitext` — newer `huggingface_hub` requires namespaced
    dataset ids.
  - `torch_dtype=torch.float32` on all 7 model loads — newer `transformers` defaults
    to fp16 on GPU, but the lab's `linear_quantize` asserts fp32 and the whole
    integer-quantization contract is built on it. (Confirmed: the fp16 default is
    exactly what fired the `AssertionError` before the fix.)
- Kaggle's Link-import caps sources at 1 MB, so three embedded figures were stripped
  for the run copy (`lab4-kaggle.ipynb`) and re-embedded in `lab4.ipynb`.

## 4. Results (measured)

Baseline fp32 OPT-1.3B: **PPL 14.47**, 5043.73 MiB. Every 3-bit variant below is
**495.06 MiB (10.2× smaller)** — the only thing that changes is *which* 3-bit scheme:

| Experiment | Size | WikiText PPL |
|---|---|---|
| FP32 baseline | 5043.73 MiB | 14.47 |
| Naive 3-bit, group 128 | 495.06 MiB | **121.90** (destroyed) |
| 3-bit + **random** 1% channels in FP16 (Q5.2) | 495.06 MiB | 123.92 (no help) |
| 3-bit + **salient** 1% channels in FP16 (Q5.1) | 495.06 MiB | **17.15** |
| 3-bit + salient scale-up, s=2 (Q6.1) | 495.06 MiB | **18.93** |
| 3-bit + **AWQ auto-scale search** (Q6.3) | 495.06 MiB | **17.92** |

**Q6.2 scale-factor sweep** (3-bit, group 128, salient scale-up):

| scale_factor | PPL |
|---|---|
| 1 | 121.90 |
| 2 | **18.93** (minimum) |
| 3 | 19.25 |
| 4 | 21.26 |

A clean U: a cliff from s=1 to s=2, then the slow climb as Δ-damage overtakes
protection.

## 5. Analysis

Three numbers tell the story, and the third is the subtle one.

- **121.90 → 17.15.** One percent of channels in fp16 is the difference between a
  broken model and a usable one. At 3 bits, quality doesn't degrade gracefully — it
  falls off a cliff, and the cliff edge is defined by a handful of channels.
- **123.92 vs 17.15.** The control experiment, and my favorite result in the lab:
  random protection does *nothing*. So the recovery was never about having fp16
  islands — it's about activation-weighted saliency, specifically. This is Lab 2's
  Wanda lesson wearing a different coat: there, activations decided what not to
  *prune*; here, what not to *quantize*. One principle, two compression methods.
- **The U-curve (18.93 at s=2).** Scaling a salient channel up divides its error by s
  — until the scaled weight becomes its group's maximum, at which point the group's
  step size Δ grows and every *other* weight pays for one channel's protection. The
  optimum is a negotiation between one channel's safety and its group's precision.
  AWQ's auto-search (17.92) finds that negotiation per layer, automatically, and lands
  between hand-picked s=2 (18.93) and the mixed-precision upper bound (17.15) —
  nearly all of the benefit, none of the deployment ugliness.

## 6. Lessons learned

- **Version drift is a real experimental variable.** The fp16-default change in newer
  `transformers` fired an assert deep in the lab's kernels; the namespaced dataset id
  broke the data load. Both fixes are honest adaptations, committed with reasoning —
  "it works on the 2024 runtime" is not reproducibility.
- The group maximum governs everyone's step size — so one protected outlier can
  silently tax 127 neighbors. Quantization quality is a *group* property, which is
  why group size and scale choice interact.
- Ops: when a platform caps notebook size (Kaggle Link-import, 1 MB), keep a stripped
  run copy and a full archival copy, and say which is which in the repo.

## 7. Evidence

- Every number above is a preserved cell output in [`lab4.ipynb`](lab4.ipynb): fp32
  baseline (cell 14), `test_linear_quantize` (26), `test_quantized_fc` (55), naive
  3-bit (65), salient-FP16 (72), random-FP16 (75), scale-up s=2 (84), AWQ auto-scale
  (89). The Q6.2 sweep was measured by re-running the scale-up cell at s = 1…4 in the
  same T4 session.
- Written answers to Q5.3 (why salient channels matter) and Q6.2 (the U-curve) are in
  the notebook's "Your Answer" cells, each citing these measured values.
- The two environment fixes are version adaptations, not corrections to the lab's
  method; the solution code honors the lab's fp32 integer-quantization contract.
