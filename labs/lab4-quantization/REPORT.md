# Lab 4 — Quantization (AWQ)

**Status:** completed (2026-12-11)
**Official material:** https://colab.research.google.com/drive/1r26Togpim59OcHDCD2UInWYQZKz6_wSO (Fall 2026 course page)
**Completed notebook:** [`lab4.ipynb`](lab4.ipynb) (full, with figures + outputs + written answers)
**Reproducible copy:** [`lab4-kaggle.ipynb`](lab4-kaggle.ipynb) (<1 MB, figures stripped, clean — for Kaggle Link-import)

## Goal

Quantize a real LLM — **OPT-1.3B** on WikiText-2 — from the mechanics of integer arithmetic up to a state-of-the-art weight-only method. Implement linear quantization (per-tensor and per-channel), build a fully-quantized INT8 linear layer, then move to 3-bit weight-only quantization and show why naive 3-bit destroys the model while **AWQ (activation-aware weight quantization)** recovers almost all of it. 6 questions (100 pts); the code questions are the quantize/dequantize kernels, the per-channel scale, the quantized FC forward, the salient-channel protection, the scale-up trick, and the AWQ auto-scale search.

## Setup

- **Kaggle, T4 GPU, Internet ON** (downloads OPT-1.3B + WikiText-2 + the calibration split at runtime). OPT-1.3B is ungated — no HF token needed.
- Two **environment/version** fixes were required; neither is a logic change to the lab solutions:
  - WikiText dataset id: newer `huggingface_hub` requires a `namespace/name` repo id, so `wikitext` → `Salesforce/wikitext`.
  - Model dtype: newer `transformers` loads fp16 on GPU by default under `device_map="auto"`, but the lab's `linear_quantize` asserts `fp_tensor.dtype == torch.float` and the per-channel visualization quantizes the live model weights. Added `torch_dtype=torch.float32` to all 7 model loads so the FP32 assumption the lab is built on holds. (Confirmed: the fp16 default is exactly what triggered an `AssertionError` in the weight-distribution cell before the fix.)
- Source size: the Kaggle Link-import path caps the notebook at 1 MB, so three embedded figures were stripped for the run copy and re-embedded in `lab4.ipynb`.

## Results (measured)

Baseline FP32 OPT-1.3B: **PPL 14.47**, 5043.73 MiB. 3-bit weight-only (group size 128) brings every quantized variant to **495.06 MiB (~10.2× smaller)**; the only thing that changes between the experiments below is *which* 3-bit scheme is used.

| Experiment | Size | WikiText PPL |
|---|---|---|
| FP32 baseline | 5043.73 MiB | 14.47 |
| Naive 3-bit, group 128 | 495.06 MiB | **121.90** (destroyed) |
| 3-bit + **random** 1% channels kept in FP16 (Q5.2) | 495.06 MiB | 123.92 (no help) |
| 3-bit + **salient** 1% channels kept in FP16 (Q5.1) | 495.06 MiB | **17.15** |
| 3-bit + salient scale-up, s=2 (Q6.1) | 495.06 MiB | **18.93** |
| 3-bit + **AWQ auto-scale search** (Q6.3) | 495.06 MiB | **17.92** |

Unit tests pass: `test_linear_quantize()` and `test_quantized_fc()` both report "Test passed."

**Q6.2 scale-factor sweep** (3-bit, group 128, salient scale-up):

| scale_factor | PPL |
|---|---|
| 1 | 121.90 |
| 2 | **18.93** (minimum) |
| 3 | 19.25 |
| 4 | 21.26 |

A clean U-curve: sharp drop from s=1 to s=2, then a steady rise.

## What I learned

Three numbers tell the story. First, **121.90 → 17.15**: at 3 bits, keeping just the top ~1% of weight channels (those multiplied by the largest activations) in FP16 is the difference between a broken model and a usable one — the bits you *don't* quantize matter far more than the ones you do. Second, **123.92 vs 17.15**: protecting a *random* 1% does nothing, so it is activation-weighted saliency, not merely "some channels in FP16," that carries the recovery — this is the whole insight behind AWQ. Third, the **U-curve (18.93 at s=2)**: scaling a salient channel up divides its quant error by s, but only until the scaled weight becomes its group's maximum — past that point the group's step size Δ grows and *every other* weight in the group quantizes worse, so error turns back up. AWQ's auto-scale search (17.92) just finds that per-layer sweet spot automatically, landing between the hand-picked s=2 (18.93) and the salient-FP16 upper bound (17.15).

## Evidence

- Every number above is a preserved cell output in [`lab4.ipynb`](lab4.ipynb): FP32 baseline (cell 14), `test_linear_quantize` (26), `test_quantized_fc` (55), naive 3-bit (65), salient-FP16 (72), random-FP16 (75), scale-up s=2 (84), AWQ auto-scale (89). The Q6.2 sweep values were measured by re-running the scale-up cell at s = 1, 2, 3, 4 on the same T4 session.
- Written answers to Q5.3 (why salient channels matter) and Q6.2 (the U-curve) are in the notebook's "Your Answer" cells, each citing these measured values.
- The two environment fixes are honest version/runtime adaptations, not corrections to the lab's method; the solution code matches the lab's intended FP32 integer-quantization contract.
