# Lab 2 — Pruning

**Status:** completed (2026-12-09)
**Official material:** https://colab.research.google.com/drive/1-HEcO8qxlbOgccAg6TyuDTOqWt1Jx45W (Fall 2026 course page)
**Completed notebook:** [`lab2_pruning.ipynb`](lab2_pruning.ipynb)
**Platform:** Google Colab, Tesla T4

## Abstract

Pruning sounds like it's about how much you cut. This lab's data says otherwise:
**it's about knowing what not to cut.** On Gemma-3-270M over WikiText-2, a
pruned-then-finetuned model *beats its own dense baseline* (PPL **47.31 vs 53.36**);
at the identical 30% channel sparsity, choosing importance by weight magnitude
**destroys the model** (PPL 25 million) while Wanda's activation-aware score keeps it
alive (110.99 → 46.69 after 25 finetune steps) — same ratio, different criterion,
opposite outcomes. And the latency benchmark lands the Lab 1 roofline in practice:
latency fell **faster than MACs** (−35.67% vs −29.98%) because these GEMMs pay in
bytes, not math.

## 1. Goal

Three questions, each answered by measurement: how much unstructured sparsity does
each layer tolerate (and can a short finetune recover it)? Does weighting importance
by activations actually matter, or is |w| enough? And when pruning is *structured* —
whole channels, real smaller matrices — what does it buy in wall-clock, not just in
MAC bookkeeping? 11 questions; five are code.

## 2. Method — the problems, and what each one actually teaches

**The magnitude-pruning kernel.** Build a mask that zeros the smallest-|w| fraction of
a tensor. The whole kernel is an order statistic:

```python
threshold = importance.view(-1).kthvalue(num_zeros).values
mask = torch.gt(importance, threshold)
```

`kthvalue` is the exact tool: it *is* the k-th smallest element, O(n) selection
instead of sorting everything, deterministic at the boundary. Passes both public
tests (0.75 sparsity, and the 0.6 / 10-nonzeros case).

**The sensitivity scan.** Prune one layer at a time, sweep its sparsity 0.4→0.8,
watch PPL. The scan is what justifies non-uniform sparsity: some layers shrug at 80%,
one melts down at 40. You don't negotiate with Layer 17 (see Results); you prune
around it.

**The Wanda mask.** Wanda's one idea: a small weight that multiplies a huge activation
is not a small weight. Score = |W| × the calibrated activation norm of the input
column, pruned **per output row**:

```python
importance = W.abs().float() * col_norm.view(1, -1)        # |W| * ||X||
_, prune_idx = torch.topk(importance, k=num_prune, dim=1, largest=False)
mask = torch.ones_like(W, dtype=torch.bool).scatter_(1, prune_idx, False)
```

Per-row (`dim=1`) matters: every output neuron keeps its own budget of surviving
inputs, as the paper specifies — a global threshold would let a few rows absorb all
the damage. Activation norms come from forward hooks over 128 calibration samples.
No gradients, no finetuning, and it still beats magnitude by five orders of magnitude
in the structured test below.

**Channel importance, two ways.** For structured pruning of the MLP's hidden
dimension: the *magnitude* criterion scores a hidden channel by the norm of the
`down_proj` column that consumes it; the *Wanda* criterion weights that same norm by
the channel's calibrated activation. Cut the bottom 30%, rebuild genuinely smaller
dense layers, benchmark for real.

## 3. Setup

- Google Colab, T4. The handout pins runtime 2025.10, which Colab has retired; ran on
  2026.01 with no compatibility issues.
- Gemma-3-270M is gated: Google license accepted on HF, read-only token via Colab
  Secrets (`HF_TOKEN`) — never in a cell, which is why this notebook is publishable
  as-is.
- One free-tier disconnect killed the first run mid-way; the rerun completed in one
  pass.

## 4. Results (measured)

Dense baseline: **PPL 53.36**, 1022.71 MiB (fp32).

| Experiment | Size | PPL |
|---|---|---|
| Dense Gemma-3-270M | 1022.71 MiB | 53.36 |
| Fine-grained magnitude, per-layer sparsities from the scan | 906.91 MiB (88.68%) | 414.74 → **47.31 after 30 finetune steps** (beats dense) |
| Wanda unstructured @ uniform 60%, **no finetune** | — | 116.25 |
| Channel pruning 30%, magnitude criterion | 70% neurons kept | **25,447,348** (destroyed) |
| Channel pruning 30%, Wanda criterion | 70% neurons kept | 110.99 → **46.69 after 25 steps** |

Sensitivity scan (18 FFN layers, sparsity 0.4→0.8): most sensitive **Layer 17**
(60.00→141.53), then Layer 3 (113.61) and Layer 0 (103.62); most relaxed Layer 7
(52.32→54.18).

Latency, MLP of layer 2, batch 128×128 on T4:

| Metric | Original | Pruned (30% channels) | Reduction |
|---|---|---|---|
| Latency | 48.939 ms | 31.480 ms | **35.67%** |
| MACs | 64,458.06 M | 45,133.23 M | 29.98% |
| Params | 3.93 M | 2.75 M | 29.98% |

All five code solutions pass the lab's public tests.

## 5. Analysis

Three numbers carry the whole lab, and they're worth reading twice.

- **47.31 < 53.36.** A pruned model beat the dense model it was cut from. The 30-step
  finetune acts as light domain adaptation on WikiText, so "pruning always costs
  quality" is simply false at moderate sparsity. Compression can be a free lunch —
  occasionally, and you only find out by measuring.
- **25,447,348 vs 110.99.** Identical sparsity, identical layers — the *only*
  difference is the importance criterion, and one of the two models is a smoking
  crater. Magnitude is blind to Gemma's activation outliers: it happily amputates
  small weights that multiply huge inputs. Wanda's |W|·‖X‖ sees them. **The criterion,
  not the ratio, is what kills a model** — and the same insight returns in Lab 4
  wearing a different coat, as AWQ: there it decides which weights to protect from
  quantization, here which to keep from the knife.
- **35.67% > 29.98%.** Latency fell *faster* than compute. That's not a bonus, it's
  Lab 1's roofline cashing a check: these MLP GEMMs are bandwidth-bound on a T4, so
  channel pruning's real payment is bytes, and bytes are what the hardware charges for.

## 6. Lessons learned

- Sensitivity is wildly non-uniform (141.53 vs 54.18 at the same sparsity, Layer 17 vs
  Layer 7). Uniform-sparsity pruning leaves quality on the table; scan first, then cut.
- Unstructured sparsity shrinks the model on paper and changes nothing in dense-GEMM
  latency. Only the structured prune moved the clock. **Sparsity you cannot execute is
  bookkeeping, not speed.**
- Secrets hygiene is free when you do it from the start: the gated-model token lived
  in Colab Secrets, so publishing this notebook needed zero redaction.

## 7. Evidence

- Every number above is a preserved cell output in
  [`lab2_pruning.ipynb`](lab2_pruning.ipynb): dense baseline (cell 44), sensitivity
  scan (51), fine-grained before/after (54/56), Wanda unstructured (58), structured
  comparison (62), MACs (63), finetune recovery (65), latency table (66).
- Written answers to all 11 questions are in the notebook's "Your Answer" cells, each
  citing these measured values.
