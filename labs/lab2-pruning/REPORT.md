# Lab 2 — Pruning

**Status:** completed (2026-12-09)
**Official material:** https://colab.research.google.com/drive/1-HEcO8qxlbOgccAg6TyuDTOqWt1Jx45W (Fall 2026 course page)
**Completed notebook:** [`lab2_pruning.ipynb`](lab2_pruning.ipynb)

## Goal

Prune a real LLM — **Gemma-3-270M-it** on WikiText-2 — two ways and measure the difference honestly: fine-grained (unstructured) magnitude pruning with a per-layer sensitivity scan, activation-aware pruning (Wanda), and structured channel pruning with an end-to-end latency benchmark. 11 questions; the five code questions are the magnitude prune kernel, the Wanda mask, and two channel-importance criteria.

## Setup

- Google Colab, T4 GPU. The handout pins runtime 2025.10, which Colab has retired; ran on 2026.01 (closest available) with no compatibility issues.
- Gemma-3-270M is gated: Google license accepted on HF, read-only token supplied via Colab Secrets (`HF_TOKEN`), never in a cell.
- One Colab free-tier disconnect killed the first run mid-way; the rerun completed end to end in one pass.

## Results (measured)

Dense baseline: **PPL 53.36**, 1022.71 MiB (fp32).

| Experiment | Size | PPL |
|---|---|---|
| Dense Gemma-3-270M | 1022.71 MiB | 53.36 |
| Fine-grained magnitude, per-layer sparsities from sensitivity scan | 906.91 MiB (88.68%) | 414.74 before finetune → **47.31 after 30 steps** (beats dense) |
| Wanda unstructured @ uniform 60%, **no finetune** | — | 116.25 |
| Channel pruning 30%, magnitude criterion | 70% neurons kept | 25,447,348 (destroyed) |
| Channel pruning 30%, Wanda criterion | 70% neurons kept | 110.99 → **46.69 after 25 steps** |

Sensitivity scan (18 FFN layers, sparsity 0.4→0.8): most sensitive **Layer 17** (60.00→141.53), then Layer 3 (113.61) and Layer 0 (103.62); least sensitive Layer 7 (52.32→54.18).

Latency benchmark, MLP of layer 2, batch 128×128 on T4:

| Metric | Original | Pruned (30% channels) | Reduction |
|---|---|---|---|
| Latency | 48.939 ms | 31.480 ms | **35.67%** |
| MACs | 64,458.06 M | 45,133.23 M | 29.98% |
| Params | 3.93 M | 2.75 M | 29.98% |

All five code solutions pass the lab's public tests (`test_fine_grained_prune` at 0.75 and at 0.6/10-nonzeros).

## What I learned

Three numbers carry the whole lab. First, 47.31 < 53.36: a pruned-then-finetuned model can beat its own dense baseline — the 30-step finetune on WikiText acts as light domain adaptation, so "pruning always costs quality" is false at moderate sparsity. Second, 25,447,348 vs 110.99: at identical 30% channel sparsity, the only difference is the importance criterion — magnitude ignores Gemma's massive activation outliers and amputates small weights that multiply huge inputs; Wanda's |W|·‖X‖ keeps them. The criterion, not the ratio, is what kills a model. Third, 35.67% > 29.98%: latency fell *faster* than compute because these MLP GEMMs are memory-bandwidth-bound on a T4 — channel pruning saves bytes, not just MACs, and in a bandwidth-bound regime bytes are what you pay for.

## Evidence

- Every number above is a preserved cell output in [`lab2_pruning.ipynb`](lab2_pruning.ipynb): dense baseline (cell 44), sensitivity scan (51), fine-grained before/after (54/56), Wanda unstructured (58), structured comparison (62), MACs (63), finetune recovery (65), latency table (66).
- Written answers to all 11 questions are in the notebook's "Your Answer" cells, each citing these measured values.
