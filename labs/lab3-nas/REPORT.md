# Lab 3 — Neural Architecture Search

**Status:** completed (2026-12-11)
**Official material:** https://colab.research.google.com/drive/1g_o6v2EErRJKZx5pmX3r8dCsInVkVC7h (Fall 2026 course page)
**Completed notebook:** [`lab3.ipynb`](lab3.ipynb) (full, with figures + outputs)

## Goal

Run **predictor-based neural architecture search** over a MCUNet once-for-all (OFA) supernet to find tiny subnets that fit microcontroller budgets on **Visual Wake Words** (binary person / no-person). Instead of training thousands of candidates, build two predictors — an analytical **efficiency predictor** (MACs + peak memory, hook-based, no training) and a learned **accuracy predictor** (an MLP trained once on an `[architecture, accuracy]` dataset) — then search the design space (kernel size, channel width, depth, input resolution ∈ {96…160}) under MACs / peak-memory constraints with both random search and an evolutionary search. 6 code questions: the efficiency predictor, the accuracy-predictor MLP, its training loop, the random-search selection, the search wrapper, and the evolutionary searcher.

## Setup

- **Kaggle, GPU T4, Internet ON.** The handout is a Colab notebook; the MCUNet codebase and the VWW dataset are pulled at runtime from Dropbox.
- **Environment fix (not a logic change):** the handout's `wget …?dl=0` Dropbox links return an HTML page under `wget`; changed to `?dl=1` with an explicit `-O <name>` so the real zips download and unzip. Everything else is the lab's own code.
- No gated models, no tokens. The accuracy-predictor dataset ships with the repo (`acc_datasets/`).

## Results (measured)

Subnet sanity (random / largest / smallest from the supernet):

| Subnet | #params | VWW top-1 |
|---|---|---|
| sampled | 0.8 M | 86.4% |
| largest | 2.5 M | 88.6% |
| smallest | 0.3 M | 83.4% |

Analytical efficiency predictor: smallest `{8.30 MMACs, 72.0 KB peak}`, largest `{79.42 MMACs, 270.0 KB peak}`. Accuracy predictor: dataset mean accuracy 90.3%; the MLP trained 10 epochs with validation L1 loss falling 0.0038 → ~0.0016.

**Search results** (accuracy of the selected subnet, by constraint):

| Constraint | Random search | Evolutionary search |
|---|---|---|
| MACs ≤ 50 M | **92.36%** | 91.89% |
| MACs ≤ 100 M | 92.80% | 92.70% |
| Peak memory ≤ 256 KB | 92.56% | 92.26% |
| Peak memory ≤ 512 KB | **93.25%** | 92.98% |
| MACs ≤ 60 M **and** peak ≤ 250 KB (combined) | — | **92.13%** |

All six code solutions produce these end to end with zero errors; the combined-constraint evolutionary search clears the ≥92% target at a microcontroller-sized 60 MMACs / 250 KB.

## What I learned

The point of predictor-based NAS is that you decouple *search* from *training*. The accuracy predictor is trained once on a few thousand `[arch, accuracy]` pairs and then scores any candidate instantly, so an evolutionary loop can evaluate hundreds of architectures per second without touching a GPU for training — the supernet is only re-used at the end to validate the single winner (with BN re-calibration). The efficiency predictor needs no training at all: MACs and peak activation memory are exact analytical functions of the architecture, computed by hooks. The non-obvious result here is that **random search slightly beat the evolutionary search at the tightest MACs≤50M budget (92.36% vs 91.89%)** — with a cheap predictor and a well-designed, already-good search space, plain random sampling of valid subnets is a shockingly strong baseline, and evolution's advantage only shows with more budget or tighter/coupled constraints.

## Evidence

- Every number is a preserved cell output in [`lab3.ipynb`](lab3.ipynb): subnet sanity (cell 29), efficiency stats (37), accuracy-predictor build + mean acc (44/46), predictor training (48), prediction-vs-truth correlation (50), random search (57), evolutionary search (62), combined-constraint evolution (64, ends "Evolution search finished!").
- The six code solutions were grounded in the MCUNet source (`count_net_flops` / `count_peak_activation_size`, `arch_encoder`, `predict_acc`) and verified before running; the only deviation from the handout is the Dropbox `?dl=1` download fix.
