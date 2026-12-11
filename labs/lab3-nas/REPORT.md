# Lab 3 — Neural Architecture Search

**Status:** completed (2026-12-11)
**Official material:** https://colab.research.google.com/drive/1g_o6v2EErRJKZx5pmX3r8dCsInVkVC7h (Fall 2026 course page)
**Completed notebook:** [`lab3.ipynb`](lab3.ipynb) (full, with figures + outputs) · [`lab3-kaggle.ipynb`](lab3-kaggle.ipynb) (<1 MB clean copy for Kaggle Link-import)
**Platform:** Kaggle, Tesla T4, Internet ON

## Abstract

The expensive way to find a good architecture is to train a thousand candidates. This
lab does it the cheap way: **train one predictor, then interrogate it** — an MLP that
scores any architecture in microseconds, paired with an *exact* analytical cost model
for MACs and peak memory. On Visual Wake Words over a MCUNet once-for-all supernet,
both random and evolutionary search clear **≥92% top-1 at microcontroller budgets**
(combined MACs ≤ 60M **and** peak ≤ 250 KB → **92.13%**). The result I didn't expect
and won't hide: at the tightest MACs budget, **plain random search beat evolution**,
92.36% vs 91.89%.

## 1. Goal

Search a space of kernel sizes, channel widths, depths and input resolutions
(96…160) for subnets that fit microcontroller constraints — without training a single
candidate from scratch. The engineering content is two predictors and two search
loops. 6 code questions.

## 2. Method — the problems, and what each one actually teaches

**The efficiency predictor (exact, trains nothing).** MACs and peak activation memory
are not estimates — they are properties of the graph, counted by hooks:

```python
macs        = count_net_flops(subnet, (1, 3, H, H))
peak_memory = count_peak_activation_size(subnet, (1, 3, H, H))
```

Batch 1, because a microcontroller sees one image at a time — and peak *activation*
memory at batch 1 is the number that must fit in SRAM. On the largest subnet the
weights are 2.5 MB but the binding constraint is 270 KB of activations: at this scale
the forward pass, not the model file, is what doesn't fit.

**The accuracy predictor (learned, trained once).** An MLP from one-hot architecture
encoding to accuracy — three `Linear(400,400)+ReLU` blocks and a bias-free
`Linear(400,1)` head, trained with L1 loss on a few thousand `[arch, accuracy]`
pairs shipped with the lab. Validation L1 falls 0.0038 → ~0.0016. The honest framing:
its absolute error (~0.2 points) would be mediocre for *prediction*, but search only
needs *ranking* — and the spread between candidates (~1 point) is well above the
noise floor. You're not asking the oracle "how good is this?", you're asking "which
of these is better?" — a much easier question.

**Random search.** Sample valid subnets (the efficiency predictor is the bouncer),
score with the accuracy predictor, take the argmax — with one type-discipline detail
that will crash you if ignored: `predict_acc` returns a tensor, so
`best_idx = int(torch.argmax(accs))` before indexing a Python list.

**Evolutionary search.** Keep the top *parents_size* by predicted accuracy (sort
descending, truncate), refill with mutations and crossovers. Crossover mixes two
parents field-wise — scalars pick one parent's value, list fields pick element-wise:

```python
new_sample[key]    = random.choice([sample1[key], sample2[key]])          # scalars
new_sample[key][i] = random.choice([sample1[key][i], sample2[key][i]])    # lists
```

wrapped in a constraint-checked retry loop so every offspring is feasible.

**Validating the winner.** The one selected architecture goes back to the real
supernet with BN re-calibration — the only GPU-heavy step in the whole pipeline. One
candidate trained-ish, out of the hundreds evaluated. That ratio is the lab's thesis.

## 3. Setup

- **Kaggle, GPU T4, Internet ON.** The MCUNet codebase and the VWW dataset are pulled
  at runtime from Dropbox.
- **Environment fix (not a logic change):** the handout's `wget …?dl=0` Dropbox links
  return an HTML page under `wget`; changed to `?dl=1` with explicit `-O <name>` so
  the real zips arrive. Everything else is the lab's own code.
- No gated models, no tokens.

## 4. Results (measured)

Subnet sanity (random / largest / smallest from the supernet):

| Subnet | #params | VWW top-1 |
|---|---|---|
| sampled | 0.8 M | 86.4% |
| largest | 2.5 M | 88.6% |
| smallest | 0.3 M | 83.4% |

Efficiency predictor: smallest `{8.30 MMACs, 72.0 KB peak}`, largest
`{79.42 MMACs, 270.0 KB peak}`. Accuracy-predictor dataset mean 90.3%; validation L1
0.0038 → ~0.0016 over 10 epochs.

**Search results** (accuracy of the selected subnet, by constraint):

| Constraint | Random search | Evolutionary search |
|---|---|---|
| MACs ≤ 50 M | **92.36%** | 91.89% |
| MACs ≤ 100 M | 92.80% | 92.70% |
| Peak memory ≤ 256 KB | 92.56% | 92.26% |
| Peak memory ≤ 512 KB | **93.25%** | 92.98% |
| MACs ≤ 60 M **and** peak ≤ 250 KB (combined) | — | **92.13%** |

All six code solutions run end to end with zero errors; the combined-constraint
evolution clears the ≥92% target at a genuinely microcontroller-sized budget.

## 5. Analysis

- **The decoupling is the whole product.** Train the predictor once; after that, an
  evolutionary loop evaluates hundreds of candidates per second without a training
  step. The supernet is touched exactly once more — to validate the single winner.
  NAS stops being a compute problem and becomes a query problem.
- **Random search embarrassed evolution at the tightest budget** (92.36 vs 91.89 at
  MACs ≤ 50M), and the reason is worth internalizing: the OFA space is *engineered* so
  that most valid subnets are decent. When good solutions are dense, uniform sampling
  finds one fast, and evolution's machinery is overhead. Evolution earns its keep with
  more budget or coupled constraints — it was the method that handled the combined
  MACs+memory constraint and still cleared 92%. I claim the measured ordering, not a
  general law.
- **Two predictors, two different kinds of trust.** Efficiency is *counted* — exact,
  zero-trust-required. Accuracy is *learned* — and only its ranking is consumed.
  Keeping that epistemic asymmetry explicit is what makes the pipeline's answers
  trustworthy rather than vibes.

## 6. Lessons learned

- At microcontroller scale, **peak activation memory is the real wall**, not weights
  (270 KB of activations vs 2.5 MB of weights on the largest subnet). Hook-based
  counting makes it an analytical property — no device needed to know it won't fit.
- Tensor-vs-int type discipline (`int(torch.argmax(...))`) is one character of code
  and one real crash. Small things fail loudly in other people's frameworks.
- Ops: Kaggle's Run All, triggered while the session still says "Waiting for
  Jupyter", silently executes a handful of cells and stops. Wait for the kernel to
  actually attach, then run. Cost me one full session to learn.

## 7. Evidence

- Every number is a preserved cell output in [`lab3.ipynb`](lab3.ipynb): subnet
  sanity (cell 29), efficiency stats (37), accuracy-predictor build + mean acc
  (44/46), predictor training (48), prediction-vs-truth correlation (50), random
  search (57), evolutionary search (62), combined-constraint evolution (64, ends
  "Evolution search finished!").
- The six code solutions were grounded in the MCUNet source (`count_net_flops` /
  `count_peak_activation_size`, `arch_encoder`, `predict_acc`) and verified before
  running; the only deviation from the handout is the Dropbox `?dl=1` fix.
