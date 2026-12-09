# Lab 0 — Introduction

**Status:** completed (2026-12-09)
**Official material:** https://colab.research.google.com/drive/1PfVYxikSaVpCSD-cnmNLN4l7yx_4odmg (Fall 2026 course page)
**Completed notebook:** [`lab0.ipynb`](lab0.ipynb)

## Goal

Warm-up lab: train a VGG-11 variant on CIFAR-10 end to end, implement the model's `forward` pass (Question 1.1), and report the best test accuracy (Question 1.2). Establishes the baseline model that later labs compress.

## Setup

- Google Colab, T4 GPU, run end to end in one session.
- Two deviations from the handout, both noted in the notebook:
  1. Skipped the Google Drive mount and worked in `/content` — Lab 0 needs no persistence across sessions.
  2. Added a `wget -c` from the GCS mirror (`storage.googleapis.com/tensorflow/tf-keras-datasets`) before the torchvision CIFAR-10 download: the default cs.toronto.edu source served at ~97 kB/s (30+ min ETA); the mirror finished in ~13 s and torchvision's md5 check validated the archive.

## Results (measured)

| Metric | Value |
|---|---|
| Model size | 9,228,362 trainable parameters |
| Compute | 606,164,480 MACs per 32x32 inference (TorchProfile) |
| Best test accuracy | **92.67%** (epoch 20; epoch 19: 92.34%, epoch 18: 90.10%) |
| Target | >92.5% — met |
| Training time | 20 epochs, ~14.5 min on T4 (~43.5 s/epoch) |

Q1.1 solution: `forward = backbone -> mean([2,3]) -> classifier`. After four maxpools a 32x32 input leaves a 512x2x2 feature map; the spatial mean collapses it to the 512-vector the `Linear(512, 10)` classifier expects. The official public testcase (`assert outputs.shape == (1, 10)`) passes.

## What I learned

The global-average-pool choice in Q1.1 is the whole point of the exercise: it is what makes the classifier input-size-independent and keeps the head small instead of the 4x larger flatten alternative. Also a practical one: on free Colab the dataset source can dominate wall-clock time — the actual training was 14 minutes, but the default download mirror alone would have cost 30. Checking the data path before the compute path is part of efficiency work too.

## Evidence

- Epoch-by-epoch accuracy log and the `#Params` / `#MACs` cell outputs are preserved in [`lab0.ipynb`](lab0.ipynb).
- Baseline for later labs: 9.2M params / 606M MACs / 92.67% — pruning (Lab 2) and quantization (Lab 4) results will be measured against these numbers.
