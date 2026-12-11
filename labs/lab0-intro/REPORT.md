# Lab 0 — Introduction (PyTorch Basics)

**Status:** completed (2026-12-09)
**Official material:** https://colab.research.google.com/drive/1PfVYxikSaVpCSD-cnmNLN4l7yx_4odmg (Fall 2026 course page)
**Completed notebook:** [`lab0.ipynb`](lab0.ipynb)
**Platform:** Google Colab, Tesla T4

## Abstract

You cannot claim you made something efficient until you have priced the inefficient
version. This lab builds that price tag: a VGG-11 variant trained on CIFAR-10 to
**92.67% test accuracy** at **9,228,362 parameters / 606,164,480 MACs**. Every other
lab in this repository — pruning, quantization — is measured against these three
numbers. Lab 0 looks like a warm-up; it is actually the control group.

## 1. Goal

Train the course's VGG variant end to end, implement the model's `forward` pass
(Question 1.1), beat 92.5% test accuracy (Question 1.2). One code question, one
training run — and a baseline the rest of the course will spend four labs attacking.

## 2. Method — the one real decision in this lab

The backbone turns a `3×32×32` image into a `512×2×2` feature map, and the classifier
is a single `Linear(512, 10)`. The missing middle is a shape bridge, and there are two
ways to build it:

```python
x = self.backbone(x)      # (N, 512, 2, 2)
x = x.mean([2, 3])        # global average pool -> (N, 512)
x = self.classifier(x)    # (N, 10)
```

The lazy alternative — flatten — needs a `Linear(2048, 10)` head: **4× the parameters,
and the input resolution hard-wired into the head**. The spatial mean keeps the head
tiny and makes the classifier blind to input size. That one line *is* the lab: in an
efficiency course, even the warm-up asks you to notice where parameters come from.
The official testcase (`assert outputs.shape == (1, 10)`) passes.

## 3. Setup

- Google Colab, T4, one session, end to end.
- Two deviations from the handout, both noted in the notebook:
  1. Skipped the Google Drive mount — Lab 0 needs nothing to survive the session.
  2. Pulled CIFAR-10 from the GCS mirror
     (`storage.googleapis.com/tensorflow/tf-keras-datasets`) instead of the default
     cs.toronto.edu source, which was serving at ~97 kB/s (30+ min ETA). The mirror
     took ~13 s and torchvision's md5 check validated the archive.

## 4. Results (measured)

| Metric | Value |
|---|---|
| Model size | 9,228,362 trainable parameters |
| Compute | 606,164,480 MACs per 32×32 inference (TorchProfile) |
| Best test accuracy | **92.67%** (epoch 20; epoch 19: 92.34%, epoch 18: 90.10%) |
| Target | >92.5% — met |
| Training time | 20 epochs, ~14.5 min on T4 (~43.5 s/epoch) |

## 5. Analysis

The margin over the target is 0.17 points, and accuracy was still climbing at the
final epoch. That tightness is course design, not accident: the later labs will claim
things like "pruned + finetuned *beats* dense" (Lab 2 does exactly this), and such a
claim is only interesting against a baseline that is good but not over-trained. A
sandbagged baseline would make every compression result look like magic. This one
doesn't.

## 6. Lessons learned

- **Check the data path before the compute path.** Training took 14 minutes; the
  default download mirror alone would have cost 30. On free-tier GPUs, I/O
  provisioning is part of efficiency work — the first thing this course taught me had
  nothing to do with the GPU.
- Where you collapse spatial dimensions decides the head's parameter count and
  whether the model survives a resolution change. Small decision, structural
  consequences — a pattern that repeats at every scale of this course.

## 7. Evidence

- Epoch-by-epoch accuracy log and the `#Params` / `#MACs` cell outputs are preserved
  in [`lab0.ipynb`](lab0.ipynb).
- Baseline registered for later labs: **9.2M params / 606M MACs / 92.67%** — Lab 2
  (pruning) and Lab 4 (quantization) are measured against these numbers.
