# MIT EfficientML: The Open Labs

All six lab assignments of **MIT 6.5940: TinyML and Efficient AI Computing**
(Fall 2026, Prof. Song Han, [MIT HAN Lab](https://hanlab.mit.edu/courses/2026-fall-65940)),
worked through as self-study from the publicly available course materials,
built around one idea: **in ML systems, every speedup has an address.** A model is not
"slow"; a specific operator is starved of math or starved of bytes, and this course is
the discipline of finding which, proving it with a measurement, and fixing exactly that.

<p>
  <img alt="labs 6/6 completed" src="https://img.shields.io/badge/labs-6%2F6%20completed-brightgreen.svg">
  <img alt="every number measured" src="https://img.shields.io/badge/claims-measured%2C%20not%20quoted-blue.svg">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg?logo=pytorch&logoColor=white">
  <img alt="hardware" src="https://img.shields.io/badge/hardware-T4%20·%20A100--80GB%20·%20Apple%20Silicon-black.svg">
  <img alt="course" src="https://img.shields.io/badge/MIT%20HAN%20Lab-Fall%202026-8a1538.svg">
</p>

The lab handouts and starter code belong to the MIT HAN Lab teaching team; this
repository contains my completed solutions, measurements, and reports.

**Why these labs:** I work on on-device AI for cars as part of the
[EXCAR](https://excar.ai) team, where two of our three people, Dr. Alkan (Harvard AI
research) and I, own the model-efficiency work. Pruning, quantization, and efficient
LLM deployment are not academic topics for us; they are the daily constraints of
shipping models to hardware with real latency and memory budgets. **I had been
following this literature well before it became a job: the compute-bound versus
memory-bound reasoning that Lab 1 formalizes is something I had already worked through
in Stanford's CS336.** Five months ago, in my own
[benchmarking and profiling](https://github.com/selimfedakar/My_Stanford_CS336_Language_Modeling/tree/main/cs336_thirteenth_benchmarking_profiling_dynamics)
notes, I wrote: *"Today, I explored the 'Gold Standard' of performance measurement"*;
and in the
[GPU abstraction layers and parallelism](https://github.com/selimfedakar/My_Stanford_CS336_Language_Modeling/tree/main/cs336_sixteenth_ptx_parallelism)
finale: *"I documented the transition from single-kernel efficiency to massive
multi-machine scaling."* These labs are where those sentences stop being notes and
become measurements. 6.5940 is the reference course for exactly this stack (the HAN Lab is behind
AWQ, among others), so when a summer visit to Cambridge put the course on my radar, the
honest way to engage with it was to do the work.

## The journey: one stack, top to bottom

The six labs are one pipeline: price the uncompressed model, learn why operators are
slow, remove weights, find a better architecture, shrink the bits, then leave Python
behind entirely and run the result on a laptop through hand-written SIMD kernels.

```mermaid
flowchart LR
  L0["Lab 0: Baseline<br/>VGG on CIFAR-10<br/>9.2M params · 92.67%"] --> L1["Lab 1: GPU accounting<br/>roofline · attention · fusion<br/>T4 + A100-80GB"]
  L1 --> L2["Lab 2: Pruning<br/>Gemma-3-270M<br/>pruned+finetuned beats dense"]
  L1 --> L4["Lab 4: Quantization<br/>OPT-1.3B to 3-bit<br/>10.2x smaller, AWQ"]
  L2 --> L3["Lab 3: NAS<br/>MCUNet supernet on VWW<br/>92% at MCU budgets"]
  L4 --> L5["Lab 5: Deployment<br/>LLaMA2-7B int4 on a MacBook<br/>hand-written NEON kernels, 11.5x"]
  L3 --> L5
```

## Labs and results

| Lab | Topic | Status | Key result |
|-----|-------|--------|------------|
| 0 | Introduction / PyTorch basics | **completed** | The control group: VGG variant on CIFAR-10, 92.67% test acc (target >92.5%), 9.2M params / 606M MACs, the price tag every later lab compresses against |
| 1 | GPU basics (roofline, attention, fusion) | **completed** | Tri-loop GEMM vs torch.matmul: 11.88s vs 0.16ms (~74,000×); the same MLP flips compute→memory-bound as AI drops 215→1.0 (prefill vs decode); fused GeLU 6.5×. On A100-80GB: KV cache 3.09× decode speedup; FlashAttention 5.08× over SDPA at N=8192 with 16× less memory (27→6 kernels); SDPA's O(N²) wall measured to 69.3 GB |
| 2 | Pruning | **completed** | Gemma-3-270M on WikiText-2: pruned+finetuned PPL 47.31 **beats dense 53.36**; same 30% sparsity, magnitude criterion destroys the model (PPL 25M) while Wanda keeps it alive (110.99); latency −35.67% at MACs −29.98%, so bandwidth-bound GEMMs pay in bytes |
| 3 | Neural Architecture Search | **completed** | Predictor-based NAS over a MCUNet supernet on Visual Wake Words: ≥92% top-1 at microcontroller budgets (MACs≤60M & peak≤250KB → 92.13%); the twist: plain random search *beat* evolution at the tightest budget (92.36% vs 91.89%) |
| 4 | Quantization | **completed** | OPT-1.3B to 3-bit, 10.2× smaller (5043→495 MiB): naive 121.90 PPL (destroyed) → salient-1%-FP16 17.15 → AWQ auto-scale 17.92; the control: protecting a *random* 1% does nothing (123.92), so it is activation saliency, not FP16 count; scale-factor sweep is a clean U with its minimum at s=2 |
| 5 | LLM Deployment | **completed** | TinyChatEngine w4a8 kernel on Apple Silicon, written five ways: reference 1.01 GOPs → unroll 1.75 → NEON SDOT 1.93 → 4 threads 3.89 → threads×unroll 6.84 → all techniques **11.62 (11.5×)**, every kernel passing the bit-exact correctness check |

## Five things I can defend in an interview

1. **The cost of abstraction is concrete, and large.** A pure-Python triple-loop GEMM
   runs about 74,000× slower than `torch.matmul` at N=512. I did not take that from a
   slide; I waited the 11.88 seconds. *(Lab 1)*
2. **What you prune by matters more than how much you prune.** At the *identical* 30%
   channel sparsity, a magnitude criterion sends perplexity to 25,447,348 while Wanda's
   activation-aware criterion holds it at 110.99. The criterion decides whether the
   model lives, not the ratio. *(Lab 2)*
3. **Quantization error is not spread evenly over the weights.** In a 3-bit OPT-1.3B,
   protecting the activation-salient 1% drops perplexity to 17.15; protecting a random
   1% does nothing (123.92). That control is the entire argument for AWQ. *(Lab 4)*
4. **Attention is memory-bound, and the remedy is mechanical.** FlashAttention beats
   SDPA by 5.08× with 16× less memory at sequence 8192 on an A100, and the profiler
   shows the reason: 27 kernels collapse to 6. *(Lab 1, Part 5)*
5. **"SIMD" is a stack of decisions, not a switch.** On one 4-bit matmul, going from a
   scalar C++ loop to threads × unrolling × NEON SDOT is 11.5×, measured on my own
   laptop. *(Lab 5)*

And one connective thread worth more than any single number: **activation-awareness is
one principle wearing two coats.** In Lab 2 it decides what *not* to prune (Wanda); in
Lab 4, what *not* to quantize (AWQ). Seeing a course rhyme like that is the moment it
stops being six assignments and becomes one subject.

## How I reported each lab

I wrote a `REPORT.md` in every lab directory on the same skeleton, built to be studied
from, not just verified:

> **Abstract** (the thesis and headline numbers), then **Goal**, then **Method**: what
> each problem asked, how I solved it, and *why that solution*, with the key lines of
> real code as evidence; then **Setup** (platform and environment fixes, honestly
> separated from the logic), **Results (measured)**, **Analysis** (what the numbers
> mean), **Lessons learned** (including the ops mistakes), and **Evidence** (which cell
> every claim lives in).

Rules I held myself to:

- **Every claim is backed by a number produced in a committed notebook.** No copied-in
  results, no quoting the handout's expected values as if I had measured them.
- **A lab is "completed" only after its numbers exist.** Lab 5 sat at "implementation
  drafted" until the kernels actually built and benchmarked on-device; Lab 1 said
  "Parts 1-4" until the A100 run happened.
- **Environment fixes are documented, never silent.** The Dropbox `?dl=1` fix (Lab 3)
  and the `Salesforce/wikitext` namespace and fp32-load fixes (Lab 4) are committed with
  their reasoning, separated from the solution logic.
- **Report what the hardware actually did.** On a T4, torch's "flash" backend silently
  falls back to a 120-kernel path; the report says so, and the honest fix was to run on
  the right GPU, not to publish the fallback.

## Method and platforms

- Labs ran in **Google Colab** (T4), **Kaggle** (T4), an **A100-SXM4-80GB** pod (for
  flash-attn, which needs sm_80+), and an **Apple Silicon** Mac (for the C++/NEON
  deployment lab), all from my own accounts.
- Gated-model credentials (Gemma) lived in Colab Secrets, never in cells; this repo
  needed zero redaction to publish.
- Course handouts are **not** redistributed here; links point to the official
  materials. `README` claims are limited to what the evidence supports: I visited MIT
  and completed the open labs from the public materials, nothing more.

## Layout

```
labs/lab0-intro/            baseline VGG on CIFAR-10          REPORT.md + lab0.ipynb
labs/lab1-gpu-basics/       roofline, attention, fusion        REPORT.md + lab1.ipynb (T4) + lab1-part5-A100.ipynb
labs/lab2-pruning/          magnitude, Wanda, channel pruning  REPORT.md + lab2_pruning.ipynb
labs/lab3-nas/              predictor-based NAS on a supernet  REPORT.md + lab3.ipynb (+ <1MB Kaggle copy)
labs/lab4-quantization/     linear quant -> 3-bit -> AWQ       REPORT.md + lab4.ipynb (+ <1MB Kaggle copy)
labs/lab5-llm-deployment/   w4a8 ARM/NEON kernels, TinyChat    REPORT.md + lab5-ARM.patch + BUILD.md
```

---

**Ahmet Selim Fedakar**
a.selimfedakar@gmail.com
