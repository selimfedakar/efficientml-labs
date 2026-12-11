# MIT 6.5940 EfficientML — Open Labs, Completed Remotely

Completed lab assignments from **MIT 6.5940: TinyML and Efficient AI Computing** (Fall 2026, Prof. Song Han, [MIT HAN Lab](https://hanlab.mit.edu/courses/2026-fall-65940)), worked through remotely as self-study using the publicly available course materials.

I am not affiliated with MIT. The lab handouts and starter code belong to the MIT HAN Lab teaching team; this repository contains my completed solutions, measurements, and notes. If you want to do the labs yourself, start from the official course page linked above.

**Why these labs:** I build on-device AI for cars ([EXCAR](https://excar.ai)) and contribute to open-source inference infrastructure. Pruning, quantization, and efficient LLM deployment are not academic topics for me — they are the daily constraints of shipping models to hardware with real latency and memory budgets. 6.5940 is the reference course for exactly this stack (the HAN Lab is behind AWQ, among others).

## Labs and results

| Lab | Topic | Status | Key result |
|-----|-------|--------|------------|
| 0 | Introduction / PyTorch basics | **completed** | VGG variant on CIFAR-10: 92.67% test acc (target >92.5%); baseline 9.2M params / 606M MACs |
| 1 | GPU basics (roofline, attention, fusion) | **completed** | Tri-loop GEMM vs torch.matmul: 11.88s vs 0.16ms (~74,000×); same MLP flips compute→memory-bound as AI drops 215→1.0 (prefill vs decode); fused GeLU 6.5× over 8-kernel eager. Part 3.3/5 on A100-80GB: KV cache 3.09× decode speedup; FlashAttention up to 5.08× over SDPA at N=8192 with 16× less peak memory (27→6 CUDA kernels); SDPA O(N²) wall hits 69.3 GB at N=32K |
| 2 | Pruning | **completed** | Gemma-3-270M on WikiText-2: pruned+finetuned PPL 47.31 beats dense 53.36; Wanda vs magnitude channel pruning 110.99 vs 25.4M PPL; −35.67% latency at −29.98% MACs |
| 3 | Neural Architecture Search | **completed** | Predictor-based NAS over MCUNet OFA supernet on Visual Wake Words: random + evolutionary search both clear ≥92% top-1 at microcontroller budgets (combined MACs≤60M & peak≤250KB → 92.13%); analytical efficiency predictor + MLP accuracy predictor decouple search from training |
| 4 | Quantization | **completed** | OPT-1.3B 3-bit weight-only: naive 121.90 PPL (destroyed) → salient-1%-FP16 17.15 → AWQ auto-scale 17.92, all at ~10.2× smaller (5043→495 MiB); random-1% protection 123.92 proves it's activation saliency not FP16 count; scale-factor U-curve min 18.93 at s=2 |
| 5 | LLM Deployment | **completed** | TinyChatEngine w4a8 linear kernel on Apple Silicon (ARM/NEON): all 5 optimizations implemented and benchmarked, each passing the correctness sanity check — reference 1.01 GOPs → loop-unroll 1.75 → NEON SDOT 1.93 → 4-thread 3.89 → thread×unroll 6.84 → all-techniques 11.62 (11.5× over scalar baseline) |

Each lab directory contains the completed notebook and a `REPORT.md` with the setup, measured numbers, and what I took away from it. Numbers in the table are filled in only after they are measured and reproducible.

## Method

- Labs run in Google Colab (free T4 GPU) or on a rented GPU where needed, from my own accounts.
- Every claim in a report is backed by a number produced in the committed notebook — no copied-in results.
- Reports note where my results diverge from the lab's expected outcomes, and why.

## Course materials

- Course page (Fall 2026): https://hanlab.mit.edu/courses/2026-fall-65940
- Lectures: https://live.efficientml.ai / [MIT HAN Lab on YouTube](https://www.youtube.com/c/MITHANLab)

---

**Ahmet Selim Fedakar** — software engineering student, building on-device automotive AI at EXCAR.
