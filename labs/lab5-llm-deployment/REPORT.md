# Lab 5 — LLM Deployment (TinyChatEngine, w4a8 linear kernel)

**Status:** completed — all five kernels build on Apple Silicon, pass the correctness sanity check, and are benchmarked (GOPs below)
**Official material:** https://drive.google.com/drive/folders/1ZA9ZpLFHnEXr8sJ-e4lkJyMGvtoQ55A0 (Fall 2026 course page)
**Implementation:** [`lab5-ARM.patch`](lab5-ARM.patch) (git diff against `mit-han-lab/tinychat-tutorial`, ARM/QM_ARM only, +111/−2 across 5 files)
**Build + run:** [`BUILD.md`](BUILD.md)

## Goal

This lab is not a notebook — it is a C++ systems lab. Deploy a 4-bit quantized **LLaMA2-7B-chat** with **TinyChatEngine** on a real edge device (here: Apple Silicon, ARM) and hand-optimize the **w4a8 linear kernel** (quantization group size 32) five ways, measuring the end-to-end speedup of each: loop unrolling, multithreading, NEON SIMD, multithreading + unrolling, and all three combined. 100 pts (20 per kernel: 15 correctness + 5 performance reporting); the deliverable is a `git diff` patch plus a report.

## Setup

- **Device: Apple Silicon (ARM), so only the `#ifdef QM_ARM` / NEON code paths are implemented**; the `QM_x86` (AVX2) paths are left untouched (the patch adds 0 x86 lines).
- Toolchain (handled at build time on the Mac, see `BUILD.md`): Homebrew `boost`. The course Makefile points ARM at `/opt/homebrew/opt/llvm/bin/clang++`; here the build used the system **Apple clang 21** instead (one local one-line Makefile edit, `CXX = clang++`), so a separate Homebrew `llvm` install was not needed. The QM_ARM path already compiles with `-march=armv8.2-a+dotprod`, so the `vdotq_s32` (SDOT) intrinsic is available under Apple clang. This local build accommodation is **not** part of the shipped `lab5-ARM.patch`, which is kernel-only and leaves the Makefile untouched.
- The correctness/GOPs grader (`evaluate.sh` → `test_linear`) runs a synthetic linear test; the LLaMA2-7B QM_ARM model (5.3 GB, downloaded here) is needed for the interactive `./chat`.

## The semantic contract (reference.cc)

Every optimized kernel must reproduce `reference.cc` bit-for-bit. Each 32-weight block is one 16-byte packed int4 vector in the **QM_ARM interleaved layout**: per byte `qj` (0..15), the **low nibble is weight `w[qj]` and the high nibble is weight `w[qj+16]`**. Decode is `(packed & 0x0F) − 8` (low) and `(packed >> 4) − 8` (high) — a fixed subtract-8 zero point mapping (0..15)→(−8..7) — with the low nibble multiplied by activation `a[qj]` and the high nibble by `a[qj+16]`, then the int32 block sum dequantized by `s_a * s_w`. Getting the low/high-nibble ↔ activation pairing right is the single correctness-critical point, and it was verified line-by-line against both `reference.cc` and the repo's own commented NEON oracle (`kernels/neon/matmul_neon_int8_int4.cc`).

## Results (measured)

All five optimized kernels (plus the reference) build with Apple clang, pass the correctness sanity check (`-------- Sanity check of … implementation: Passed! --------`), and were benchmarked with `./evaluate.sh <kernel>` on Apple Silicon. Each row is the mean over 10 iterations of the synthetic w4a8 linear test (`test_linear`). GOPs are reported by the grader itself.

| Kernel | Technique | GOPs | Speedup vs reference | Sanity check |
|---|---|---|---|---|
| reference | scalar baseline | 1.01 | 1.00× | Passed |
| loop_unrolling | 4 accumulators, 1 shared activation load (ILP) | 1.75 | 1.73× | Passed |
| simd_programming | NEON SDOT, 16 int8 MACs/instr | 1.93 | 1.91× | Passed |
| multithreading | 4 threads, disjoint output columns | 3.89 | 3.84× | Passed |
| multithreading_loop_unrolling | threads × unroll | 6.84 | 6.75× | Passed |
| all_techniques | threads × 4-unroll × SDOT | 11.62 | 11.47× | Passed |

The ordering is monotonic and matches the intuition: each axis of parallelism adds throughput, SIMD and multithreading are roughly additive once combined, and `all_techniques` stacking all three is the clear winner at **11.5× over the scalar baseline**. (Absolute GOPs here are lower than the handout's ~17 GOPs reference figure because this build compiles at `-O0` — the grader's default `CXXFLAGS` — so the scalar baseline is un-optimized; the relative speedups, which are what the lab grades, hold regardless.)

## What I learned

The whole lab is one kernel seen through three orthogonal axes of parallelism. **Loop unrolling** buys instruction-level parallelism: four independent accumulator chains let an out-of-order core retire more MACs per cycle, and the shared `a[qj]` load is reused across all four output columns. **Multithreading** buys core-level parallelism for free here because each thread owns a disjoint slice of output columns — disjoint writes to `C`, so no locks and no false sharing. **SIMD** buys data parallelism: a single `vdotq_s32` (ARMv8.2 SDOT) does 16 int8 multiply-accumulates, and the nibble unpack (`vandq_u8(0x0f)` / `vshrq_n_u8(,4)`) happens 16-wide instead of byte-by-byte. The non-obvious bit is that the interleaved weight packing exists *specifically* so the SIMD decode is a plain AND+shift with no cross-lane shuffles — the offline reorder is what makes the low/high halves line up with contiguous activation halves (`a0` = acts 0–15, `a1` = acts 16–31). `all_techniques` stacks all three and should be the clear winner.

## Evidence

- All five implementations are in [`lab5-ARM.patch`](lab5-ARM.patch) (applies cleanly to a fresh `git clone --recursive https://github.com/mit-han-lab/tinychat-tutorial` — verified with `git apply --check` on a pristine tree).
- The math contract and the low/high-nibble ↔ activation pairing were verified against `reference.cc` and the repo oracle `kernels/neon/matmul_neon_int8_int4.cc` (identical intrinsics and pairing).
- Correctness ("Passed!") and the per-kernel GOPs table above were measured on-device with `./evaluate.sh`; the Status line is **completed** on that basis.
