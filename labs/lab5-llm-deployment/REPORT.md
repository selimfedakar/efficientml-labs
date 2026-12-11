# Lab 5 — LLM Deployment (TinyChatEngine, w4a8 linear kernel)

**Status:** completed — all five kernels build on Apple Silicon, pass the correctness sanity check, and are benchmarked (GOPs below)
**Official material:** https://drive.google.com/drive/folders/1ZA9ZpLFHnEXr8sJ-e4lkJyMGvtoQ55A0 (Fall 2026 course page)
**Implementation:** [`lab5-ARM.patch`](lab5-ARM.patch) (git diff against `mit-han-lab/tinychat-tutorial`, ARM/QM_ARM only, +111/−2 across 5 files)
**Build + run:** [`BUILD.md`](BUILD.md)
**Platform:** Apple Silicon (M-series), Apple clang 21, pthreads + NEON

## Abstract

After four labs of making models smaller, this one makes them *run*: a 4-bit
LLaMA2-7B on a laptop, no Python in sight. The assignment is one C++ function — the
w4a8 linear kernel at the heart of TinyChatEngine — **written five times, each version
removing a different kind of waiting**: waiting on the loop counter (unrolling),
waiting on other cores (pthreads), waiting on scalar arithmetic (NEON SDOT), then the
combinations. All five pass the bit-exact correctness check against the scalar
reference, and the ladder measures cleanly: **1.01 → 11.62 GOPs, 11.5× end to end**,
every rung explained by the axis of parallelism it adds.

## 1. Goal

Deploy quantized LLaMA2-7B-chat with TinyChatEngine on a real edge device (here:
Apple Silicon) and hand-optimize the **w4a8 linear kernel** (4-bit weights, 8-bit
activations, quantization group size 32) five ways: loop unrolling, multithreading,
SIMD, threads+unrolling, and all three combined. 100 pts — 20 per kernel, 15 of them
for *correctness*. The deliverable is a `git diff` patch plus this report. This is
where Lab 4's "10.2× smaller" becomes Lab 1's roofline on a CPU: int4 weights are
above all a **bandwidth** win, and the kernel's job is to not squander it.

## 2. Method — one math contract, five ways to honor it faster

**The contract (reference.cc).** Every optimized kernel must reproduce the scalar
reference bit-for-bit. Each 32-weight block is one 16-byte packed int4 vector in the
QM_ARM **interleaved** layout: per byte `qj` (0..15), the low nibble is weight
`w[qj]`, the high nibble is weight `w[qj+16]`. Decode is `(p & 0x0F) − 8` and
`(p >> 4) − 8` — a fixed subtract-8 zero point — with low nibbles multiplying
activations `a[0..15]` and high nibbles `a[16..31]`, the int32 block sum dequantized
by `s_a · s_w`. **The low/high ↔ activation pairing is the single
correctness-critical decision in the lab**; it was verified line-by-line against both
`reference.cc` and the repo's own commented NEON oracle
(`kernels/neon/matmul_neon_int8_int4.cc`). Get it wrong and the sanity check fails
loudly; get it subtly wrong and SIMD gives you fast garbage.

**Why the weights are interleaved at all** — the detail that makes the lab click:
the packing exists *specifically* so that SIMD decode is a plain AND + shift with no
cross-lane shuffles. The offline reorder pre-pays the cost that the inner loop would
otherwise pay billions of times. Data layout is an optimization — arguably the
biggest one here.

**Kernel 1 — loop unrolling (ILP).** Four output columns per pass, four independent
accumulator chains, one shared activation load amortized across all four. The
out-of-order core can finally retire more than one MAC chain at a time. No new
hardware used — just more of the existing pipeline kept busy.

**Kernel 2 — multithreading (cores).** Four pthreads, each owning a contiguous range
of output columns. Disjoint writes to C → no locks, no false sharing, embarrassingly
parallel by construction:

```c
threads_args[j].start = j * (n / num_thread);
threads_args[j].end   = (j + 1) * (n / num_thread);
pthread_create(&thread_pool[j], NULL, multithreading_worker_func, &threads_args[j]);
```

**Kernel 3 — NEON SIMD (data parallelism).** One `vdotq_s32` (ARMv8.2 SDOT) does 16
int8 multiply-accumulates; two cover a full 32-weight block. The nibble unpack happens
16-wide:

```c
int8x16_t w0_low  = vreinterpretq_s8_u8(vandq_u8(w0, mask_low4bit));  // -> a[0..15]
int8x16_t w0_high = vreinterpretq_s8_u8(vshrq_n_u8(w0, 4));           // -> a[16..31]
w0_low  = vsubq_s8(w0_low,  offsets);                                 // zero point -8
int_sum0 = vdotq_s32(int_sum0, w0_low,  a0);
int_sum0 = vdotq_s32(int_sum0, w0_high, a1);
```

The pairing (low→`a0`, high→`a1`) is the contract made vector-shaped — identical to
the repo oracle's own pairing.

**Kernels 4 & 5 — stacking.** Threads × unrolling first; then `all_techniques`:
8 threads × 4-block unrolling × SDOT — per iteration, 128 int4 weights decoded and
dot-producted through 8 SDOT calls on 4 independent accumulator chains. Three
orthogonal axes of parallelism, multiplied.

## 3. Setup

- **Device: Apple Silicon**, so only the `#ifdef QM_ARM` / NEON paths are implemented;
  the `QM_x86` (AVX2) paths are untouched (the patch adds 0 x86 lines).
- Toolchain: Homebrew `boost`. The course Makefile points ARM at Homebrew LLVM; this
  build used the system **Apple clang 21** instead (one local Makefile line,
  `CXX = clang++`) — it already speaks `-march=armv8.2-a+dotprod`, so `vdotq_s32` is
  available and a second compiler install was pure overhead. This build-host choice is
  **not** in the shipped patch, which is kernel-only.
- The grader (`evaluate.sh` → `test_linear`) needs the real model: LLaMA2-7B QM_ARM,
  5.3 GB unpacked, fetched with the repo's `download_model.py`.

## 4. Results (measured)

All six kernels (reference + five optimized) build, pass
`-------- Sanity check … Passed! --------`, and were benchmarked with
`./evaluate.sh <kernel>` — mean over 10 iterations, GOPs reported by the grader
itself:

| Kernel | Technique | GOPs | Speedup | Sanity |
|---|---|---|---|---|
| reference | scalar baseline | 1.01 | 1.00× | Passed |
| loop_unrolling | 4 accumulators, shared loads (ILP) | 1.75 | 1.73× | Passed |
| simd_programming | NEON SDOT, 16 MACs/instr | 1.93 | 1.91× | Passed |
| multithreading | 4 threads, disjoint columns | 3.89 | 3.84× | Passed |
| multithreading_loop_unrolling | threads × unroll | 6.84 | 6.75× | Passed |
| all_techniques | threads × unroll × SDOT | **11.62** | **11.47×** | Passed |

The ladder is monotonic and each rung is explained by its axis. One honesty note on
absolute numbers: the grader compiles at `-O0`, so the scalar baseline is unoptimized
and the handout's ~17 GOPs reference figure (from a different machine/toolchain)
doesn't transfer — but the lab grades *relative* speedups, and those are the result.

## 5. Analysis

- **Three axes, roughly orthogonal.** Unrolling alone 1.73×, SIMD alone 1.91×,
  threads alone 3.84× — and the combinations multiply imperfectly but recognizably
  (threads × unroll 6.75×, everything 11.47×). The whole lab is one kernel seen
  through three independent kinds of parallelism: instruction-level, data-level,
  core-level. Once you see the decomposition, every systems paper's speedup table
  becomes legible.
- **SIMD's modest solo number is a roofline story.** SDOT does 16 MACs per
  instruction, yet solo SIMD gains only 1.91× — because at `-O0` with one core, decode
  overhead and memory traffic still dominate. Its real value appears *multiplied
  through* `all_techniques`, where threads supply bandwidth concurrency and unrolling
  hides latency. Speedups compose; they don't add.
- **Correctness is layout-deep.** The only way to be fast here is to exploit the
  interleaved packing, and the only way to be correct is to honor it exactly. The 15
  of 20 points per kernel being correctness is the course quietly telling you what
  production kernel work is actually like.

## 6. Lessons learned

- **Read the oracle before writing the kernel.** The repo ships a commented NEON
  production kernel; grounding every intrinsic choice against it (and the scalar
  reference) is what made five kernels pass sanity on the first on-device run.
- **Don't install toolchains you don't need.** The handout's Homebrew-LLVM path is a
  convention, not a requirement — system Apple clang already had the dotprod target.
  One Makefile line saved a multi-GB install; the shipped patch stays kernel-only
  either way.
- Ship the exact thing you measured: the submitted `lab5-ARM.patch` was regenerated
  from the benchmarked tree and diff-verified identical before calling this lab done.

## 7. Evidence

- All five implementations are in [`lab5-ARM.patch`](lab5-ARM.patch) — applies cleanly
  to a fresh `git clone --recursive https://github.com/mit-han-lab/tinychat-tutorial`
  (`git apply --check` verified on a pristine tree), and verified byte-identical to
  the kernels that produced the GOPs table above.
- The math contract and nibble↔activation pairing were verified against
  `reference.cc` and the repo oracle `kernels/neon/matmul_neon_int8_int4.cc`.
- Correctness ("Passed!") and the per-kernel GOPs were measured on-device with
  `./evaluate.sh`; the Status line says **completed** on that basis and no other.
