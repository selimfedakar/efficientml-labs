# Lab 5 — Build & Evaluate (Apple Silicon / QM_ARM)

The ARM/NEON kernels in [`lab5-ARM.patch`](lab5-ARM.patch) implement the five
optimized `w4a8` linear kernels for `mit-han-lab/tinychat-tutorial`. To reproduce
on an Apple Silicon Mac:

## 1. Clone the engine and apply the patch

```bash
git clone --recursive https://github.com/mit-han-lab/tinychat-tutorial
cd tinychat-tutorial
git apply /path/to/lab5-ARM.patch      # fills the QM_ARM TODOs in kernels/starter_code/
```

## 2. Dependencies

```bash
brew install boost llvm                 # Makefile uses /opt/homebrew/opt/llvm/bin/clang++
pip install requests tqdm               # for the model download script
```

## 3. (Optional) Download LLaMA2-7B-chat (QM_ARM) — ~3.5 GB

Only needed to run the interactive `./chat`; the correctness + GOPs grader uses a
synthetic linear test and does not require the full model.

```bash
cd transformer
python download_model.py --model LLaMA_7B_2_chat --QM QM_ARM
```

## 4. Evaluate each kernel (correctness + GOPs)

Run from `transformer/` (where `evaluate.sh`, the `Makefile`, and `test_linear` live):

```bash
cd transformer
./evaluate.sh reference
./evaluate.sh loop_unrolling
./evaluate.sh multithreading
./evaluate.sh simd_programming
./evaluate.sh multithreading_loop_unrolling
./evaluate.sh all_techniques
# or all at once:
./evaluate.sh
```

Each run prints a sanity check and one metrics line:

```
-------- Sanity check of <impl> implementation: Passed! -------
Section, Total time(ms), Average time(ms), Count, GOPs
<impl>, 1511.364990, 15.113000, 100, 17.344850
```

"Passed!" = correct (15 pts); the last column (GOPs) is the performance number to
record for the report. If a SIMD kernel reports FAILED, it is almost always the
low/high-nibble ↔ activation pairing (low half pairs with the even activation
half, high half with the odd half).

## 5. Submission patch

```bash
cd tinychat-tutorial
git diff > <studentID>-ARM.patch       # name required by the grader
```
