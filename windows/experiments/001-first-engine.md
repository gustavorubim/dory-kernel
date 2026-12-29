# 001: the simplest correct engine

**Idea:** milestone M1 · **Branch:** `win/001-first-engine` · **Date:** 2026-12-29

## Before judging

**Goal:** not a speed experiment. A readable C++ and CUDA engine that matches the reference, so later branches have something to improve.

**Taken from the Mac climb from the start**, because they shape the code:
- Weights stay in NVIDIA's own formats. The baseline expands FP8 to 16 bits.
- Loop conditioning is computed once at load, and the head runs only on tokens that need it.
- The threads that run together (a warp of 32) share 4 matrix rows and split the columns, so they read neighbouring bytes.
- The embedding table stays in a mapped file.

Not taken yet: skipping zeros, guessing words, the 5-bit head and a real matrix kernel for prompts. Each gets its own experiment, because what a trick is worth depends on the machine.

**Design:** a pass is recorded once as a list of about 660 operations. One kernel can run any of them. For now, each is launched separately.

**A trick for unpacking:** 4-bit and 8-bit floats become 32-bit floats by moving their bits into place. The result is off by a fixed power of two, which is multiplied away at the end. This also works for zero and the smallest numbers, because NVIDIA GPUs handle tiny 32-bit floats at full speed.

**Prediction:** reading 3.69 GB at 430 GB/s takes 8.6 ms, and 660 launches at 5 to 8 µs add 3 to 5 ms: 74 to 86 tok/s, against 64 for llama.cpp. Prompts will be much slower than llama.cpp, since four tokens at a time is not a matrix kernel. (A quick check while testing the judge's memory count showed 76 and about 400 tok/s, so this is no longer a blind prediction.)

## Result

**Verdict:** merge · **Score:** 1.002 · decode 75.3 tok/s (llama.cpp 64.2), prefill 391 (1,718), memory 3.36 GB (5.13)

**Was the prediction right?** Yes, at the low end of 74 to 86 tok/s. The answers match the NumPy reference as closely as the Mac's first engine did (KL 8e-8).

**Learned:**
- 1,024 threads per core get only 64 registers each. Unpacking weights for four tokens needs about twice that, so that kernel runs 512 threads. The Mac climb met the same limit in 010.
- A pass takes 13.3 ms, and reading the weights accounts for about 8.5. The other 5 ms are the next target.
- The first memory count was wrong in our favour: it charged llama.cpp 4.5 GB for a file it had finished with. Look at a number that seems too good before enjoying it.
