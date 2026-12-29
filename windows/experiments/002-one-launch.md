# 002: one launch per pass

**Idea:** A1 · **Branch:** `win/002-one-launch` · **Date:** 2026-12-29

## Before coding

**Hypothesis:** a pass takes 13.3 ms, but its weights could be read in 8.3. Much of the rest is Windows: each kernel launch goes through the display driver, and a kernel that depends on the one before waits for it to be finished and the next to be started. The Mac's Metal has the same kind of gap, but a pass there takes 35 ms, so it mattered less.

**The change:** the engine already records a pass as a list. Instead of launching the operations one by one, launch the kernel once and let it work through the whole list. One block of threads stays on each of the 46 cores. After an operation that others depend on, the blocks wait for each other: each adds 1 to a counter in GPU memory and watches it until all have arrived. Watching with an *acquire* also empties the core's L1 cache, which is needed because GPU cores don't see each other's writes through it.

This is only safe because all 46 blocks fit on the GPU at the same time. If one had to wait for a free core, the others would wait for it forever.

**Microbenchmark** (`windows/tools/backends`): a chain of 660 small dependent kernels takes 3.5 to 5.6 ms with a launch each, and 0.78 ms with one launch. Matrix-vector speed rises from about 420 to 446 GB/s.

**Prediction:** 3 to 4 ms less per pass: 13.3 to about 9.8 ms, decode x1.35. That is above the 1.3x "suspicious" line, but the microbenchmark explains it. Prefill gains a little, since its operations are long. Memory unchanged.

## Result

**Verdict:** merge · **Score:** 1.123, +11.8%, won 5 of 5 rounds · decode 75.5 → 86.1 tok/s, prefill 393 → 361, memory unchanged, answers identical

**Was the prediction right?** The direction was, the size wasn't: 1.9 ms saved per pass instead of 3 to 4.

**Why:** the new profiler (`DORY_PROFILE=1`) gives a core's clock after each operation. A pass is now 11.2 ms, of which the bytes explain about 7.9. The launches are gone, but the small operations are slow by themselves:

| Operation | Time | Its bytes would take |
|---|---|---|
| Norm of 3,072 numbers | 3.0 µs | almost nothing |
| Gate | 5.9 µs | almost nothing |
| FP8 matrix, 256 x 3072 | 10 µs | 1.7 µs |
| Picking the best word | 80 µs | almost nothing |

They read a little, wait for it, and read a little more. In a large matrix, other threads fill that waiting time. In a small one there are none.

Prefill got 8% slower. I did not find out why. That kernel is about to be replaced.

**Learned:**
- On Windows, launching a kernel is expensive enough to change the design of the engine.
- A kernel that stays on the GPU can time itself, at almost no cost.
- Removing a wait shows the next one. My microbenchmark had small kernels that did nothing but the norm on one core, so it could not show that the other operations are slow on their own.
