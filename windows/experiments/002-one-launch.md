# 002: one launch per pass

**Idea:** A1 · **Branch:** `win/002-one-launch` · **Date:** 2026-12-29

## Before coding

**Hypothesis:** a pass takes 13.3 ms, but its weights could be read in 8.3. Much of the rest is Windows: each kernel launch goes through the display driver, and a kernel that depends on the one before waits for it to be finished and the next to be started. The Mac's Metal has the same kind of gap, but a pass there takes 35 ms, so it mattered less.

**The change:** the engine already records a pass as a list. Instead of launching the operations one by one, launch the kernel once and let it work through the whole list. One block of threads stays on each of the 46 cores. After an operation that others depend on, the blocks wait for each other: each adds 1 to a counter in GPU memory and watches it until all have arrived. Watching with an *acquire* also empties the core's L1 cache, which is needed because GPU cores don't see each other's writes through it.

This is only safe because all 46 blocks fit on the GPU at the same time. If one had to wait for a free core, the others would wait for it forever.

**Microbenchmark** (`windows/tools/backends`): a chain of 660 small dependent kernels takes 3.5 to 5.6 ms with a launch each, and 0.78 ms with one launch. Matrix-vector speed rises from about 420 to 446 GB/s.

**Prediction:** 3 to 4 ms less per pass: 13.3 to about 9.8 ms, decode x1.35. That is above the 1.3x "suspicious" line, but the microbenchmark explains it. Prefill gains a little, since its operations are long. Memory unchanged.
