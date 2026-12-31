# 055. Avoid duplicate synchronization after matrix reductions

**Branch** `win/055-matrix-barriers`

## Before coding

**Idea A38.** At the end of a matrix, no other warp can reuse shared storage before an operation with wait=true enters meet, which begins with a block barrier. At the end of a launch the block exits. Keep the local barrier on grouped operations. The sparse down projection always waits before gather and needs its list-reading barrier only if it reuses that memory for partial sums. The warp counts and list in [045](045-active-prefix.md) are disjoint.

**Prediction.** Saving about 80 cycles on 220 projections works out to 17,600 / 25 million, +0.07%. Wider skew among warps may make the effect larger. Expect decode ×1.001, prefill ×1.000, memory ×1.000 and score +0.1%. Check full-context outputs, both timing orders, exact logits and the grouped operation cases.

**Sources.** The scheduler and matrix routines in kernels.cu, layer recording in dory.cpp, [052](052-whole-jobs.md) and 045.
