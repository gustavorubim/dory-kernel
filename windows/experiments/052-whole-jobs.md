# 052. Skip cross-warp reductions for single-piece projections

**Branch** `win/052-whole-jobs`

## Before coding

**Idea A36.** The 256-column adapter up projection is a single piece at all three weight formats. Every warp owns complete jobs, so its sums are final. Avoid the two shared-memory barriers and the reduction path after the loop. The operation still uses the grid-wide rendezvous before its output is consumed. The path never touches shared memory in this case.

**Prediction.** About 32 adapter up projections cost 16–18 thousand cycles each on four tokens. Saving 5% on 32 × 17000 cycles would recover 27k / 25.8M = 0.10%. Expect decode ×1.001, prefill ×1.000, unchanged memory and +0.1% score. Check the branch condition, exact outputs and full context before judging.

**Sources.** [047](047-dense-widths.md), [048](048-partial-sums.md), the existing per-operation profile and the dense matrix function.
