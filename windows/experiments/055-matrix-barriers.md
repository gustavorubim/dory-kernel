# 055. Avoid duplicate synchronization after matrix reductions

**Branch** `win/055-matrix-barriers`

## Before coding

**Idea A38.** At the end of a matrix, no other warp can reuse shared storage before an operation with wait=true enters meet, which begins with a block barrier. At the end of a launch the block exits. Keep the local barrier on grouped operations. The sparse down projection always waits before gather and needs its list-reading barrier only if it reuses that memory for partial sums. The warp counts and list in [045](045-active-prefix.md) are disjoint.

**Prediction.** Saving about 80 cycles on 220 projections works out to 17,600 / 25 million, +0.07%. Wider skew among warps may make the effect larger. Expect decode ×1.001, prefill ×1.000, memory ×1.000 and score +0.1%. Check full-context outputs, both timing orders, exact logits and the grouped operation cases.

**Sources.** The scheduler and matrix routines in kernels.cu, layer recording in dory.cpp, [052](052-whole-jobs.md) and 045.

## Result

**MERGE** on 1022f21, attempt 1. Median paired score change -0.14%, 2 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.458. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 298.13 | 297.97 |
| Prefill tok/s | 2010.45 | 2005.88 |
| Memory GB | 2.86811 | 2.86804 |

## Why

Conditionally skipping the final dense barrier as well gave −0.11% and +0.04% on 24 prompts. Keep dense projections unchanged. They can run in groups without a rendezvous. The sparse projection always produces the input for gather. The required grid rendezvous before gather already starts with a block barrier. In the single-token case we still need a barrier before overwriting the list and another before reading those partial sums. The multi-token version never reuses the list, and the count and list arrays have disjoint addresses. This leaves exactly the barriers required for each dependency.

Both variants matched 16,777,216 logits across 26 lengths. The sparse version changed decode from 222.63 → 222.62 and 222.21 → 222.48 tok/s. Both needed an estimated 1780 passes. At 3968 + 128 decode moved from 179.21, 191.53 and 204.51 to 179.43, 191.51 and 205.02. Prefill went from 2110.9, 2111.6 and 2108.4 to 2109.3, 2111.8 and 2110.1. All outputs matched. Both used 2874.22 MB dedicated and 81.79 MB shared with at least 7776 MiB free.

## Lesson

The saved waiting time is tiny compared with the cost of streaming and unpacking columns. Keep the simpler sparse path and preserve its dependency on gather. The official result was inside the simplification tolerance with two winning pairs.
