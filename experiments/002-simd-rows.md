# 002: one SIMD group shares four rows

**Idea:** B1 and A1 · **Branch:** `exp/002-simd-rows` (built on 001) · **Date:** 2026-12-28

## Before coding

**Hypothesis:** 001 gives each GPU thread its own matrix row, so the 32 threads of a SIMD group read 32 places in memory, each far from the others. If the SIMD group instead works on 4 rows together, its lanes read neighbouring bytes, and one wide memory request serves all of them.

**Microbenchmark** (GB/s read, on battery, random weights; memory peaks near 100):

| Shape | FP4, thread per row | FP4, 4 shared rows | FP8, thread per row | FP8, 4 shared rows |
|---|---|---|---|---|
| 12288×3072 | 72 | 101 | 84 | 101 |
| 3072×12288 | 38 | 96 | 75 | 100 |
| 3072×3072 | 42 | 94 | 73 | 98 |

Decoding FP4 with bit shifts instead of a table was no faster once the rows were shared. 2, 8 or 16 rows per group were no better than 4.

**Prediction:** a token reads 3.69 GB. At about 97 GB/s that is 38 ms, plus a few ms for everything else, against 72 ms now. So decode should go from about 14 to 21-24 tok/s. This is above the 1.3x "suspicious" line, but below the 27 tok/s bandwidth cap. Prefill should not change.

## Result

**Verdict:** merge · **Score:** 1.344, +42.8% over 001, won 5 of 5 rounds · decode 14.7 → 21.6 tok/s, prefill 78 → 80, memory unchanged

**Was the prediction right?** Yes: 21.6 tok/s is inside the predicted 21-24, at the low end.

**Why the low end:** the big matrices alone would take 38 ms per token, and a token takes 46 ms. Timing the CPU and GPU separately showed the CPU is not the problem (0.2 ms to queue the work, 0.3 ms for the round trip). The rest is GPU time between and inside the small kernels. That is what 003 and 004 look at.

**Learned:** the order in which threads touch memory mattered far more than how the numbers are decoded. The same bytes, read by neighbouring lanes instead of scattered ones, arrive up to 2.5x faster.
