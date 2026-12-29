# 009: share the rows evenly

**Idea:** new, from the profile · **Branch:** `win/009-even-shares` (built on 008) · **Date:** 2026-12-29

## Before coding

**The question:** a pass that checks three guesses reads the same weights as a normal one, but takes 1.48 times as long. Why?

| Cycles, in thousands | 1 token | 4 tokens | Extra |
|---|---|---|---|
| NVFP4 12288 x 3072 | 146 | 187 | 41 |
| MXFP8 12288 x 3072 | 256 | 282 | 26 |
| NVFP4 3072 x 3072 | 43 | 75 | 32 |
| MXFP8 3072 x 3072 | 71 | 105 | 34 |

The extra time hardly depends on the size of the matrix, so it is neither arithmetic nor memory. It looks like a fixed cost per matrix.

**Hypothesis: the last round is nearly empty.** A warp takes 4 whole rows. A matrix of 3,072 rows has 768 such groups, 16.7 for each of the 46 cores. With four tokens a core has 16 warps. So 16 groups are done in the first round, and the 17th needs a second round, in which one warp works and 15 wait. That is 12 steps where 6.4 would do.

With one token there are 32 warps for those 17 groups: a single round, but with half of the warps idle. For 12,288 rows it is 67 groups on 32 warps, so 3 rounds instead of 2.1.

**The change:** cut each group of rows into pieces of 32 reads, and give every warp the same number of consecutive pieces. A group can then be spread over several warps. Each warp leaves its part of the sum in shared memory, and one of them adds the parts up, always in the same order so that results stay reproducible. `few_rows`, which did this for small matrices, is no longer needed: one kernel for all.

**Prediction**, from the number of steps, but never faster than with one token:

| 4 tokens | Steps now | Steps after | Cycles now | Expected |
|---|---|---|---|---|
| NVFP4 12288 x 3072 | 30 | 26 | 187 | 162 |
| NVFP4 3072 x 3072 | 12 | 7 | 75 | 44 |
| MXFP8 3072 x 3072 | 24 | 13 | 105 | 71 |
| The six matrices of the GDP together | | | 275 | 190 |

About 5.7 of 36.5 million cycles, so a checking pass takes 16% less. Normal passes perhaps 4% less. Decode x1.10, the rest unchanged.
