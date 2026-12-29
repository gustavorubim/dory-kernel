# 009: share the rows evenly

**Idea:** new, from the profile · **Branch:** `win/009-even-shares` · **Date:** 2026-12-29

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

## Result

**Verdict:** merge · **Score:** 3.678, +14.1%, won 4 of 5 rounds · decode 175.1 → 198.2 tok/s, prefill 1,453 → 1,506, memory unchanged, answers identical

**Was the prediction right?** Yes, and a little more. Decode x1.13, x1.10 predicted. In thousands of cycles:

| 4 tokens | Before | Predicted | After | With 1 token |
|---|---|---|---|---|
| NVFP4 12288 x 3072 | 187 | 162 | 152 | 140 |
| NVFP4 3072 x 3072 | 75 | 44 | 51 | 46 |
| MXFP8 3072 x 3072 | 105 | 71 | 77 | 71 |
| The six matrices of the GDP together | 275 | 190 | 217 | 190 |
| A whole pass | 36,484 | 30,800 | 30,041 | 25,048 |

A checking pass now costs 1.2 normal ones, not 1.48. The engine uses that price to decide how many guesses to check, so I changed it from 1.4 to 1.2. That brought 2.5% on the benchmark and nothing on the holdout.

**On the holdout** decode went from 133.9 to 142.7 tok/s, x1.07, against x1.13 on the benchmark. Fewer guesses are right there, so there are fewer checking passes to speed up.

**Prompts gained 4%** without my aiming for it: the few BF16 matrices still use this kernel, with 64 groups of four tokens, and take half the time.

**Normal passes lost 2%**, in matrices with 256 rows or fewer. First it was 7%, for two reasons:
- The loop that adds up divided by the number of warps, which the compiler did not know. A GPU has no instruction for dividing whole numbers, so each division became dozens. As a constant, it is a shift.
- 12 pieces were spread over 32 warps, and that loop also visited the idle ones.

I looked for the remaining 2% (the loop, the order of the jobs) and found 0.5% at most. Not worth the extra code.

**A test that fooled me for a moment:** with three engines loaded, the third was 20% slower. Each takes 3.5 GB, and the card has 12 GB of which other programs use 2.8. The third had spilled into the PC's own memory. Two at a time from now on.

**Learned:**
- **Compare the extra time with the size of the work.** A cost that is the same for large and small matrices is neither arithmetic nor memory. That one table led straight to the cause.
- **Count the rounds.** 17 jobs for 16 workers take as long as 32. Cut the work finer than the number of workers, or share it exactly.
- One kernel that shares evenly replaced two: 13 lines fewer.
