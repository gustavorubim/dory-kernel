# 008: skip the zeros

**Idea:** B1, credit to 006 on the Mac · **Branch:** `win/008-skip-zeros` · **Date:** 2026-12-29

## Before coding

**Hypothesis:** the MLP's activation is relu², which gives exact zeros. On the Mac, only 12% of the 12,288 inputs of `down_proj` were non-zero. A zero makes a whole column of the matrix irrelevant, so there is no need to read it. These 33 matrices are 19% of a pass for one token, and 20% of a pass that checks guesses.

**Storage:** by column, so that a skipped column is one skipped piece of memory. The prompt kernel needs the same matrices, and keeping a second copy would cost 0.7 GB. So both kernels must like the new order:
- The tensor cores take 16 rows at a time, and a lane holds rows i and i + 8. Those two are stored next to each other, so one read serves both.
- The 16 warps of a core work on 256 neighbouring rows, in step since 005. In a 4-bit column those are 128 bytes: exactly one cache line.
- A kernel turns the matrices around once, at load.

**The kernel for 1 to 4 tokens:**
1. Every core makes its own list of the columns that are non-zero for any of the tokens. Reading 48 KB from the L2 cache is cheaper than waiting for another core to do it.
2. The cores divide the rows, in units of 8, and the warps of a core divide the list. Nothing has to be added up between cores.
3. The warps add up their sums in shared memory.

**Prediction**, in thousands of cycles per 4-bit matrix:

| | Now | Bytes left | Expected |
|---|---|---|---|
| 1 token, 12% of the columns, 79% of the scales | 146 | 4.1 of 21 MB | 32 |
| 4 tokens, if 35% of the columns are needed | 226 | 8.8 MB | 66 |

That saves 15% of a normal pass and 14% of a checking pass: decode x1.16. Prompts and memory unchanged.

## Result

**Verdict:** merge · **Score:** 3.225, +11.0%, won 5 of 5 rounds · decode 157.8 → 175.2 tok/s, prefill and memory unchanged, answers identical

**Was the prediction right?** Roughly: x1.11 for decode, x1.16 predicted. In thousands of cycles per 4-bit matrix:

| | Before | Predicted | After |
|---|---|---|---|
| 1 token | 146 | 32 | 41 |
| 4 tokens | 224 | 66 | 93 |
| `gather`, a new step to add up the cores | | 0 | 10 |

The bytes were right: one token needs 12% of the columns, four tokens together 27%. What I missed is in the two failed steps below.

**This gain is real for any text.** Benchmark x1.11, holdout x1.11 (120.0 → 133.7 tok/s). The guesses of 006 and 007 helped the benchmark far more than the holdout. Zeros don't depend on the question.

**Three designs:**

| | 1 token | 4 tokens |
|---|---|---|
| A. Every core takes some of the *rows*, and all the columns that matter | 48 | 156 |
| B. Every core takes some of the *columns*, with all rows, and `gather` adds up the cores | 56 | 152 |
| C. The same, but the results are written in another order | 43 | 114 |
| D. The same, fetching 2 columns ahead instead of 4 | 41 | 93 |

- **A looked best on paper**, because nothing had to be added up between cores. But every core then needs all the inputs and a sliver of every column. With the same data repeated from the cache instead of from memory, it was no faster: the way from the L2 cache to the cores was full.
- **B was no better, until I timed its phases.** Writing the results took 50,000 cycles with four tokens, for 2.2 MB. A small benchmark showed why:

| Writing 2.2 MB | Cycles |
|---|---|
| Each lane writes 8 numbers in a row | 48,483 |
| Each lane writes 2 x 16 bytes in a row | 10,605 |
| Neighbouring lanes write neighbouring numbers | 6,682 |

- **C** only changes that order: 50,000 → 3,500 cycles.
- **D** I can't fully explain. Columns fetched together often share a line of scales, which is then asked for more than once. Avoiding that by hand gave a third of the gain.

**Learned:**
- **Reads are gathered per warp, and so are writes.** 32 lanes that write 32 neighbouring numbers make one request. If each lane writes a row of its own, that is 8 requests that each touch 8 cache lines.
- **Give each core its own bytes.** Work that divides the rows of a matrix by column makes all cores fetch the same lines. Adding up afterwards costs less.
- Time the phases inside a kernel before you improve it. I would not have looked at the store.
- The tensor cores don't care about the order: prompts are as fast with this matrix stored by column.
