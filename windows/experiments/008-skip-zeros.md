# 008: skip the zeros

**Idea:** B1, credit to 006 on the Mac · **Branch:** `win/008-skip-zeros` (built on 007) · **Date:** 2026-12-29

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
