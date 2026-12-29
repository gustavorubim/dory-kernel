# 009: find the best word without scoring them all exactly

**Idea:** A6 · **Branch:** `exp/009-head-sketch` (built on 006) · **Date:** 2026-12-28

## Before coding

**Hypothesis:** the output head multiplies the final state `x` by 131,072 rows of 3,072 weights (415 MB, 13.5% of what a token still reads) only to find the largest result. A rough score with a proven error limit is enough to rule out almost every word.

**The proof:** store a 4-bit copy `Q` of the head, and for each row the length of what was lost, `‖W − Q‖`. By the Cauchy-Schwarz inequality the exact score differs from the rough one by at most `‖W − Q‖ · ‖x‖`. So:
1. Compute all rough scores on the GPU with the existing NVFP4 kernel.
2. Compute the exact score of the word with the best rough score.
3. Any word whose rough score plus its limit is below that cannot win. Compute the exact scores of the rest on the CPU.

The answer is always the true maximum. A bad day only makes it slower.

**Measured first** (words left to check, out of 131,072, 465 positions):

| 4-bit copy | Model's own text: median | 90% | 95% | Ordinary text: median |
|---|---|---|---|---|
| 16 even levels, scale per 16 | 2 | 60 | 172 | 500 |
| 16 even levels, scale per 32 | 2 | 138 | 420 | 1,696 |

NVFP4's uneven levels lose slightly more (0.087 of the row length against 0.081), but need no new kernel, so that is what I'll use. Keeping only the most important dimensions instead of fewer bits did not work at all: over 90% of the words stayed possible.

**Memory:** the exact head no longer goes to the GPU. The CPU touches only the few rows it checks, so 415 MB becomes 227 MB.

**Prediction:** the head takes 5 ms per token. Reading 227 MB instead of 415 saves about 2.3 ms of 37: +6% decode. Memory 3.01 → 2.82 GB: +3% score. Together about +9%.

## What changed while building

The first version was correct but no faster. The typical token left 15 words to check, but one in ten left over 11,000 (worst: 83,934), and checking those on the CPU ate the gain. My estimate above was for even levels, on friendlier positions.

**Fix:** the limit is (weights lost) × (length of `x`), and `x` is far from even: half of its energy sits in 512 of its 3,072 coordinates. The final norm's own weights say which ones, so no example text is needed. The columns are now sorted that way, and the first 512 get a second 4-bit layer that stores most of what the first one lost, with separate limits for the two parts. It costs 38 MB.

| Words left to check | Median | 90% | Worst |
|---|---|---|---|
| Rough copy only | 15 | 11,258 | 83,934 |
| With the fine layer | 3 | 196 | 1,653 |

Both versions generate exactly the same text as `main` on five prompts. New memory estimate: 415 MB becomes 266 MB, plus the few exact rows the CPU touches.

