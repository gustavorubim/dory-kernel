# 046. Compute the dense piece quotient with a bounded integer reciprocal

**Branch** `win/046-piece-quotient`

## Before coding

**Idea A30.** A warp divides each piece index n by the number of pieces per row group d. For d and n small, the high half of (n + 1) × floor((2^32 − 1) / d) is exactly floor(n / d). The product before flooring is strictly below (n + 1) / d and at least (n + 1) / d − (n + 1) / 2^32. Since (n + 1) × d fits in 32 bits, that error cannot cross the lower integer boundary. Share the reciprocal across iterations. Keep the same partial sums, lane assignments, and order. Derive the actual maximum from the supported shapes and check it exhaustively.

**Prediction.** The dense projection and grouped matrix calls account for over half of 25.8 million cycles at width four. Saving 50 cycles per iteration × 10 iterations × 180 matrices would recover 90k cycles, about 0.35%. Expect decode ×1.0035, unchanged prefill and memory, score +0.35%. A reciprocal expensive enough to compute can erase that gain.

**Sources.** [037](037-decode-index.md), [038](038-walk-jobs.md), [039](039-job-bounds.md), and the dense matrix loop.

## Result

**REJECT** on 07cb05b, attempt 1. Median paired score change +0.57%, 5 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.447. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 295.71 | 297.18 |
| Prefill tok/s | 2010.57 | 2012.76 |
| Memory GB | 2.86806 | 2.86804 |

## Why

The decode upper bound is (131072 / 4 × 48 + 1) × 48, below 2^32. Compared the new expression against integer division for every d from 1 to 48 and every n from zero through 32768 × d, including the end sentinel. All 38,535,216 cases matched. Prefill retains ordinary division.

The eight-token stack fell from 280 to 264 bytes per thread. Two orders on 24 prompts gave 220.90 → 221.26 and 220.22 → 221.30 tok/s. Both outputs and estimated 1780 pass counts matched. The three full-context cases matched too. At 3968 + 128, decode changed from 178.13, 190.06 and 203.60 to 178.66, 190.80 and 203.77. Prefill changed from 2110.5, 2113.7 and 2113.6 to 2104.9, 2115.3 and 2114.3. Both peaked at 2874.22 MB dedicated, 81.79 MB shared with 7722 MiB free.

## Lesson

All five official pairs favored this branch. Keeping a separate exact formula costs three lines and relies on a bound. Retain the branch for review. Next look for useful ways to eliminate generality in the common dense matrix path.
