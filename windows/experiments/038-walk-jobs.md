# 038. Walk consecutive matrix jobs without repeated division

**Branch** `win/038-walk-jobs`

## Before coding

**Idea A26.** After [037](037-decode-index.md) each warp owns a contiguous interval of matrix pieces. It still divides the current piece number by a runtime width on every iteration. Compute the first job once and increment at job boundaries. Compare an incrementing counter, a loop over jobs with a freshly initialized accumulator, and specializing common widths at the quotient only. Keep the exact piece order and partial sums. The last and first shared jobs still need to be combined by the second warp.

**Prediction.** With 180 matrix calls, eight pieces per active warp and about 12 avoided instructions per piece there are roughly 17,000 warp instructions saved on one warp per block. Sixteen warps per block and four issuing partitions would put that at 69,000 cycles, about 0.27% of a four-token pass. A shorter dependency chain might double that gain. Decode ×1.005, prefill ×1.000, memory ×1.000, **score +0.5%**. Check generated code and full logits, including one-column-piece matrices.

**Sources.** The local matrix loop in 037, [017](017-lean-kernels.md), [020](020-inputs-within-reach.md).

## Result

**REJECT** on 6ec8324, attempt 1. Median paired score change +0.01%, 3 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.354. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 293.03 | 293.25 |
| Prefill tok/s | 2008.17 | 2005.82 |
| Memory GB | 2.86796 | 2.86992 |

## Why

The simple counter won by 0.04% on 24 fresh questions and 0.16% on 48 real1 questions, both at 160 generated tokens in two orders. It added 16 bytes of stack per thread on eight-token passes. Zero-initializing the accumulator at declaration changed little. Unsigned division was within 0.1% on both sets. The common-width shortcut lost 0.22% and 0.12%. Nesting loops by job first cost 1.24–1.67% while increasing stack use from 280 to 344 or 384 bytes per thread. Even with one fewer division the four-token kernel had 10368 instructions versus 10304. The counter returned equal logits at all 128 checked positions across 26 prompt lengths.

## Lesson

The job number is now carried from iteration to iteration. That dependency and the extra live state offset a division that used to run independently of the accumulator. The old formula directly describes the piece being processed. Keep it.
