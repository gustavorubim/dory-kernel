# 048. Index partial matrix sums by which warp starts the job

**Branch** `win/048-partial-sums`

## Before coding

**Idea A32.** A warp can finish a job it entered partway through and can start one that ends after it. Only the warp that owns the first piece can store a partial sum for the latter case. Give that sum one slot and the continuation another. The second warp combines contributions in increasing warp order, starting with the previous warp. This avoids re-evaluating each warp's starting index to select the slot. An empty warp always starts at the end of all pieces, so the existing loop bound excludes it.

**Prediction.** The four-token dense loop accounts for over half a pass. Saving about 300 cycles on each of 180 shared reductions per 25.8 million cycles would improve decode by .21%. Allow prefill ×1.000, memory ×1.000, decode ×1.002, score +0.2%. Compare sharing schedules, exact logits, generations and peak memory.

**Sources.** [037](037-decode-index.md), [047](047-dense-widths.md), the existing first_job and matrix code.

## Result

**MERGE** on 553b1f0, attempt 1. Median paired score change +0.22%, 4 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.418. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 295.52 | 296.00 |
| Prefill tok/s | 2012.71 | 2009.13 |
| Memory GB | 2.86806 | 2.86790 |

## Why

A warp has at most two partial sums. It can continue an existing job and finish with a different job that it begins. The second warp of a shared job reads the beginning sum from the previous warp and continuation sums from itself onward. Empty warps are already excluded by the upper bound. A CPU check exercised 5760 schedules with 12, 16 and 32 warps and 1–48 pieces per job. Every partial sum was read exactly once.

Reusing the first-piece predicate for the store and initializing the partial accumulator directly gave 220.79 → 221.18 and 220.21 → 221.22 tok/s. The prior implementation of the new slots gave 221.18 → 221.25 and 220.21 → 221.12. Both versions matched all 16,777,216 logits over 26 lengths and all generated tokens. Wide stack 280 → 288 bytes per thread. On 3968 + 128, decode changed from 178.37, 190.59 and 203.09 to 178.51, 190.41 and 203.46. Prefill moved from 2104.0, 2115.5 and 2112.2 to 2104.9, 2114.5 and 2110.4. Both peaked at 2874.22 MB dedicated and 81.79 MB shared, minimum free 7722 MiB.

## Lesson

The warp owning the beginning is already known to the warp performing the reduction. Removing redundant schedule arithmetic works across all three widths. The small gain tracked the original prediction.
