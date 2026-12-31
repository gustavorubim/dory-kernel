# 039. Precompute decode work boundaries at model load

**Branch** `win/039-job-bounds`

## Before coding

**Idea A27.** In [020](020-inputs-within-reach.md) the model loader divides simultaneous projections among the GPU cores in proportion to their work. After [037](037-decode-index.md) decode has a fixed job count for each kernel width. Every invocation still computes the first and last job with two divisions each. Compare a compact precomputed interval table to moving the invariant factors into the recorded operation. Prefill can keep its dynamic calculation. Verify the same boundary at each core for both row sizes and compare logits. No change in assignment is intended.

**Prediction.** Two dependent divisions and bounds checks may cost 150 cycles on the path of each of roughly 300 matrices. 45k / 25.8M = +0.17%. Avoiding work in idle blocks and letting the compiler better schedule loads might bring this to +0.5%. One 16-bit boundary per operation per core at 1,000 operations costs 94 KB. Decode ×1.005, prefill ×1.000, memory ×1.000, **score +0.5%**. Loading a table through an extra pointer could cost more than the arithmetic.

**Sources.** Local first_job and together(), 020, 037 and [038](038-walk-jobs.md).

## Result

**REJECT** on 406c49e, attempt 1. Median paired score change +0.18%, 4 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.365. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 293.14 | 293.63 |
| Prefill tok/s | 2010.80 | 2007.05 |
| Memory GB | 2.86790 | 2.86780 |

## Why

In the exploratory loader I compared every boundary for all 46 cores and both four- and eight-row jobs. Moving the division into a reciprocal or using a precomputed affine transform changed some integers at rounding boundaries, so I stopped those variants before timing. A shortcut for a matrix that owns the entire interval preserved the assignments but lost 0.42% on 24 fresh prompts and 0.35% on 36 real1 prompts.

The precomputed table preserved the partitions. Four-row endpoints round up again to eight-row endpoints. Both orders had identical outputs, with +0.07% and +0.21% on those two sets. All 128 logit vectors at 26 lengths matched the rebuilt main exactly.

## Lesson

Trading arithmetic for an indirect load does not remove the dependency on a job boundary. Saving the divisions bought very little despite an unchanged stack. Keep the original calculation.
