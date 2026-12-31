# 039. Precompute decode work boundaries at model load

**Branch** `win/039-job-bounds`

## Before coding

**Idea A27.** In [020](020-inputs-within-reach.md) the model loader divides simultaneous projections among the GPU cores in proportion to their work. After [037](037-decode-index.md) decode has a fixed job count for each kernel width. Every invocation still computes the first and last job with two divisions each. Compare a compact precomputed interval table to moving the invariant factors into the recorded operation. Prefill can keep its dynamic calculation. Verify the same boundary at each core for both row sizes and compare logits. No change in assignment is intended.

**Prediction.** Two dependent divisions and bounds checks may cost 150 cycles on the path of each of roughly 300 matrices. 45k / 25.8M = +0.17%. Avoiding work in idle blocks and letting the compiler better schedule loads might bring this to +0.5%. One 16-bit boundary per operation per core at 1,000 operations costs 94 KB. Decode ×1.005, prefill ×1.000, memory ×1.000, **score +0.5%**. Loading a table through an extra pointer could cost more than the arithmetic.

**Sources.** Local first_job and together(), 020, 037 and [038](038-walk-jobs.md).
