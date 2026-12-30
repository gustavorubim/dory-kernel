# 029. Narrow prefill matrix offsets

**Branch** `win/029-tile-offsets`

## Before coding

**Idea C6.** The inner tensor-core loop measured in 011 spent 80 of 371 instructions on address arithmetic. Test 32-bit element offsets for split inputs, packed weights and scales, separately and together. Preserve the two input halves and their accumulation order. The largest split array uses 32 × 768 × 32 = 786,432 elements. Even a VOCAB × FFN matrix would have only 1,610,612,736 elements. Use the existing 64-bit base pointers.

**Prediction.** Removing 20 address instructions per 371 cuts matrix time by at most 5.4% at equal throughput. At 70% of prefill this means 1 / (1 − .70 × .054) = 1.039× prompt speed, or about 2,070 tok/s. Decode ×1.000, memory ×1.000, **score +0.96%**. The smaller source could qualify as a simplification if performance holds. Check generated instructions and partial prompts on independent data before judging.

**Sources.** [011](./011-cheap-half.md) and the local engine's fixed dimensions in shared.h.

## Result

**MERGE** on 34269d4, attempt 1. Median paired score change -0.06%, 2 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.135. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 283.65 | 283.63 |
| Prefill tok/s | 1987.56 | 1991.87 |
| Memory GB | 2.86991 | 2.86993 |

## Why

The four inner loops contained 371, 393, 369 and 372 instructions on main, counting from the target of the back edge through the branch. With narrower input offsets alone the counts fell to 339, 363, 337 and 342. For weights alone they were 368, 416, 362 and 371. For both they were 336, 385, 330 and 340. All had 32 tensor instructions per loop. The combined candidate shares one index function between writing and reading the split input.

On two independent slices of the local real0 corpus at 127, 256, 511, 1024 and 2049 tokens, four alternating rounds averaged 2121.1 tok/s on main, 2128.1 for inputs, 2145.7 for weights and 2152.4 for both. All ten generations matched across runs. Main and the input variant were both slower in the first round, which inflated the pooled difference. The judge saw only +0.22% prefill.

## Lesson

Counted instructions do not all add time to a tensor-core loop. In particular, input indexing had the most consistent reduction in instructions and the smallest effect on elapsed time. Keep the shared index as a simplification.
