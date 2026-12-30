# 029. Narrow prefill matrix offsets

**Branch** `win/029-tile-offsets`

## Before coding

**Idea C6.** The inner tensor-core loop measured in 011 spent 80 of 371 instructions on address arithmetic. Test 32-bit element offsets for split inputs, packed weights and scales, separately and together. Preserve the two input halves and their accumulation order. The largest split array uses 32 × 768 × 32 = 786,432 elements. Even a VOCAB × FFN matrix would have only 1,610,612,736 elements. Use the existing 64-bit base pointers.

**Prediction.** Removing 20 address instructions per 371 cuts matrix time by at most 5.4% at equal throughput. At 70% of prefill this means 1 / (1 − .70 × .054) = 1.039× prompt speed, or about 2,070 tok/s. Decode ×1.000, memory ×1.000, **score +0.96%**. The smaller source could qualify as a simplification if performance holds. Check generated instructions and partial prompts on independent data before judging.

**Sources.** [011](./011-cheap-half.md) and the local engine's fixed dimensions in shared.h.
