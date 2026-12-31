# 036. Share the attention loop across decode and prefill

**Branch** `win/036-shared-attention`

## Before coding

**Idea A24.** [035](035-decode-read-ahead.md) improved long contexts by loading four keys and values in advance. [014](014-read-ahead.md) already uses this pattern in attention_many. Generalize that routine to one, two or four queries in decode and eight in prefill. Retain the online softmax normalization for decode, prompt normalization for prefill, and the reduction order. The existing sums_of_lanes handles a power of two of queries. Guard every read at page boundaries since twelve warps on the eight-token verifier do not divide 256.

**Prediction.** Removing the second attention loop should save roughly 35 source lines. The single-query version should deliver much of 035's measured +5.4% near 4k and +0.49% on the judge. Reusing each read for two queries may help when 48 blocks can stay busy, but fewer jobs can hurt. At a 10 ms pass, saving 0.05 ms from overlapped loads and spending 0.02 ms in extra shuffles predicts decode ×1.003, prefill ×1.000, memory ×1.000 and **score +0.3%**. Confirm on mixed contexts, then judge the simplest competitive case.

**Sources.** The existing local attention functions, sums_of_lanes from [017](017-lean-kernels.md), [023](023-grouped-attention.md) and [035](035-decode-read-ahead.md).
