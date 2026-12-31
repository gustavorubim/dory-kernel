# 037. Eliminate redundant group divisions in decode matrices

**Branch** `win/037-decode-index`

## Before coding

**Idea A25.** The live profile after 036 recorded 932 four-token verifier passes and 197 eight-token passes over 24 varied questions. For four tokens the two 12288 × 3072 formats alone took 5.82 of 25.79 million cycles. Many smaller matrices reuse the same job loop. It divides each job by the row group count to locate a batch of tokens. Decode always has a single such batch because launch selects an upper bound on the actual number of tokens. Let the compiler know that. Keep all pieces of each job assigned to the same lanes and in the same order.

**Prediction.** If 180 matrix calls per pass remove 300 cycles of address work at entry and another 400 during the loop, 126,000 / 25.79 million = 0.49%. Removing register pressure from the eight-token path may help too. Decode ×1.005, prefill ×1.000, memory ×1.000, **score +0.5%**. Compare code generation and timings including one-token decode and prefill. Consider simplifying the old full-precision fallback as part of sharing the index.

**Sources.** The 036 live profile, [029](029-tile-offsets.md) and the local matrix job loop.
