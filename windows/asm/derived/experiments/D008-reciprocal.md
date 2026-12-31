# D008 · Divide dense job indices with one bounded integer reciprocal

## Prediction before coding

Parent d267186. Windows 046 saved 0.57% on an earlier engine. Here each decode matrix computes floor((2^32 - 1) / d) once, then replaces both the loop and the boundary quotient with the high word of (n + 1) times that reciprocal. For positive d and (n + 1) d < 2^32 the result is at least n / d and strictly less than (n + 1) / d before flooring. The largest dense dimension is bounded by the vocabulary, the most columns by FFN, d <= 48 and n <= 32768 d including the last boundary. Check this entire domain. Leave prompt arithmetic and all accumulations alone.

With roughly 180 matrices, 10 pieces and 65 saved cycles per piece the estimate is 117,000 / 25,800,000 or +0.45% decode and score. Prefill and memory should stay level. Extra live registers could eat this gain. Sources are the local Windows 046 note, kernels.cu matrix() and the recovered decode loops.
