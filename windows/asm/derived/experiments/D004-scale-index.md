# D004 · Drop signed rounding from MXFP8 scale indexing

## Prediction before coding

Parent 63cb2c6. The grouped matrix loop computes one scale index per eight-byte weight read as i / 4. The compiler corrects negative values before shifting. Dense i is row × (columns / 8) + min(read, reads − 1), with real rows, positive matrix dimensions and nonnegative lane indices. Even the full 131072 × 3072 projection has 50,331,648 eight-byte reads, below signed 32-bit range. Replace the four-instruction signed sequence with a logical shift at 4 + 4 + 8 sites.

D003's four-row profile gave 10.6% to the largest MXFP8 projections and around 30% in all. If saving 12 instructions in a roughly 350-instruction inner block saves 1% after memory overlap, predict 0.30% decode and score, flat prefill and memory. A 48-line removal could qualify as simplification even with no speed signal. Check each removed temporary has no other uses. Keep all weights, scale bytes, multiply and summation order intact.

Sources include D003's 256+128 development profile and Mxfp8 in the 055 kernels.
