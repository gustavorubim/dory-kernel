# D017 · Multiply sparse NVFP4 weights and scales in exact half pairs

## Prediction before coding

Parent b675c9b. Combine D015's paired nibble expansion with D013's native E4M3 expansion in the sparse down projection. Each lane holds eight weights and eight scale bytes. Permute scale bytes 0 and 2 together, then 1 and 3. One half-pair multiply can do both products before widening. The remaining factor 2^-12 stays before the FP32 FMAs. No sum or source activation changes precision.

The original sparse order multiplies the unscaled weight at 2^-126 by the block scale, then applies 2^100. The proposed order uses 2^-14, then 2^-12. Even the smallest nonzero product 0.5 × 2^-9 × 2^-14 is one FP16 subnormal unit. Significands fit exactly. The local NVFP4 down projection scale bytes span 62 to 126 with no reserved codes. Verify all 16 nibbles against all 127 finite nonnegative scale encodings and signed zero.

Approximate the original per-eight cost as 22 unpack, 16 scale placement and 24 multiply operations. Replacing it with about 41 instructions could save one third of that part, or 10% of the 6.4% sparse group. Expect 1 / (1 - .064 × .10) = 1.0064× decode and score with unchanged prefill and memory. Sources include skip_zeros, D013, D015 and the D010 profile.
