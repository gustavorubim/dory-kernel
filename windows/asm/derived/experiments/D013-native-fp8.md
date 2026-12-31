# D013 · Convert dense MXFP8 weights in pairs with the native FP8 instruction

## Prediction before coding

Parent f15280d. In dense decode replace the signed shift and mask sequence with cvt.rn.f16x2.e4m3x2 followed by two exact conversions to float. The original shift puts sign in bit 31 and seven magnitude bits in 26 through 20. This is the E4M3 number times 2^-120, including subnormals. Replace the common input factor 2^100 with 2^-20 once, leaving the final 2^20, the per-weight products, all sums and the rounding of each FMA intact. FP16 represents every finite E4M3 value exactly.

Scanning the local model gave 752,746,496 F8_E4M3 layer weights, no reserved ±NaN codes, scale bytes 97 to 119, no zero scales. Exhaustively check every finite value and scale in that interval including signed zero and inactive lanes. Both forms have normal power-of-two scale factors. This targets the supported model, with no prompt-specific decisions.

There are 11 shift and mask instructions per four dense MXFP8 weights. Two native pair conversions, four half-to-float conversions and one split should save about four of these. At 20% of decode time and a conservative 5% local improvement, expect 1 / (1 - .20 × .05) = 1.0101× decode and score. Expect unchanged prefill and memory. Risk is contention on the conversion pipeline. Sources include Windows 019, D010 and the local MXFP8 byte layout.
