# D025 · Resolve the two supported dense widths before the decode loop

## Prediction before coding

Parent a2c2093. All scanned dense matrices in the supported model have 3,072 or 256 columns. Only the dedicated sparse path receives 12,288. A group of 32 lanes therefore takes 12 or one pieces for MXFP8 and BF16 and six or one for NVFP4. Use one comparison to select the widths and replace quotient by either identity or unsigned division by the constant. The MXFP8 and BF16 lengths are multiples of 32 reads, while the narrow NVFP4 adapter has 16. Retain its partial-warp guards and leave the summation order unchanged.

Windows 047 gained 0.76% on an older engine. D008 increased register pressure with a general reciprocal. Avoid the lookup and the general division. Saving 100 cycles over nine iterations for 180 calls is 162k / 24.3M or +0.67% decode and score. Expect unchanged prefill and memory. Sources include Windows 047, D008 and the D024 shape check. Check all alignment and quotient cases against the original.
