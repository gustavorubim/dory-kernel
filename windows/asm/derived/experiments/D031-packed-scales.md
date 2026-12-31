# D031 · Pack dense NVFP4 scales in their existing allocations

## Prediction before coding

Parent 84a09db. The D029 scale-reader study won 18/18 NVFP4 rounds at +3.902% on 17 large up projections. MXFP8 was flat. A second persistent scale buffer costs more in score than a gain on those projections alone. Store four rows of packed six-bit deltas in place with four base bytes per group of 32 columns of scale codes. This covers the three rows with overall range 64–66 in a query projection. Leave the separate sparse down format untouched.

Each 4 × 192-byte group has 384 bytes of low words, 192 bytes of upper bytes and 24 bytes of base codes, using 19 sectors versus 24. Each 4 × 16-byte adapter group has 32 + 16 + 4 bytes. One warp reads all input codes of a group before overwriting any. Pack once before the first embedding handoff and recognize a repeated address by a sentinel beyond the used data. The original host records the whole array of operations before inference, including when the first request is a trace. Update all decode widths and the prompt tile reader. Preserve the exact summation and all code bits. Add no host code or allocations.

At 12.5% of four-row cycles, up projections alone could save 0.125 × (1 - 1/1.039) = 0.47% of decode. Extending to roughly 30% of cycles with more conservative +2% for other dense NVFP4 projections gives 1 / (1 - .0047 - .175 × .0196) = 1.0082×. Expect flat memory. Extra prefill unpacking could cost 2% in prefill, for a net score of 1.0082 × .98^0.25 = 1.0031×. Check raw output before promotion. Sources are 055's Engine::record, Op and launch, the local CPU scan, the D029 scale microbenchmark and Gustavo's lossless packing suggestion.
