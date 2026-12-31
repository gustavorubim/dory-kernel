# D006 · Apply weight streaming to the prefill tiles

## Prediction before coding

Parent 0a98bb3. Only the decode matrices use the accepted no-allocation policy. Test it in the four tensor helpers. Apply it to packed weights, keeping scales and D005's 16-byte activation reads cacheable. The column-interleaved layout makes some reads spatially adjacent across warps, so bypassing L1 could lose reuse.

The D005 profile spends 19.2% in NVFP4 down projection and at least another 26.3% across the three largest other matrix groups. If the policy saves 4% on 65% of prompt time, prefill should rise 1 / (1 − .65 × .04) = 1.027× and score 1.0066×. Expect flat decode and memory. Inspect the native cache hints and numerical equivalence.

Sources include D003 and D005, and the four NVFP4 and MXFP8 tile implementations and turned_load in Windows 055.
