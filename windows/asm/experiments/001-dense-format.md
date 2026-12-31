# A001 · Select the dense weight format once

## Prediction before coding

Parent ab1574e, source identical to A000. Each matrix has one known weight format. The interpreter currently computes format flags, both layout addresses and possible decode paths for every single column. Branch once before the warp's column loop to select the BF16, MXFP8 or NVFP4 instructions. Dense matrices are row-major. Leave sparse and tensor paths unchanged.

The A000 profile on a development prompt (256+64) attributes 74.5% of a four-row pass to dense 3072-column groups. Removing a quarter of those cycles predicts 1 / (1 − 0.745 × 0.25) = 1.229× decode. Expect 1.00× prefill and memory, hence about 1.23× score. A larger instruction footprint can increase spills and affect untouched paths. Require the original summation order, correct scale indexing and unchanged handling of subnormals.

Sources include the assembly A000 profile, src/gpu/matrices.ptx and the Windows 055 format definitions.
