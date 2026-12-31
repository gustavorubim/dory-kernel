# A001 · Select the dense weight format once

## Prediction before coding

Parent ab1574e, source identical to A000. Each matrix has one known weight format. The interpreter currently computes format flags, both layout addresses and possible decode paths for every single column. Branch once before the warp's column loop to select the BF16, MXFP8 or NVFP4 instructions. Dense matrices are row-major. Leave sparse and tensor paths unchanged.

The A000 profile on a development prompt (256+64) attributes 74.5% of a four-row pass to dense 3072-column groups. Removing a quarter of those cycles predicts 1 / (1 − 0.745 × 0.25) = 1.229× decode. Expect 1.00× prefill and memory, hence about 1.23× score. A larger instruction footprint can increase spills and affect untouched paths. Require the original summation order, correct scale indexing and unchanged handling of subnormals.

Sources include the assembly A000 profile, src/gpu/matrices.ptx and the Windows 055 format definitions.

## Evidence

The exact tested commit was 84a8219. All 80 trace comparisons passed, worst relative L2 0.000192316. Golden KL 7.8963e−8, top-1 100%, token gap zero. The independent checks matched 240 greedy outputs and all 128 at full context. The latter used 2.851 GB dedicated, 81.8 MB shared and left at least 8,082 MiB free.

The pipeline grew from 8,272 to 8,784 disassembled instructions, with the same 128 registers and 32 KiB shared memory. Static spill stores and loads dropped from 100 and 140 bytes to zero. Median rates reached 24.418 decode and 302.222 prefill tokens/s, with 2.843 GB counted memory. The five paired ratios were 1.06594, 1.06763, 1.06755, 1.06819 and 1.06577. Score 0.33118. See [the separate ledger](ledger.jsonl).

## Verdict and lesson

**Merge on the handwritten line** with 5/5 wins and +6.76% paired score. It falls short of the predicted +23%. A large time share gives an upper bound. Moving the format decision leaves the memory reads and arithmetic for every element. Eliminating the reported spills alone explains neither the gain nor the remaining gap. The score is still about 5.1% of frozen 055. The owner requested a new primary comparison starting directly from 055's embedded PTX. This branch is retained independently.
