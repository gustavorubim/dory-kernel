# D002 · Bypass L1 allocation on dense weights

## Prediction before coding

Parent 0784d62. Keep activation and scale reads unchanged. A warp loads a stripe of packed weights once for a verified group, while many warps need the same activation vectors. A four-row 3072-wide vector set occupies 4 × 3072 × 4 = 49,152 bytes. Each SM sees about 21.2 MB / 46 = 461 KB of packed traffic for a single NVFP4 up projection. Test ld.global.L1::no_allocate on matrix words to protect activation lines during that stream. D001 showed a pure global address qualification was nearly flat.

If fewer activation misses save 6% on roughly 60% of decode, predict 1 / (1 − .60 × .06) = 1.037× decode and score. Expect unchanged prefill and memory. Hidden risks are lost sharing between partial reads, instruction scheduling and L1 write policy interaction. Preserve all FP operations.

Sources include D000, D001 and the matrix layout in Windows 055 kernels.cu.
