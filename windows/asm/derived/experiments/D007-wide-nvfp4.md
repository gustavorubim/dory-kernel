# D007 · Pair adjacent row-major NVFP4 tile reads

## Prediction before coding

Parent b4e33cb. In the NVFP4 tensor helper each row visits four 16-element tiles, eight packed bytes apiece. The row stride is columns / 2, always a multiple of 16 in these projections. The first tile index is a multiple of four. Thus both offsets 0 and 16 are 16-byte aligned within each 32-byte group. Read two tiles together without changing any shifts, scale accesses or matrix arithmetic. The turned down projection has a different layout and stays unchanged.

Saving four loads out of roughly 350 instructions over 30% of prefill predicts 1 / (1 − .30 × 4 / 350) = 1.0034× prefill, 1.0009× score and flat decode/memory. D005 showed that reducing memory instructions may help more than this estimate. The larger live set may also increase spills. Check the disassembly and apply the simplification rule only if the source truly shrinks and the measured ratio allows it.

Sources are the D005 and D006 results, the NVFP4 helper, and the original tensor tile indexing in kernels.cu.
