# D009 · Read four adjacent NVFP4 scales at once during prefill

## Prediction before coding

Parent aa57d6f. In the row-major NVFP4 tensor loop, load two aligned 32-bit words for the two rows instead of eight separate scale bytes. The scale stride is cols / 16, a multiple of four. Each iteration starts at b divisible by four, on a 256-byte aligned arena. Permute one byte into positions 0 and 2, clear 1 and 3, then shift left by seven to reproduce byte times 0x00800080. Check every byte and position. Keep the residual and high tensor paths intact.

The large NVFP4 up projection alone costs 12% of prefill and other row-major matrices use this helper too. Estimate 30% affected and 6% time saved locally, around 1.8% more prefill, +0.45% score and flat decode and memory. The wide load removes six issued reads but the extraction could add pressure. Sources include kernels.cu Nvfp4Tile, the 256-token profile, D005 and D007.
