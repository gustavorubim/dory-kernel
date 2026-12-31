# D011 · Keep a second row-major layout of eight NVFP4 down projections

## Prediction before coding

Parent 48356f2. The owner suggested using the spare VRAM for a second copy of the model. Most weights already remain on the device. The most direct opportunity is the column-turned NVFP4 down projection, with narrow scattered reads for prefill. Preserve a row-major copy at load time for the first eight eligible matrices in load order. Every prefill operation with matching weight and scale pointers can then use the wide row kernel. All other operations, including decode, keep the 055 layout. No prompt, score or token dependent policy.

Each slot costs 3072 × 12288 × (1/2 + 1/16) = 21,233,664 bytes. Eight occupy 169,869,312 bytes. Assuming 8 of 29 visits and a 20% time saving on these parts of 19.2% of prefill gives 1 / (1 - .192 × 8/29 × .20) = 1.0107× prefill. With unchanged decode and counted memory 2.868 → 3.038 GB, expect a score ratio of 1.0107^0.25 × sqrt(2.868/3.038) = 0.974. This is an explicit test of the throughput tradeoff requested by the owner. To break even on score through prefill alone takes about +12.2%. Check the precise cost, throughput, all quality gates and the 4,096-token peak.

The two startup launches for weight and scale data are ordered by the pinned host. Use separate counters updated only by the opposite launch to keep each slot assignment uniform across all blocks. Match both pointers. Fall back to the column path for unrecognized matrices. Sources are the owner’s VRAM suggestion, 055 dory.cpp Weights::turned, kernels.cu turn(), and D005, D007, D010.
