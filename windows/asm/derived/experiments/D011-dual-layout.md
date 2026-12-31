# D011 · Keep a second row-major layout of eight NVFP4 down projections

## Prediction before coding

Parent 48356f2. The owner suggested using the spare VRAM for a second copy of the model. Most weights already remain on the device. The most direct opportunity is the column-turned NVFP4 down projection, with narrow scattered reads for prefill. Preserve a row-major copy at load time for the first eight eligible matrices in load order. Every prefill operation with matching weight and scale pointers can then use the wide row kernel. All other operations, including decode, keep the 055 layout. No prompt, score or token dependent policy.

Each slot costs 3072 × 12288 × (1/2 + 1/16) = 21,233,664 bytes. Eight occupy 169,869,312 bytes. Assuming 8 of 29 visits and a 20% time saving on these parts of 19.2% of prefill gives 1 / (1 - .192 × 8/29 × .20) = 1.0107× prefill. With unchanged decode and counted memory 2.868 → 3.038 GB, expect a score ratio of 1.0107^0.25 × sqrt(2.868/3.038) = 0.974. This is an explicit test of the throughput tradeoff requested by the owner. To break even on score through prefill alone takes about +12.2%. Check the precise cost, throughput, all quality gates and the 4,096-token peak.

The two startup launches for weight and scale data are ordered by the pinned host. Use separate counters updated only by the opposite launch to keep each slot assignment uniform across all blocks. Match both pointers. Fall back to the column path for unrecognized matrices. Sources are the owner’s VRAM suggestion, 055 dory.cpp Weights::turned, kernels.cu turn(), and D005, D007, D010.

## Result

**REJECT** at c50ea3d51, attempt 1. The paired score changed by -2.933% with 0/5 wins. The one-batch speed threshold was 1.000%. Decision basis was insufficient evidence. The weighted score was 6.630263.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 307.138 | 306.249 |
| Prefill tokens/s | 2250.255 | 2243.532 |
| Counted GB | 2.867900 | 3.039875 |

Paired ratios 0.966173, 0.967578, 0.970886, 0.970671, 0.972277. The change from the frozen D000 control score was 2.112%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 12 samples the process reached 3048284160 dedicated bytes and 81788928 shared bytes, with at least 7829 MiB free. See [the ledger](ledger.jsonl).

The assembled module reserves 169,869,448 global bytes. The full process peak grew from 2,876,313,600 to 3,048,284,160 dedicated bytes with unchanged shared use. A separate unjudged diagnostic inserted a print at ROW_FOUND on lane zero of block zero only. On the 256-token development input it recorded 10 uses over 29 NVFP4 down visits. In separate ordinary profiles the group took 47.19 M cycles before and 47.38 M after. Retaining a second layout was measurably active. Prefill and decode both moved down about 0.3%, a small difference relative to variation. No benefit demonstrated.

## Lesson

The second layout preserved exact outputs but added 172 MB and failed to improve throughput. The row kernel also has to traverse a wider input on these matrices. Keeping both layouts for more layers would multiply the memory cost without evidence of a saving. Keep the original column storage.
