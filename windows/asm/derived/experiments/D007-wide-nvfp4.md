# D007 · Pair adjacent row-major NVFP4 tile reads

## Prediction before coding

Parent b4e33cb. In the NVFP4 tensor helper each row visits four 16-element tiles, eight packed bytes apiece. The row stride is columns / 2, always a multiple of 16 in these projections. The first tile index is a multiple of four. Thus both offsets 0 and 16 are 16-byte aligned within each 32-byte group. Read two tiles together without changing any shifts, scale accesses or matrix arithmetic. The turned down projection has a different layout and stays unchanged.

Saving four loads out of roughly 350 instructions over 30% of prefill predicts 1 / (1 − .30 × 4 / 350) = 1.0034× prefill, 1.0009× score and flat decode/memory. D005 showed that reducing memory instructions may help more than this estimate. The larger live set may also increase spills. Check the disassembly and apply the simplification rule only if the source truly shrinks and the measured ratio allows it.

Sources are the D005 and D006 results, the NVFP4 helper, and the original tensor tile indexing in kernels.cu.

## Result

**MERGE** at 1eef15860, attempt 1. The paired score changed by -0.339% with 1/5 wins. The one-batch speed threshold was 1.000%. Decision basis was simplification. The weighted score was 6.782266.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 307.286 | 306.348 |
| Prefill tokens/s | 2185.756 | 2183.591 |
| Counted GB | 2.867986 | 2.867929 |

Paired ratios 0.999658, 0.996610, 0.996550, 0.996263, 1.001803. The change from the frozen D000 control score was 4.453%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 13 samples the process reached 2876313600 dedicated bytes and 81788928 shared bytes, with at least 7976 MiB free. See [the ledger](ledger.jsonl).

The prompt image went from 17,640 to 17,632 instruction slots. LD.E.64 fell from 57 to 49 and LD.E.128 rose from 171 to 175. Counts of tensor-core operations and local reads and writes stayed unchanged.

## Lesson

Two adjacent NVFP4 weights fit in a single aligned read. The shorter source meets the tie rule. Prefill was effectively flat and the score moved down 0.34%, so this is a simplification only. Input loads were a better target in D005.
