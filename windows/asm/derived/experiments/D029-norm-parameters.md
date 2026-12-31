# D029 · Use predicated loads for the optional norm parameters

## Prediction before coding

Parent 89d7e78. The D028 profile now measures 427k cycles for 80 normalizations at width four, down from 531k before. In body_4 each of six fragments has the same optional shift and mixing vectors. The PTX has different branch paths for each combination, including repeated jumps around individual loads. Fetch each mandatory parameter once and predicate the optional loads on their pointers. Preserve exact positive zeros, the active block check, token loop and all arithmetic. The old paths have identical load addresses on active blocks. Saving another 10% of the 427k cycles out of 24,440k would improve decode by 0.175%. The main opportunity is reducing duplicated code. Sources are D028, the four-token development profile and 055 norm.

## Result

**MERGE** at 8d0bd6794, attempt 1. The paired score changed by -0.060% with 2/5 wins. The one-batch speed threshold was 1.000%. Decision basis was simplification. The weighted score was 6.987494.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 311.900 | 311.905 |
| Prefill tokens/s | 2290.269 | 2289.459 |
| Counted GB | 2.867950 | 2.867945 |

Paired ratios 0.998966, 0.999396, 1.002535, 1.002324, 0.999202. The change from the frozen D000 control score was 7.614%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 12 samples the process reached 2876313600 dedicated bytes and 81788928 shared bytes, with at least 8000 MiB free. See [the ledger](ledger.jsonl).

The three bodies removed a total of 148 PTX lines. The native instruction footprint fell by 8, 24 and 24 slots respectively. No change to arithmetic instruction counts or local spill counts.

## Lesson

The shorter parameter-selection code won two pairs and lost three at effectively equal speed. Keep it only as a simplification. Loading the same parameters through fewer branch paths did not repeat D028's benefit from eliminating unused traffic.
