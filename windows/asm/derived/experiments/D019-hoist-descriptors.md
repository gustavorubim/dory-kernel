# D019 · Read dense matrix pointers once per operation

## Prediction before coding

Parent f78da5c. The four-row SASS branches at c6c0, f0c0 and 12e30 jump to aac0, d780 and 10140. They reload the weight and input pointers, input stride and block-scale pointer when present for every piece. These fields belong to the immutable operation list uploaded before the pass. Move the PTX reads to the fall-through path after the empty-warp test and before the loop header. Keep all per-piece reads unchanged.

Estimate roughly 180 matrix calls, ten pieces per warp and 110 exposed cycles of dependent reads eliminated for nine iterations. 180 × 9 × 110 / 24,670,000 = 0.72% of a pass. Expect +0.73% decode and score, unchanged prefill and memory. Longer live ranges can change spills, especially on eight rows. Sources include the local D018 disassembly and the 055 operation recording code.

## Result

**REJECT** at 323873b71, attempt 1. The paired score changed by -2.181% with 0/5 wins. The one-batch speed threshold was 1.000%. Decision basis was insufficient evidence. The weighted score was 6.799567.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 310.852 | 304.606 |
| Prefill tokens/s | 2255.022 | 2260.178 |
| Counted GB | 2.865857 | 2.870043 |

Paired ratios 0.978190, 0.976286, 0.980981, 0.982257, 0.976743. The change from the frozen D000 control score was 4.720%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 12 samples the process reached 2878410752 dedicated bytes and 81788928 shared bytes, with at least 8006 MiB free. See [the ledger](ledger.jsonl).

The three four-row loop targets now begin with IABS. Counts of ordinary LDG reads within each backward branch fell from 11, 10, 11 to 7 each. The eight-row stack grew from 256 to 312 bytes. Profiling the 256-token development input gave 24.30 → 25.17 M cycles for a four-token pass. Large NVFP4 up projections went from 137,151 to 146,417 cycles and MXFP8 up projections from 234,811 to 238,247. The effect was not limited to the wide stack.

## Lesson

Keeping every matrix pointer live made decode slower in all five pairs. The backend could overlap repeated descriptor reads with integer division in the incumbent. The larger register lifetime and different schedule cost more than those reads. Skip narrower variations until the instruction schedule changes substantially.
