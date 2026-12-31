# D030 · Copy the retained convolution inputs four words at a time

## Prediction before coding

Parent 06567fd. A four-input pass spends 346k cycles on 34 keep + gate groups out of 24,440k. In KEEP the 11,264 convolution floats per input are already contiguous and start in 256-byte aligned scratch and retention buffers. Retain all values for the same accepted-prefix replay with 16-byte aligned word loads and stores. A warp copies 128 floats, so each input needs 88 warp jobs. Four inputs then need 352 jobs rather than 1,408 on a grid of 46 × 16 = 736 warps. Eight inputs need 704 jobs rather than 2,816 on 552 warps. Do not touch the two small scalars-per-head arrays or their offsets, or change replay.

If eliminating copy iterations saves 25% of this group, expect 1 / (1 - 0.25 × 346 / 24440) = 1.00355× decode. The bytes transferred do not change. Fewer active warps may offset the gain. Local sources are 055 keep, Engine::layer and the D028 length-256 profile.

## Result

**REJECT** at 0ccc13e13, attempt 1. The paired score changed by -0.096% with 2/5 wins. The one-batch speed threshold was 1.000%. Decision basis was insufficient evidence. The weighted score was 6.993975.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 311.949 | 312.283 |
| Prefill tokens/s | 2285.779 | 2286.771 |
| Counted GB | 2.867892 | 2.867892 |

Paired ratios 0.998154, 1.003600, 0.999042, 0.998540, 1.001880. The change from the frozen D000 control score was 7.714%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 11 samples the process reached 2876313600 dedicated bytes and 81788928 shared bytes, with at least 8000 MiB free. See [the ledger](ledger.jsonl).

The four- and eight-row kernels used a single 128-bit load and store per copy job. Neither the local instruction counts nor the allocation improved.

## Lesson

Reducing the number of copy jobs did not save measurable time across the whole pass. The 34 retention operations share their intervals with gating, and both versions move the same bytes. Keep the simpler original scalar copies.
