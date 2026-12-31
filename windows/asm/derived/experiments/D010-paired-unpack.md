# D010 · Expand two packed weights in parallel during prefill

## Prediction before coding

Parent e460180. The tensor helpers expand sign and magnitude bits into the two halves of a 32-bit word. Today they mostly build the two halves independently. For MXFP8, permute the two bytes into slots zero and two. For NVFP4 in row order, copy one byte at a distance of 12 bits so the two nibbles begin 16 bits apart. In the turned layout permute two input bytes and select their low or high nibbles together. Align both magnitudes and both signs with two shifts and combine using masks. Preserve all floating operations, lane ownership, scale calculations and accumulation order.

A four-tile group expands 16 pairs. If each expansion saves three native instructions over roughly 400 issued instructions per group and only half this translates to time with 70% of prompt time in these helpers, expect prefill +4.4% and score +1.1%. Decode and memory should be flat. Check each packed input combination and inspect the assembled code for scheduling and spills. Local sources are 055 kernels.cu, Nvfp4Tile, Mxfp8Tile, the two turned formats, D005 and D009.

## Result

**MERGE** at aefae2555, attempt 1. The paired score changed by 0.356% with 5/5 wins. The one-batch speed threshold was 1.000%. Decision basis was confirmed speed. The weighted score was 6.500332.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 294.807 | 293.980 |
| Prefill tokens/s | 2122.243 | 2172.738 |
| Counted GB | 2.867900 | 2.867950 |

Paired ratios 1.023672, 1.001253, 1.010526, 1.002729, 1.003557. The change from the frozen D000 control score was 0.111%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 13 samples the process reached 2876313600 dedicated bytes and 81788928 shared bytes, with at least 7999 MiB free. See [the ledger](ledger.jsonl).

Reversed starting order also tested. Trial/parent ratios 1.005885, 1.023412, 1.016172, 1.015121, 1.005574. Median 1.512%, 5/5 wins.

All 393,216 checks agreed with the reference expression across the six field selections. The prompt image shed 176 instruction slots and one local read and write while preserving 64 HMMA.F32 and 64 HMMA.F16 instructions. Source shrank by 360 lines. Reversal gave 2,167.82 versus 2,119.09 prefill tokens/s. Earlier absolute decode rates were higher for both opponents.

## Lesson

The compact unpacking gives a repeatable prefill gain of 2.38% and 2.30% across the two orders. Its decode kernel was unchanged. The two score gains differ because decode moved with session conditions. Both batches won five of five. Use a same-session comparison against 055 for the cumulative result.
