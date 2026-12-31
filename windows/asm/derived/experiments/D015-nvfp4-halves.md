# D015 · Arrange eight dense NVFP4 nibbles as half pairs before converting

## Prediction before coding

Parent 40b5113. For one- and four-row decode, operate on four bytes at a time. Collect the four low nibbles and four high nibbles into separate words, aligning each sign and magnitude to the upper byte of its FP16 representation. Permute these bytes into four half pairs. Widen each half to FP32 in the original accumulation order. A half now represents the signed E2M1 value times 2^-14, in place of the direct FP32 value times 2^-126. Replace the multiplication factor 2^100 with 2^-12, making every contribution identical. No rounding of activations or sums is permitted. Leave the interleaved eight-row loop unchanged for now.

This takes seven shifts and masks, four permutations and eight conversions per eight weights, versus 22 integer operations. Across a group of 64 weights it could remove 24 of about 650 instructions. If a third translates to time and 30% of decode is affected, predict +0.37% decode and score, flat prefill and memory. Verify all signed E2M1 values, all scale bytes and inactive lanes. Sources include 019, D010 and D013.

## Result

**MERGE** at 3c828391e, attempt 1. The paired score changed by 0.379% with 5/5 wins. The one-batch speed threshold was 1.000%. Decision basis was simplification. The weighted score was 6.889282.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 307.417 | 308.583 |
| Prefill tokens/s | 2252.932 | 2254.901 |
| Counted GB | 2.865783 | 2.865902 |

Paired ratios 1.003786, 1.004395, 1.003022, 1.001415, 1.004796. The change from the frozen D000 control score was 6.102%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 12 samples the process reached 2874216448 dedicated bytes and 81788928 shared bytes, with at least 8009 MiB free. See [the ledger](ledger.jsonl).

Reversed starting order also tested. Trial/parent ratios 1.002087, 1.001843, 1.002126, 1.002685, 1.003521. Median 0.213%, 5/5 wins.

The CPU checks covered 8,192 signed scale products and 524,288 nibble placements. Four rows shed 32 instructions and one row shed 40. No stack or local load counts increased. This removed 122 lines. The second batch gave 309.08 decode tokens/s.

## Lesson

This shorter unpacker won all ten pairs. The reversed median was only +0.213%, below the 0.275% noise estimate. Keep it as a simplification. It is a good way to arrange the bits without changing a product. Check the eight-token case separately because registers live across four-input chunks there.
