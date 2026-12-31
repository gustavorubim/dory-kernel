# D014 · Expand prefill MXFP8 pairs natively with exact exponent restoration

## Prediction before coding

Parent 0b76192. D013 made dense decode faster by converting FP8 pairs natively. The prefill tensor kernels already use half pairs. Convert the original two bytes directly for a row, or permute the two contributing bytes together in a turned matrix. Then multiply by a packed half constant 2^-8 with round-to-nearest and subnormals preserved. This gives exactly the prior bit arrangement for every finite E4M3 code, down to 2^-17. Keep the scale computation intact. Subtracting eight from the scale exponent instead would be unsafe on wide block-scale ranges.

At 16 pairs per group the two row instructions could replace five per pair, saving 48 instructions. Converting this to a 10% saving on 23% of prefill time predicts 1 / (1 - .23 × .10) = 1.0235× prefill, +0.58% score, flat memory and decode. F2FP and packed multiplies may compete with other pipes. Sources are D010, D013, 055 Mxfp8Tile and the model scan in D013. Check raw half bits for each finite pair and both turned selectors.

## Result

**MERGE** at 7cd1644b6, attempt 1. The paired score changed by 0.172% with 4/5 wins. The one-batch speed threshold was 1.000%. Decision basis was simplification. The weighted score was 6.875691.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 307.956 | 308.218 |
| Prefill tokens/s | 2243.207 | 2247.666 |
| Counted GB | 2.865918 | 2.865844 |

Paired ratios 1.001783, 1.003260, 0.999468, 1.001554, 1.001716. The change from the frozen D000 control score was 5.892%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 12 samples the process reached 2874216448 dedicated bytes and 81788928 shared bytes, with at least 8003 MiB free. See [the ledger](ledger.jsonl).

All finite FP8 encodings retained the original half bits, including subnormals. All 129,032 selections across the two turned positions matched. The native prompt image shed 80 slots, with 32 additional F2FP instructions and unchanged counts of tensor operations and local loads and stores. Source shrank by 75 lines.

## Lesson

The shorter implementation passed the tie rule. Its paired gain was below measured noise and prefill barely changed. Do not count it as a speedup. Replacing bit manipulation with a conversion and packed multiply merely changes which instructions the tensor tiles wait for.
