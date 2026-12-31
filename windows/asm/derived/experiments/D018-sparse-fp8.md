# D018 · Pair MXFP8 sparse products with packed power-of-two scales

## Prediction before coding

Parent 7a30ec8. The same native product trick as D017 applies to MXFP8 if the intermediate subnormals stay exact. The two MXFP8 down matrices span 75,497,472 weights, no reserved bytes and scale exponents 113 to 118. Each scale byte therefore exceeds 112. Subtract 0x70707070 from each packed word without cross-byte borrow, left shift two, then permute the bytes into the two half exponents. This represents 2^(s-127) exactly. Convert each pair to FP16, multiply by its own scale, widen, then apply 2^-20 before the original sequence of FP32 accumulations.

The smallest nonzero value before 2^-20 is 2^-23. E4M3 has at most four significant bits. Its smallest step is 2^-9, so all values times these powers are exactly representable. The original first product at an additional factor 2^-120 is an integer multiple of 2^-143. Verify the original operation sequence bit for bit on all 254 × 6 combinations including signed zero and every packed exponent permutation. Limit this to the model's MXFP8 down path.

At 1.5% of four-token time, assume a 10% gain locally for +0.15% decode and score. Expect unchanged prefill and memory. This may only qualify as a simplification. Sources include 055 skip_zeros, D013 and D017.

## Result

**MERGE** at 31403c92f, attempt 1. The paired score changed by -0.006% with 2/5 wins. The one-batch speed threshold was 1.000%. Decision basis was simplification. The weighted score was 6.941255.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 311.058 | 311.038 |
| Prefill tokens/s | 2252.750 | 2251.096 |
| Counted GB | 2.865840 | 2.865828 |

Paired ratios 1.001344, 0.999936, 1.001845, 0.998524, 0.995610. The change from the frozen D000 control score was 6.902%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 12 samples the process reached 2874216448 dedicated bytes and 81788928 shared bytes, with at least 8010 MiB free. See [the ledger](ledger.jsonl).

The model has two MXFP8 down matrices and 75,497,472 finite codes. All 1,524 products and 1,296 packs of four observed exponents were bit-exact. The one-, four- and eight-row native images shrank by 48, 128 and 88 slots. Stack sizes were unchanged.

## Lesson

The new sparse FP8 path is 378 lines shorter. This small fraction of decode provided no measurable speed improvement. Retain the simplification for the pinned model only. Other weights require repeating the scale checks before use.
