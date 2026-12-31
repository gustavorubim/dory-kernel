# D021 · Restore the FP8 exponent once per reused prefill scale

## Prediction before coding

Parent 4c0673e. D014 multiplies each converted weight pair by 2^-8, an exactly representable operation. Each of four scale pairs is used four times. Move that adjustment to the scale, reducing 16 packed multiplies to four. The old scale ranges from 2^-14 through 2^4 for exponent spreads 0 through 18. The adjusted scales down to 2^-22 are exact subnormal powers of two. Keep round-to-nearest and never flush subnormals. Check old and new final half bits for all finite byte codes and every spread.

Eliminating 12 instructions over about 300 per group could save 4% on roughly 23% of prefill time. If half becomes actual time, expect +0.46% prefill, +0.12% score, flat decode and memory. Sources are D014 and the repeated tile scale operands in D018.

## Result

**MERGE** at 248e87a11, attempt 1. The paired score changed by 0.078% with 5/5 wins. The one-batch speed threshold was 1.000%. Decision basis was simplification. The weighted score was 6.940838.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 310.423 | 310.831 |
| Prefill tokens/s | 2251.494 | 2256.524 |
| Counted GB | 2.865885 | 2.865799 |

Paired ratios 1.000443, 1.000781, 1.000098, 1.002055, 1.003900. The change from the frozen D000 control score was 6.896%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 12 samples the process reached 2874216448 dedicated bytes and 81788928 shared bytes, with at least 7999 MiB free. See [the ledger](ledger.jsonl).

The 4,826 scale and weight combinations matched in half bits. HMUL2 fell from 112 to 88, matching the 24 operations expected across two functions. F2FP, tensor instructions and local traffic stayed unchanged.

## Lesson

All pairs were marginally positive, but the median lay below noise. Reuse the exponent adjustment as a simplification. This reduces repeated operations while retaining the same scale range.
