# D017 · Multiply sparse NVFP4 weights and scales in exact half pairs

## Prediction before coding

Parent b675c9b. Combine D015's paired nibble expansion with D013's native E4M3 expansion in the sparse down projection. Each lane holds eight weights and eight scale bytes. Permute scale bytes 0 and 2 together, then 1 and 3. One half-pair multiply can do both products before widening. The remaining factor 2^-12 stays before the FP32 FMAs. No sum or source activation changes precision.

The original sparse order multiplies the unscaled weight at 2^-126 by the block scale, then applies 2^100. The proposed order uses 2^-14, then 2^-12. Even the smallest nonzero product 0.5 × 2^-9 × 2^-14 is one FP16 subnormal unit. Significands fit exactly. The local NVFP4 down projection scale bytes span 62 to 126 with no reserved codes. Verify all 16 nibbles against all 127 finite nonnegative scale encodings and signed zero.

Approximate the original per-eight cost as 22 unpack, 16 scale placement and 24 multiply operations. Replacing it with about 41 instructions could save one third of that part, or 10% of the 6.4% sparse group. Expect 1 / (1 - .064 × .10) = 1.0064× decode and score with unchanged prefill and memory. Sources include skip_zeros, D013, D015 and the D010 profile.

## Result

**MERGE** at 20d15b801, attempt 1. The paired score changed by 0.589% with 5/5 wins. The one-batch speed threshold was 1.000%. Decision basis was confirmed speed. The weighted score was 6.943297.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 309.472 | 310.890 |
| Prefill tokens/s | 2258.077 | 2258.153 |
| Counted GB | 2.865844 | 2.865889 |

Paired ratios 1.000662, 1.009293, 1.005892, 1.003578, 1.008212. The change from the frozen D000 control score was 6.933%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 12 samples the process reached 2874216448 dedicated bytes and 81788928 shared bytes, with at least 8010 MiB free. See [the ledger](ledger.jsonl).

Reversed starting order also tested. Trial/parent ratios 1.003371, 1.005237, 1.001427, 1.004254, 1.008739. Median 0.425%, 5/5 wins.

Checked 2,032 finite weight and nonnegative scale combinations including signed zero. Source shrank by 423 lines. The four-row body lost 160 instruction slots and 96 FMUL instructions. All three bodies kept the same stack and local memory instruction counts. Reverse median decode was 311.17 tokens/s.

## Lesson

The exact paired products broke 310 decode tokens/s in all ten trial processes. This was a genuine gain, +0.589% in the first order and +0.425% reversed. The 0.64% prediction was close. Use the same preservation of exact products to screen other arithmetic changes.
