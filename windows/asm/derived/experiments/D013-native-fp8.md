# D013 · Convert dense MXFP8 weights in pairs with the native FP8 instruction

## Prediction before coding

Parent f15280d. In dense decode replace the signed shift and mask sequence with cvt.rn.f16x2.e4m3x2 followed by two exact conversions to float. The original shift puts sign in bit 31 and seven magnitude bits in 26 through 20. This is the E4M3 number times 2^-120, including subnormals. Replace the common input factor 2^100 with 2^-20 once, leaving the final 2^20, the per-weight products, all sums and the rounding of each FMA intact. FP16 represents every finite E4M3 value exactly.

Scanning the local model gave 752,746,496 F8_E4M3 layer weights, no reserved ±NaN codes, scale bytes 97 to 119, no zero scales. Exhaustively check every finite value and scale in that interval including signed zero and inactive lanes. Both forms have normal power-of-two scale factors. This targets the supported model, with no prompt-specific decisions.

There are 11 shift and mask instructions per four dense MXFP8 weights. Two native pair conversions, four half-to-float conversions and one split should save about four of these. At 20% of decode time and a conservative 5% local improvement, expect 1 / (1 - .20 × .05) = 1.0101× decode and score. Expect unchanged prefill and memory. Risk is contention on the conversion pipeline. Sources include Windows 019, D010 and the local MXFP8 byte layout.

## Result

**MERGE** at 6006b6d9e, attempt 1. The paired score changed by 0.401% with 5/5 wins. The one-batch speed threshold was 1.000%. Decision basis was confirmed speed. The weighted score was 6.877868.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 306.482 | 308.296 |
| Prefill tokens/s | 2247.552 | 2248.198 |
| Counted GB | 2.867937 | 2.865807 |

Paired ratios 1.003853, 1.004010, 1.003562, 1.007103, 1.025706. The change from the frozen D000 control score was 5.926%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 12 samples the process reached 2874216448 dedicated bytes and 81788928 shared bytes, with at least 8002 MiB free. See [the ledger](ledger.jsonl).

Reversed starting order also tested. Trial/parent ratios 1.003372, 1.003815, 1.002219, 1.003998, 1.003325. Median 0.337%, 5/5 wins.

All 11,684 products agreed bit for bit including negative zero, 254 finite encodings, 23 exponents and active and suppressed lanes. The four-row image gained 16 F2FP instructions and lost 32 instruction slots, 35 shifts and 32 LOP3 operations. The eight-row stack fell from 264 to 256 bytes while four rows grew from 8 to 16. The second batch had a 307.95 decode median and a +0.337% score effect, corroborating the first result.

## Lesson

The paired E4M3 decoder gave a small repeatable gain with 10 wins out of 10 and 183 fewer lines. This fell below the 1.01× forecast. The large projections still stream the same bytes. Next check the same conversion in the sparse MXFP8 path and look for a similarly exact way to process NVFP4 pairs.
