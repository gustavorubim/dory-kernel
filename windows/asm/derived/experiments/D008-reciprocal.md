# D008 · Divide dense job indices with one bounded integer reciprocal

## Prediction before coding

Parent d267186. Windows 046 saved 0.57% on an earlier engine. Here each decode matrix computes floor((2^32 - 1) / d) once, then replaces both the loop and the boundary quotient with the high word of (n + 1) times that reciprocal. For positive d and (n + 1) d < 2^32 the result is at least n / d and strictly less than (n + 1) / d before flooring. The largest dense dimension is bounded by the vocabulary, the most columns by FFN, d <= 48 and n <= 32768 d including the last boundary. Check this entire domain. Leave prompt arithmetic and all accumulations alone.

With roughly 180 matrices, 10 pieces and 65 saved cycles per piece the estimate is 117,000 / 25,800,000 or +0.45% decode and score. Prefill and memory should stay level. Extra live registers could eat this gain. Sources are the local Windows 046 note, kernels.cu matrix() and the recovered decode loops.

## Attempt 1 and prediction for attempt 2

**Reject** at a041b2c3e. Paired score -0.189%, 2/5 wins. Decode 306.692, prefill 2180.508, 2.870014 GB. Score 6.785012. KL 8.2470e-8, top-1 1, gap 0. Matched 240+128 tokens. Dedicated 2878410752, shared 81788928 bytes, 7976 MiB free. All pairs remain in [the ledger](ledger.jsonl).

The 38,535,216 quotient cases all matched. Compared with D007, kernel slots fell by 88, 80 and 40 for one, four and eight rows. Eight-row local reads rose from 103 to 118 and writes from 72 to 78. Its stack grew from 264 to 296 bytes, costing an extra 2 MiB in the process.

Store the same 48 exact reciprocal multipliers in a 196-byte device constant table including zero padding. Each warp uses a uniform d, so this removes the remaining general division at the price of a cached constant lookup. With 180 projections, 16 warps and 40 saved issue cycles per warp over 24.75M cycles, estimate +0.47% decode. Expect unchanged prefill, memory within 2 MiB and score +0.4%. Check the table for every d and assembled stack usage.

## Result

**REJECT** at ef3057962, attempt 2. The paired score changed by -0.338% with 2/5 wins. The one-batch speed threshold was 1.000%. Decision basis was insufficient evidence. The weighted score was 6.774552.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 306.986 | 306.116 |
| Prefill tokens/s | 2181.009 | 2186.691 |
| Counted GB | 2.867876 | 2.872148 |

Paired ratios 0.996508, 1.004859, 0.989777, 0.996622, 1.000775. The change from the frozen D000 control score was 4.335%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 12 samples the process reached 2880507904 dedicated bytes and 81788928 shared bytes, with at least 7974 MiB free. See [the ledger](ledger.jsonl).

All 48 table entries passed the integer floor check. Each decode kernel shed another 48 instruction slots compared with the first attempt. The eight-row stack remained at 296 bytes and total counted memory grew by about 4 MB over the incumbent. The code preserves the exact integer result across the full range tested above.

## Lesson

Both ways to share the quotient reduced instructions but won only two pairs apiece. General division has low leverage here. Keeping a multiplier live also increased local memory traffic on the wide path. Retain the original division.
