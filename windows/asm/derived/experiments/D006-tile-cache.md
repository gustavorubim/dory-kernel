# D006 · Apply weight streaming to the prefill tiles

## Prediction before coding

Parent 0a98bb3. Only the decode matrices use the accepted no-allocation policy. Test it in the four tensor helpers. Apply it to packed weights, keeping scales and D005's 16-byte activation reads cacheable. The column-interleaved layout makes some reads spatially adjacent across warps, so bypassing L1 could lose reuse.

The D005 profile spends 19.2% in NVFP4 down projection and at least another 26.3% across the three largest other matrix groups. If the policy saves 4% on 65% of prompt time, prefill should rise 1 / (1 − .65 × .04) = 1.027× and score 1.0066×. Expect flat decode and memory. Inspect the native cache hints and numerical equivalence.

Sources include D003 and D005, and the four NVFP4 and MXFP8 tile implementations and turned_load in Windows 055.

## Result

**REJECT** at 5f087c9ba, attempt 1. The paired score changed by -5.357% with 0/5 wins. The one-batch speed threshold was 1.000%. Decision basis was component regression. The weighted score was 6.414991.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 306.643 | 306.928 |
| Prefill tokens/s | 2176.399 | 1734.376 |
| Counted GB | 2.867970 | 2.867835 |

Paired ratios 0.946435, 0.952890, 0.945872, 0.944296, 0.947372. The absolute score is -1.203% relative to the frozen D000 control. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 15 samples the process reached 2876313600 dedicated bytes and 81788928 shared bytes, with at least 7976 MiB free. See [the ledger](ledger.jsonl).

The 56 new LDG.E.NA sites left static instruction and spill counts unchanged. The post-test 256-token profile went from 263.204 to 337.621 million cycles. MXFP8 12288×3072 rose from 20.172 to 35.913 million cycles, while 3072×3072 rose from 17.403 to 30.513 million. These samples explain the direction of the regression, without establishing a hardware miss rate.

## Lesson

The cache hint that helps decode is harmful during prefill. The tile helpers issue narrow reads that share cache sectors across lanes and nearby work. The observed regression argues for keeping these lines cacheable. No cache-hit counter was measured.
