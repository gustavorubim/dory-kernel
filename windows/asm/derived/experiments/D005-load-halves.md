# D005 · Read each split tensor input with one 128-bit load

## Prediction before coding

Parent 8e06f81. All four tile helpers read a Halves record using two adjacent 64-bit loads. It is exactly 16 bytes, starts in the 256-byte aligned arena, and every address is the base plus 16 times an integer. Replace just these paired operations with one aligned vector load. Leave the stored high/residual representation and the accumulation order unchanged. Confirm the generated kernel still fits its register budget.

The 055 profile attributes around 70% of prefill cycles to matrix groups. If each of the 16 paired loads per helper becomes a single load, saving 16 of roughly 370 instructions in a typical inner loop, predict 1 / (1 − .70 × 16 / 370) = 1.031× prefill and 1.0077× weighted score. Decode and memory unchanged. A wider vector may tie up registers longer. The same addresses and fewer instructions could simplify the source even at equal speed.

Sources are Windows 003, 029, the Halves type and indexing in kernels.cu, the Arena in dory.cpp and the four extracted PTX tile functions.

## Result

**MERGE** at 444c47ee0, attempt 1. The paired score changed by 1.996% with 5/5 wins. The one-batch speed threshold was 1.000%. Decision basis was speed. The weighted score was 6.801986.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 307.132 | 307.257 |
| Prefill tokens/s | 2018.214 | 2183.257 |
| Counted GB | 2.868019 | 2.868056 |

Paired ratios 1.017376, 1.019958, 1.023631, 1.021967, 1.014618. The absolute score is 4.757% relative to the frozen D000 control. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 13 samples the process reached 2876313600 dedicated bytes and 81788928 shared bytes, with at least 7976 MiB free. See [the ledger](ledger.jsonl).

The four helpers contain exactly 64 pairs. Native 64-bit loads in the linked prompt body fell from 185 to 57 and 128-bit loads rose from 107 to 171. It still contains 64 high and 64 residual HMMA instructions. The kernel shrank from 17,728 to 17,640 slots. The counts of local loads and stores rose by two each. Exact greedy and the unchanged quality results are recorded above.

## Lesson

The tensor helpers now issue half as many input loads. This improved prefill by 8.18% and paired score by 2.00% with five wins. Prefill improved more than the predicted 3.1%, even though the same bytes crossed the memory interface. The instruction count alone understates the effect of the load issue rate and register scheduling.
