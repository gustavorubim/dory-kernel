# D023 · Retune prefill warp synchronization after widening and unpacking

## Prediction before coding

Parent cec49b2. Within a prompt tensor loop the warps compute distinct output rows and read the same 32 tokens. The barriers inside the tile loop protect cache locality by keeping the warps together, without sharing arithmetic results. The current 128-tile spacing was chosen before D005 widened input reads and D010 shortened unpacking. Try 256 tiles. For 3,072 columns this leaves one barrier per 192 tiles instead of two. For 12,288 columns it leaves three per 768 instead of six. This keeps the initial barrier, tail participation, all operation boundaries and every output order.

If fewer stalls save 2% over 70% of prefill, expect +1.42% prefill and +0.35% score. Decode and memory should be flat. Warp drift could easily reverse the effect. Sources include 005-in-step, 011-cheap-half, D005 and D010.

## Attempt 1 and prediction for attempt 2

**Reject** at bcc4f58be. Paired score 0.050%, 3/5 wins. Decode 310.853, prefill 2266.917, 2.865869 GB. Score 6.949243. KL 8.2470e-8, top-1 1, gap 0. Matched 240+128 tokens. Dedicated 2874216448, shared 81788928 bytes, 7999 MiB free. All pairs remain in [the ledger](ledger.jsonl).

At 256 tiles the development profile fell from 254.59 to 252.52 M cycles. The NVFP4 down and MXFP8 up groups each fell about 1.2%, while the NVFP4 up group stayed flat. Remove just the optional locality barriers from the tensor loops. The lanes share no intermediate state here, the input is read-only and each warp owns disjoint rows. Keep all unrelated waits. Predict another 0.8% prefill from avoiding the startup and recurring barriers, about +1.15% total prefill and +0.29% score. Earlier Windows 005 suggests long matrices might regress if warps drift.

## Attempt 2 and prediction for attempt 3

**Reject** at 09668a218. Paired score -3.591%, 0/5 wins. Decode 310.855, prefill 1945.950, 2.865799 GB. Score 6.689116. KL 8.2470e-8, top-1 1, gap 0. Matched 240+128 tokens. Dedicated 2874216448, shared 81788928 bytes, 7999 MiB free. All pairs remain in [the ledger](ledger.jsonl).

The unpaced version lost all pairs. In the development profile a large NVFP4 up projection cost 2.19 M cycles instead of 1.38 M. The corresponding down projection rose much less, from 1.63 M to 1.67 M. Restore 256-tile pacing on turned down matrices. In ordinary row matrices the widest operation is 3,072 columns or 192 tiles. Version one therefore waited exactly once at b=0 for each strip. Move that barrier to the strip entrance, where the participants are the same, removing all tests in the inner row loop. Two fewer instructions out of about 300 on 50% of prefill could add 0.33% to the 0.34% previously measured. Predict +0.67% prefill, +0.17% score, flat decode and memory.

## Result

**MERGE** at 81e2503f3, attempt 3. The paired score changed by 0.115% with 5/5 wins. The one-batch speed threshold was 1.000%. Decision basis was simplification. The weighted score was 6.953037.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 310.883 | 310.782 |
| Prefill tokens/s | 2256.245 | 2273.866 |
| Counted GB | 2.865848 | 2.865799 |

Paired ratios 1.000007, 1.001150, 1.002657, 1.002641, 1.001115. The change from the frozen D000 control score was 7.083%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 12 samples the process reached 2874216448 dedicated bytes and 81788928 shared bytes, with at least 8000 MiB free. See [the ledger](ledger.jsonl).

Four static barriers remain, with the two row checks moved out of the inner loop. The prompt kernel lost eight native instruction slots with unchanged local loads and stores. On the longest 768-tile turned projections there are still three waits per strip.

## Lesson

Aligning the warps at row strip entry restored the prefill performance lost by deleting all waits. The simpler version won five pairs but did not clear the speed noise threshold. It demonstrates that the first wait matters much more than checking frequently inside the strip.
