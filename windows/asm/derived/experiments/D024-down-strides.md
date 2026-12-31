# D024 · Use the fixed width and stride of turned down projections

## Prediction before coding

Parent 46eafba. All 21 NVFP4 and two MXFP8 mixer down matrices on the pinned model have shape 3,072 × 12,288. These are the only matrices sent through Weights::turned. In both dedicated prompt helpers, use the resulting constants for the 192 output strips, 1,536 row pairs and 768 column tiles. This drops signed correction sequences and repeated descriptor reads while leaving the live projection stride, output addressing, scales and input layout intact. All dense row projections and all decode work are unaffected.

The development profile puts the two groups at about 21% of prefill. If 14 instructions per 300-instruction group and constant strides save 5% locally, predict 1 / (1 - .21 × .05) = 1.0106× prefill, +0.26% score. Memory and decode flat. Sources are the pinned model shape scan, D019, D023 and 055 Weights::turned.

## Result

**MERGE** at 37d8d44cf, attempt 1. The paired score changed by 0.146% with 4/5 wins. The one-batch speed threshold was 1.000%. Decision basis was simplification. The weighted score was 6.962726.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 310.603 | 310.645 |
| Prefill tokens/s | 2270.007 | 2290.605 |
| Counted GB | 2.865857 | 2.865816 |

Paired ratios 1.003135, 1.001456, 1.000528, 1.003029, 0.997221. The change from the frozen D000 control score was 7.233%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 12 samples the process reached 2874216448 dedicated bytes and 81788928 shared bytes, with at least 8000 MiB free. See [the ledger](ledger.jsonl).

Checked all 21 NVFP4 and two MXFP8 mixer down shapes against the pinned model. Native prompt code shed 136 slots, 12 descriptor loads, one local read and one local store. The 64 high and 64 residual HMMA operations are unchanged.

## Lesson

The more direct addressing recovered some prefill throughput, but the score change was below the speed threshold. Keep the shorter shape-specific implementation. Other shapes require the original path.
