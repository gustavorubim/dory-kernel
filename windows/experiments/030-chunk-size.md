# 030. Find the useful prompt chunk size

**Branch** `win/030-chunk-size`

## Before coding

**Idea C9.** Compare 128 through 512 prompt tokens per pass. Keep the 256-token KV pages and the same verifier. The drafter projects six tokens on each of 46 blocks today, so longer passes need a second round of projections. Cover whole chunks, partial chunks and note wrap. No new approximations.

**Prediction.** Doubling the chunk saves one prompt weight traversal per 512 tokens. At 3.69 GB / 446 GB/s that saves about 8.3 ms in 240 ms if all else is equal. Better use of the last wave of warps might take that to +6% prefill. About 196 KB of scratch per extra token adds 50 MB for 512. Decode ×1.000, prefill ×1.060, memory ×1.017, **score +0.6%**. 128 would save 25 MB but paying for two weight reads per 256 could lose 6% prefill or about 1.1% score overall. Measure both directions.

**Sources.** Windows IDEAS C9, [024](024-share-scratch.md), show(), kv_store() and read_prompt() in the Windows engine.

## Result

**REJECT** on 5126065, attempt 1. Median paired score change +0.62%, 3 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.095. KL 8.033e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 274.20 | 282.26 |
| Prefill tok/s | 1935.07 | 2006.09 |
| Memory GB | 2.86994 | 2.88920 |

## Why

Pooled prompt throughput for two alternating orders, 15 lengths from 127 to 3968, two slices of real0, 24 generated tokens per case. All 30 generations agreed. The larger versions let each block take further groups of six drafter notes so none are dropped beyond 276.

| Chunk | Prefill tok/s | Approximate untrimmed memory change, MB |
|---:|---:|---:|
| 128 | 1844 | −17 |
| 160 | 1948 | −16 |
| 192 | 2102 | −17 |
| 224 | 2081 | 0 |
| 256 | 2096 | 0 |
| 288 | 2115 | +1 |
| 320 | 2208 | +22 |
| 384 | 2155 | +32 |
| 448 | 2231 | +38 |
| 512 | 2207 | +62 |

At equal decode, 320 and 448 predict roughly +0.9% on score with a small advantage for 320. The 512 prediction was close at +5.3% prefill, with more memory than expected. The 320 candidate gained 3.7% prefill on the official medians. Main dropped to 229 tok/s in round two, making its 1.253 ratio an outlier. Treat the decode difference as inconclusive.

## Lesson

Much of the benefit comes from avoiding tiny final chunks. For 257 tokens, 256 processed 1744 tok/s and 320 processed 2044 tok/s, but at 256 they tied. Consider balancing the last two chunks within the current allocation before paying for larger buffers.
