# 030. Find the useful prompt chunk size

**Branch** `win/030-chunk-size`

## Before coding

**Idea C9.** Compare 128 through 512 prompt tokens per pass. Keep the 256-token KV pages and the same verifier. The drafter projects six tokens on each of 46 blocks today, so longer passes need a second round of projections. Cover whole chunks, partial chunks and note wrap. No new approximations.

**Prediction.** Doubling the chunk saves one prompt weight traversal per 512 tokens. At 3.69 GB / 446 GB/s that saves about 8.3 ms in 240 ms if all else is equal. Better use of the last wave of warps might take that to +6% prefill. About 196 KB of scratch per extra token adds 50 MB for 512. Decode ×1.000, prefill ×1.060, memory ×1.017, **score +0.6%**. 128 would save 25 MB but paying for two weight reads per 256 could lose 6% prefill or about 1.1% score overall. Measure both directions.

**Sources.** Windows IDEAS C9, [024](024-share-scratch.md), show(), kv_store() and read_prompt() in the Windows engine.
