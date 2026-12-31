# 045. Count active columns across warp lanes

**Branch** `win/045-active-prefix`

## Before coding

**Idea A29.** The sparse feed-forward matrix first places columns in a shared list in deterministic order. Each warp reads every warp count serially to find its starting index and the length of the list. Have each lane read one count and reduce twice with the hardware integer add. Warp counts are bounded by 32 and total columns by 12,288. An exact integer sum leaves the column order and floating point additions unchanged.

**Prediction.** About 40 feed-forward layers × 150 cycles saved at the start of each sparse operation would be 6000 / 25.8 million = 0.023%. Fewer temporaries could affect register use in the rest of the kernel. Expect decode ×1.0003, prefill and memory unchanged, score +0.03%. Check the list arithmetic for the 12, 16 and 32 warp layouts, output equality and full context.

**Sources.** [020](020-inputs-within-reach.md), [042](042-row-mask.md), local list_columns routine.

## Result

**REJECT** on 8bc144b, attempt 1. Median paired score change +0.11%, 5 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.414. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 295.18 | 295.92 |
| Prefill tok/s | 2012.37 | 2006.85 |
| Memory GB | 2.86806 | 2.86802 |

## Why

Use a lane for each warp's count, with zeroes in extra lanes. One integer reduction sums the earlier warps and another sums all of them. The counts and list occupy disjoint memory, so writing the list can start before every warp has finished reading the counts. CPU simulation matched 60,000 prefixes for 12, 16 and 32 warps.

On 24 prompts with 160 generated tokens, 220.83 → 220.84 and 220.17 → 220.68 tok/s with 1780 passes in both orders. At 3968 + 128 decode moved from 178.07, 190.04 and 202.99 to 178.31, 190.36 and 203.15. Prefill moved from 2111.4, 2116.0 and 2112.4 to 2112.2, 2113.9 and 2108.2. Outputs matched, both peaked at 2874.22 MB dedicated and 81.79 MB shared with 7776 MiB free. Wide verifier stack stayed at 280 bytes.

## Lesson

Parallel counting slightly reduced time on five official pairs but changed only the short setup for each sparse matrix. The GPU still has to read and multiply the same columns. Retain separately.
