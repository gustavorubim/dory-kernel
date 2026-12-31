# 043. Discount continuation after a short copy match

**Branch** `win/043-copy-tail`

## Before coding

**Idea F15.** [032](032-copy-confidence.md) showed that discarding short matches could lose useful starts. Retain the latest matching three or two tokens, including its first-token probability. Lower the probability of continuing a copy until the preceding suffix itself provides more evidence. Prefer four-token verification when the long copy is unlikely to last. Keep the exact greedy verifier, drafter and extension policy unchanged.

**Prediction.** Copies are about 13% of passes. If a third can avoid the roughly 3.5 ms widening cost on a 10 ms pass, the gross saving is 1.5%. Losing .012 words per pass costs .46%. Expect decode ×1.010, unchanged prefill and memory, score +1.0%. Choose the setting from selection windows only, then freeze it before timing. Check repeated inputs and 4,096 tokens as well.

**Sources.** [031](031-pass-prices.md), [032](032-copy-confidence.md), [041 timing](../drafter/coupled/p041.json) and deployed selection traces.

## Result

**REJECT** on d11913b, attempt 1. Median paired score change -0.10%, 1 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.389. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 295.07 | 294.79 |
| Prefill tok/s | 2007.63 | 2005.58 |
| Memory GB | 2.86804 | 2.86803 |

## Why

Among selection positions with at least seven tokens available to copy, a two-token match with no longer context got all seven right 5.8% of the time. At nine matching tokens this reached 31.3%. Sweeping nine matching lengths and five probabilities, continuation .55 below nine tokens and .85 otherwise gave 261.63 estimated tok/s against 257.32. The fraction of passes checking five or more tokens fell from 18.14% to 13.37%. This choice was fixed before live measurements.

On 36 prompts in opposite orders the rate changed from 232.00 and 231.17 to 235.35 both times. Estimated passes fell from 2523 to 2508. On 16 repeated inputs it moved from 261.00 to 261.26. For three full 3968 + 128 sequences decode went from 177.91, 190.30 and 202.99 to 185.30, 198.34 and 209.36. Prefill went from 2105.5, 2112.2 and 2109.2 to 2106.7, 2111.0 and 2109.2. All outputs matched. Both processes peaked at 2874.22 MB dedicated and 81.79 MB shared with at least 7722 MiB free.

## Lesson

Retaining short matches avoided the large regression seen in 032. Across the official pairs the result was still flat to slightly slower. The model estimated the gain on varied inputs well. Retain the branch for long-context review. Work on reducing verification costs independent of prompt mix.
