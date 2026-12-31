# 043. Discount continuation after a short copy match

**Branch** `win/043-copy-tail`

## Before coding

**Idea F15.** [032](032-copy-confidence.md) showed that discarding short matches could lose useful starts. Retain the latest matching three or two tokens, including its first-token probability. Lower the probability of continuing a copy until the preceding suffix itself provides more evidence. Prefer four-token verification when the long copy is unlikely to last. Keep the exact greedy verifier, drafter and extension policy unchanged.

**Prediction.** Copies are about 13% of passes. If a third can avoid the roughly 3.5 ms widening cost on a 10 ms pass, the gross saving is 1.5%. Losing .012 words per pass costs .46%. Expect decode ×1.010, unchanged prefill and memory, score +1.0%. Choose the setting from selection windows only, then freeze it before timing. Check repeated inputs and 4,096 tokens as well.

**Sources.** [031](031-pass-prices.md), [032](032-copy-confidence.md), [041 timing](../drafter/coupled/p041.json) and deployed selection traces.
