# 054. Combine active rows with a warp OR

**Branch** `win/054-warp-row-mask`

## Before coding

**Idea A37.** Each participating lane knows its row index and whether the row is nonzero. Reduce these votes with a hardware warp OR. This preserves the row order and replaces extraction and folding of individual bits from the ballot. Every lane in the warp takes part even if its vote is zero.

**Prediction.** At 40 projections and 500 saved cycles each over roughly 25 million cycles, that gives +0.08%. [042](042-row-mask.md) found +0.26% with less live state. Expect decode ×1.002, prefill and memory ×1.000, score +0.2%. Confirm the bit pattern, logits and 4096-token generations. Check stack use on the wide kernel.

**Sources.** 042 and the existing matrix and list_columns code. The target is the local sm_89 build.
