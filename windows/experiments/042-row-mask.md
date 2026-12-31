# 042. Fold nonzero flags for all tokens by row

**Branch** `win/042-row-mask`

## Before coding

**Idea A28.** Each feed-forward projection constructs a mask of rows that are nonzero for any token. It currently extracts 16 bits separately per warp on the common four-token pass, or 32 twice for eight tokens. Each group of lanes holds the same row order. Combine the ballots across halves and test one repeated bit pattern per row. Preserve the order of the live columns and all floating point work.

**Prediction.** If 40 projections each save 500 cycles over 25.8 million cycles per four-token pass, the direct gain is 0.08%. Reduced register pressure may double it. Expect decode ×1.0015, prefill ×1.000, memory ×1.000, score +0.15%. Check each bit against the old formula and generated outputs at full context.

**Sources.** [037](037-decode-index.md), [041 profile](../drafter/coupled/p041.json) and the existing matrix and list_columns routines.
