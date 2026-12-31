# 045. Count active columns across warp lanes

**Branch** `win/045-active-prefix`

## Before coding

**Idea A29.** The sparse feed-forward matrix first places columns in a shared list in deterministic order. Each warp reads every warp count serially to find its starting index and the length of the list. Have each lane read one count and reduce twice with the hardware integer add. Warp counts are bounded by 32 and total columns by 12,288. An exact integer sum leaves the column order and floating point additions unchanged.

**Prediction.** About 40 feed-forward layers × 150 cycles saved at the start of each sparse operation would be 6000 / 25.8 million = 0.023%. Fewer temporaries could affect register use in the rest of the kernel. Expect decode ×1.0003, prefill and memory unchanged, score +0.03%. Check the list arithmetic for the 12, 16 and 32 warp layouts, output equality and full context.

**Sources.** [020](020-inputs-within-reach.md), [042](042-row-mask.md), local list_columns routine.
