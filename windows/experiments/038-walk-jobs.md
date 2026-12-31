# 038. Walk consecutive matrix jobs without repeated division

**Branch** `win/038-walk-jobs`

## Before coding

**Idea A26.** After [037](037-decode-index.md) each warp owns a contiguous interval of matrix pieces. It still divides the current piece number by a runtime width on every iteration. Compute the first job once and increment at job boundaries. Compare an incrementing counter, a loop over jobs with a freshly initialized accumulator, and specializing common widths at the quotient only. Keep the exact piece order and partial sums. The last and first shared jobs still need to be combined by the second warp.

**Prediction.** With 180 matrix calls, eight pieces per active warp and about 12 avoided instructions per piece there are roughly 17,000 warp instructions saved on one warp per block. Sixteen warps per block and four issuing partitions would put that at 69,000 cycles, about 0.27% of a four-token pass. A shorter dependency chain might double that gain. Decode ×1.005, prefill ×1.000, memory ×1.000, **score +0.5%**. Check generated code and full logits, including one-column-piece matrices.

**Sources.** The local matrix loop in 037, [017](017-lean-kernels.md), [020](020-inputs-within-reach.md).
