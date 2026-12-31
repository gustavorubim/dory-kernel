# 048. Index partial matrix sums by which warp starts the job

**Branch** `win/048-partial-sums`

## Before coding

**Idea A32.** A warp can finish a job it entered partway through and can start one that ends after it. Only the warp that owns the first piece can store a partial sum for the latter case. Give that sum one slot and the continuation another. The second warp combines contributions in increasing warp order, starting with the previous warp. This avoids re-evaluating each warp's starting index to select the slot. An empty warp always starts at the end of all pieces, so the existing loop bound excludes it.

**Prediction.** The four-token dense loop accounts for over half a pass. Saving about 300 cycles on each of 180 shared reductions per 25.8 million cycles would improve decode by .21%. Allow prefill ×1.000, memory ×1.000, decode ×1.002, score +0.2%. Compare sharing schedules, exact logits, generations and peak memory.

**Sources.** [037](037-decode-index.md), [047](047-dense-widths.md), the existing first_job and matrix code.
