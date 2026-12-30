# 024. Share scratch space across layers

**Idea D1** · **Branch** `win/024-share-scratch` · 2026-12-30

## Before coding

The engine records layers in sequence. The same large workspace already holds either MLP activations or attention inputs and output. It can also hold the GDP convolution inputs, the earlier adapter output and the later loop update projection. These operations finish before the next user of that space. Similarly the MLP partial sums and GDP key products can share one auxiliary buffer. Their sizes depend on the GPU and the prompt chunk, so take the larger. Keep the persistent states, replay material, separate input halves, and all weights untouched.

**Prediction.** At 256 tokens, remove 256 × (11,264 + 256 + 3,072) × 4 = 14.94 MB. The smaller auxiliary allocation adds 256 × (8 × 12 + 96 × 4) × 4 = 0.49 MB saved. Total 15.43 MB requested. The arena buys memory in chunks of at least 16 MiB. If one such allocation disappears, measured memory goes from 2.837 to 2.820 GB (×0.994). Decode and prefill ×1.000, score √(2.837 / 2.820) = **+0.3%**. The allocation order could change the actual saving. The simpler representation may qualify under the judge's simplification rule if it removes more lines than it adds.

**Sources.** [013 on the allocator](013-no-gaps.md), [Mac 026 on sharing scratch](../../mac/experiments/026-memory-as-needed.md).

## Result

**Merge as a simplification.** Attempt 1, commit `276ba67`. The paired score ratio was 1.00055 with three wins in five. The engine diff added 24 lines and removed 25. The ordinary performance threshold was 1.03158. KL 8.25e-8, top-1 agreement 100%, token gap zero. Score 5.732 against the stored baseline.

| Metric | 022 in the same run | 024 |
|---|---:|---:|
| Decode, tok/s | 262.43 | 263.08 |
| Prefill, tok/s | 2,011.56 | 2,004.64 |
| Memory, GB | 2.83718 | 2.83705 |

## Why

The engine eliminated four allocations by reusing two workspaces. The measured peak changed by only 0.14 MB, well below one allocation chunk. The predicted 15.43 MB reduction in requested bytes did not translate into a measurable reduction in process memory. The arena can pack later requests differently, and the judge counts whole allocations and resident pages. A count of requested bytes alone cannot tell us which effect dominated.

## Lesson

Simpler lifetimes are useful for future changes, especially larger prompt chunks. Treat both speed and peak memory as unchanged. The difference between the absolute scores for 022 and 024 mostly reflects the machine running at different speeds. The paired ratio measures this change.

## Review after merging

One fresh run of the official holdout command on 30 December. The first two rows use the speed questions, the last two the four reserved prompts.

| Set and engine | Decode tok/s | Prefill tok/s | Memory GB |
|---|---:|---:|---:|
| Speed · llama.cpp | 65.59 | 1,831.44 | 5.130 |
| Speed · 024 | 262.91 | 2,000.21 | 2.837 |
| Holdout · llama.cpp | 65.56 | 1,758.27 | 5.127 |
| Holdout · 024 | 196.62 | 1,943.21 | 2.842 |

Decode is 4.01× on the speed set and 3.00× on the holdout. Our own rate drops 25.2%, while llama.cpp is almost flat. This is consistent with differing predictability. The holdout result measures the whole engine. There was no paired holdout run of 021 to isolate the drafter's contribution.
