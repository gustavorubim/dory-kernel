# 024. Share scratch space across layers

**Idea D1** · **Branch** `win/024-share-scratch` · 2026-12-30

## Before coding

The engine records layers in sequence. The same large workspace already holds either MLP activations or attention inputs and output. It can also hold the GDP convolution inputs, the earlier adapter output and the later loop update projection. These operations finish before the next user of that space. Similarly the MLP partial sums and GDP key products can share one auxiliary buffer. Their sizes depend on the GPU and the prompt chunk, so take the larger. Keep the persistent states, replay material, separate input halves, and all weights untouched.

**Prediction.** At 256 tokens, remove 256 × (11,264 + 256 + 3,072) × 4 = 14.94 MB. The smaller auxiliary allocation adds 256 × (8 × 12 + 96 × 4) × 4 = 0.49 MB saved. Total 15.43 MB requested. The arena buys memory in chunks of at least 16 MiB. If one such allocation disappears, measured memory goes from 2.837 to 2.820 GB (×0.994). Decode and prefill ×1.000, score √(2.837 / 2.820) = **+0.3%**. The allocation order could change the actual saving. The simpler representation may qualify under the judge's simplification rule if it removes more lines than it adds.

**Sources.** [013 on the allocator](013-no-gaps.md), [Mac 026 on sharing scratch](../../mac/experiments/026-memory-as-needed.md).
