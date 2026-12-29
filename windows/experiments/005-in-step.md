# 005: keep the warps in step

**Idea:** C4 · **Branch:** `win/005-in-step` · **Date:** 2026-12-29

## Before coding

**Hypothesis:** in a prompt, the 16 warps of a core multiply different rows by the same tokens. One warp's read of the inputs brings them into the core's L1 cache, and the others find them there, if they come by soon enough. Nothing keeps the warps together. In a matrix of 12,288 rows a warp works through 9 strips of rows without ever waiting for the others, and in one of 12,288 columns through 768 tiles. As they drift apart, the 128 KB of L1 no longer hold what each needs, and the same inputs are read from the L2 cache again and again.

This would explain why 004 made only the largest matrices slower, by up to 45%, without touching their code: how fast warps drift depends on small accidents of timing.

**The change:** a barrier inside the loop over the tiles. All warps of a core wait for each other every so many tiles. A barrier costs little, but a warp that waits does no work, so how often is a matter of trying.

**Prediction:** the largest matrices return to at least their speed in 003. They took 125 of 516 million cycles for a chunk of prompt, and should take 88: prefill x1.08, back to 1,320, or somewhat better since GDP is faster now. Score +2%. That is below the 3.2% the judge asks for, unless the matrices of 3,072 rows gain too.

**If I'm wrong:** the barrier will make no difference or cost a little, and the cause is something else, such as where the buffers lie in memory.

## Result

**Verdict:** merge · **Score:** 1.784, +3.7%, won 5 of 5 rounds · prefill 1,227 → 1,468 tok/s, decode and memory unchanged, answers identical

**Was the prediction right?** Yes, and it was a little low: prefill x1.20 instead of x1.08, and +3.7% instead of +2%.

**The matrices are in one of two states.** Millions of cycles for one matrix and 256 tokens:

| | 003 | 004 | Loop rewritten, no barrier | With the barrier |
|---|---|---|---|---|
| NVFP4, 12288 x 3072 | 2.2 | 3.4 | 2.1 | 2.1 |
| FP8, 12288 x 3072 | 2.4 | 3.6 | 3.6 | 2.4 |

Without a barrier, luck decides whether the warps stay together, and any change to the kernel rolls the dice again. In the third column one format won and the other lost. With the barrier both are always fast. I can't see the L1 cache itself, so the explanation rests on this pattern.

**How often to wait**, quick test, prefill: never 1,416 · every 192 tiles 1,468 · 64: 1,470 · 32: 1,448 · 16: 1,399 · 4: 1,251.

**Learned:**
- If threads share a cache, make sure that they arrive together. Sharing that only happens by accident can stop at any time.
- When unrelated code gets slower, look for luck in the old version. Then the fix is to remove the luck, not to restore the old code.
- This also casts doubt on the small steps in the table of 003: some of them may have been the same luck.
