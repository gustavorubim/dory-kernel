# 005: a tiled matrix-matrix kernel for prompts

**Idea:** D1 · **Branch:** `exp/005-tiled-matmul` (built on 004) · **Date:** 2026-12-28

## Before coding

**Hypothesis:** while reading a prompt, 256 tokens go through each matrix at once, so arithmetic is the limit, not memory. The current kernel decodes every weight again for each 8 tokens and multiplies with plain dot products. Apple's 8×8 `simdgroup_matrix` multiply keeps the arithmetic units busier, and decoding a tile once for all 256 tokens makes decoding almost free.

**Design:** a threadgroup owns 32 matrix rows. Its SIMD groups (one per 16 tokens) decode a tile of 32 rows × 64 columns into threadgroup memory together, then each multiplies the tile by its own 16 tokens.

**Microbenchmark** (billion multiply-adds per second, 256 tokens, on battery):

| Kernel | FP4 12288×3072 | FP8 12288×3072 | Error vs dot products |
|---|---|---|---|
| Dot products, 8 tokens (now) | 415 | 586 | |
| Tiled, float | 1165 | 1123 | 1e-6 |
| Tiled, half | 1095 | | 8e-3 |
| Tiled, float, 8 tokens per SIMD group | 884 | 917 | 1e-6 |

Half precision is not faster and is less exact, so it stays float.

**Prediction:** reading a token takes about 4.8 billion multiply-adds. At 1.1 trillion per second that is 4.4 ms, plus the recurrent and attention kernels. Prefill should go from 87 to 180-200 tok/s, about 2.2x. That is above the 1.3x "suspicious" line, but the microbenchmark explains it. Decode should not change.

## Result

**Verdict:** merge · +14.1% score, won 5 of 5 rounds (on battery) · prefill 75 → 136 tok/s (1.8x), decode unchanged

**Was the prediction right?** The direction was, but 1.8x is short of the predicted 2.2x. Timing the kernels inside the real stream explains part of it: the kernels that are not matrix multiplies take about 300 ms of a 1,840 ms chunk, and I had not counted them. Attention alone is 172 ms. The matrix kernel itself also runs at roughly 800 billion multiply-adds per second in the engine, against 1,100 in the microbenchmark.

**Learned:**
- Reading a prompt and generating are different problems. One is limited by arithmetic, the other by memory, so they need different kernels for the same matrix.
- Half precision was not faster here, and it was less exact. Measure before trading accuracy for speed.
- The first float version of the microbenchmark wrote past its threadgroup memory. It ran at full speed and returned nonsense, so every benchmark needs a correctness check next to its speed.
