# 003: tensor cores for prompts

**Idea:** C1 and C2 · **Branch:** `win/003-tensor-cores` · **Date:** 2026-12-29

## Before coding

**Hypothesis:** in a prompt, 256 tokens go through each matrix at once, so arithmetic is the limit, not memory. A token takes about 4.8 billion multiply-adds. The ordinary cores do at most 16 trillion per second (5,888 at 2.75 GHz), so even a perfect kernel would stop near 3,400 tok/s. The tensor cores do four times as many, but only on 16-bit numbers.

**Losing nothing:** the weights fit in 16 bits exactly, because they only have 4 or 8. The inputs don't. So each input is split in two 16-bit numbers, the value rounded and what the rounding lost. That keeps about 22 bits, as good as the 32-bit sums around it. It costs two multiplications, so the net gain is a factor of two.

**Why it fits this model:** a tensor core instruction multiplies 16 rows x 16 columns by 16 columns x 8 tokens. NVFP4 shares a scale between 16 columns of a row. So one instruction covers exactly one scale per row, and the scale can be applied afterwards in 32 bits.

**The change:**
- A new operation splits the inputs once per matrix input, and stores them in the order in which the tensor cores want them.
- A warp takes 16 rows and 32 tokens. It unpacks 16 x 16 weights once for the 32 tokens.
- The few BF16 matrices keep the old kernel, since their values may not fit in 16-bit floats.

**Prediction:** at 60% of the peak, the matrices take 0.25 ms per token. The recurrent state (0.10 ms), attention and convolution (0.05 ms) and BF16 (0.03 ms) stay as they are: 0.43 ms, or about 2,300 tok/s, against 361 now. Score x1.59. Decode unchanged, memory +13 MB.
