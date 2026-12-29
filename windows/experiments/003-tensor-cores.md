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

## Result

**Verdict:** merge · **Score:** 1.570, +36.8%, won 5 of 5 rounds · prefill 361 → 1,349 tok/s, decode 88.2 → 86.7, memory +17 MB, answers identical (KL 8e-8, as before)

**Was the prediction right?** The kind of gain was, the size wasn't: x3.7 on prompts instead of x6.4. The recurrent state, attention and convolution took the time I expected. The matrices were the part I got wrong. The first version ran at about 30% of the tensor cores' peak, not 60%.

**Is such a large step a bug?** It was checked against the NumPy reference: every layer matches, with the same error as before. It also fits the arithmetic: the old kernel used ordinary cores at a fraction of their peak, and the new one still stays well below the limit of the tensor cores.

**Finding the missing speed took three tries:**

| Change | Prefill, quick test |
|---|---|
| First version: a tile at a time | 1,077 |
| The warps of a core share the same tokens, to read the inputs once | 1,064 |
| Also ask for 2 tiles before computing | 1,186 |
| Also ask for 4 tiles before computing | 1,355 |

I first blamed the traffic from the L2 cache. Sharing the inputs should have cured that, and changed nothing. The cycle counts gave the real answer: a warp spent about 1,660 cycles on a tile, while its 8 tensor instructions keep a tensor core busy for about 128, and 4 warps share one. The warps were waiting for memory. Once they asked for 4 tiles at a time, sharing did matter: without it, the same kernel reached only 1,086.

Going further did not help. 8 tiles needs so many registers that only half the warps fit (1,155). 384 threads instead of 512 gave +2%, too little to add a constant for.

**Not explained:** decode is 1.7% slower, although its kernel did not change. That is within the noise of 3.2%, but it won't be forgotten.

**Learned:**
- A fast unit doesn't help while it waits for data. Compare the cycles a loop takes with the cycles its arithmetic needs before blaming bandwidth.
- Two limits can hide each other. An idea that does nothing can start to work after the next one, so it is worth trying the combinations.
- Rounding can be exact. Splitting a number in two 16-bit halves costs a factor of two, and the tensor cores have more than that to spare.
