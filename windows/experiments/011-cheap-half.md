# 011: the second half for free

**Idea:** C5 (new) · **Branch:** `win/011-cheap-half` · **Date:** 2026-12-29

## Before coding

**Where the time goes:** reading a prompt is the one measure where we still lose to llama.cpp, 1,506 against 1,718 tok/s. Of the 436 million cycles for 256 tokens, 342 million go to the matrices, which run on the tensor cores. I left out one part of that kernel at a time, which gives wrong answers but honest times. Million cycles:

| Left out | Matrices |
|---|---|
| Nothing | 357 |
| Reading the inputs | 311 |
| Reading the weights | 301 |
| One of the two tensor instructions | **238** |
| All of these | 115 |

So it waits for the tensor cores more than for memory. In 003 it was the other way round.

**Hypothesis:** each matrix is multiplied twice: by the inputs rounded to 16 bits, and by what that rounding lost. Both instructions add up in 32 bits. The same instruction exists with sums in 16 bits, and a GeForce card runs that one twice as fast. A test with nothing but these instructions, 16 warps per core:

| Per 16 x 16 weights and 8 tokens | Cycles per core |
|---|---|
| One, 32-bit sums | 8.0 |
| One, 16-bit sums | 4.0 |
| Two, 32-bit sums (now) | 16.0 |
| One of each | **9.1** |

The lost half does not need sums in 32 bits.

**Is that still exact?** As exact as it was. The rounded half holds the first 11 binary digits of an input, and the lost half the next 11. A 16-bit sum keeps 11 digits, so its rounding error lies 22 digits below the result, about as small as the rounding of ordinary 32-bit numbers. The sum must also stay in range, below 65,504. A token is scaled so that its largest input is below 2^15, so rounding loses at most 8. I scale what is lost by 2^8, to at most 2,048, so that small values keep their digits. The largest FP8 weight is 1.75 in this format, and 16 products are added: at most 16 x 2,048 x 1.75 = 57,344. It fits, whatever the prompt.

**Prediction:** leaving out one instruction saved 119 million cycles, for 8 tensor-core cycles per tile. This saves 6.9 of those 8: 103 million of 436. Prefill x1.3 at best, to about 1,950 tok/s, which would pass llama.cpp. Decode and memory don't change. Score x1.3^0.25 = +6.8%.

## Result

**Verdict:** merge · **Score:** 3.691, +3.6%, won 5 of 5 rounds · prefill 1,469 → 1,739 tok/s, now ahead of llama.cpp's 1,718 for the first time · decode 192.4 → 191.8, memory unchanged, answers identical (KL 8e-8, all 8 texts the same)

## Why

**Was the prediction right?** The direction was, the size wasn't: x1.18 instead of x1.3. Million cycles for 256 tokens, quick tests that vary by a few percent:

| | Whole pass | Matrices |
|---|---|---|
| Before | 439 | 343 |
| Lost half in 16 bits, converted back for every tile | 379 | 283 |
| Block scales multiplied into the weights, converted back every 4 tiles | 358 | 266 |
| The warps wait for each other every 128 tiles instead of 64 | 352 | 262 |
| Leaving the lost half out altogether (wrong answers) | 328 | 233 |

**The first version gained only half.** Its tensor instruction was cheap, but its result had to become 32 bits again, be corrected for the scaling, and be added to a sum: 12 ordinary instructions per lane, for every tile and 8 tokens. I had counted only the tensor cores.

**The scales were in the way.** Each block of 16 weights has a scale of its own, so every tile's result had to be multiplied before it could be added to the others. But the scales can go into the weights first. A weight has at most 4 binary digits and a scale at most 4, so their product fits in 16 bits without rounding. Then one sum can run on over all tiles, and the multiplication is done once instead of once for every 8 tokens.

**The 16-bit sum can't run on forever**, because it would overflow, and its rounding would grow. Four tiles are what fits: at most 64 columns x 8 x 4 x 28 = 57,344. For that, FP8 scales are measured from the largest one in their matrix. I checked all matrices: the widest range that runs on the GPU is a factor of 2^11, in layer 48, which is exactly as wide as this format can take without loss.

**What is left:** the loop over 4 tiles has 371 instructions, and only 32 of them are for the tensor cores. About 140 unpack weights and 80 compute addresses. With everything else left out, they still took a third of the time.

## Lesson

A processor's units may offer the same operation at two prices. Look for work that doesn't need the expensive one, here a sum whose last digits don't matter. And count what surrounds the fast instruction: converting its result can cost as much as was saved. Do it rarely, by moving the obstacle, here the scales, out of the loop.

**Sources:** [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/), `mma.sync`, for the types that the instruction accepts. The speeds were measured here.
