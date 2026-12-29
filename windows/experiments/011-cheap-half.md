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
