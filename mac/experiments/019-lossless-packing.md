# 019: store the weights without their redundancy

**Idea:** A8, extended to the scales · **Branch:** `exp/019-lossless-packing` · **Date:** 2026-12-29

## Before coding

**Hypothesis:** a pass is limited by the bytes it reads, and some of those bytes say nothing new. The weights' 4-bit values are already dense (3.97 of 4 bits), but their scales are not:

| | Size in RAM | Read per pass | Information |
|---|---|---|---|
| NVFP4 scales, one byte per 16 weights | 157 MB | about 230 MB | 3.7 of 8 bits |
| MXFP8 scales, one byte per 32 weights (without the head) | 24 MB | about 35 MB | 1.1 of 8 bits |
| MXFP8 values (without the head) | 750 MB | about 1,100 MB | 6.6 of 8 bits |

**The change:** 16 neighbouring NVFP4 scales become one base byte and sixteen 4-bit differences: 9 bytes instead of 16. In 95% of the groups all sixteen fit. The others store a position in an overflow list that holds their 16 original bytes. So every scale comes back exactly, and any block's scale can still be found without reading the ones before it. The other two rows of the table follow if this works.

**Prediction for the NVFP4 scales alone:**
- Memory: -60 MB of 2,830, worth x1.011.
- About 90 MB less to read per pass, 0.9 ms of 33.6 at 98 GB/s: x1.027 for one and two tokens, less for four, where arithmetic is the limit.
- Together about +3.5%, if unpacking is free. The FP8 scales add about 1%, and the FP8 values about 1.5% (prototype measured after 013). All three: about +6%.

**Risk:** reading three places per block instead of two, and a branch for the overflow.

## Result

**Not judged: stopped by my own measurement.** The packing works and is exact: identical text on all 8 benchmark and holdout prompts, and the scales take 113 MB instead of 181 MB. But passes do not get faster.

Milliseconds per pass, from a profile that runs every kernel on its own:

| Kernel | Tokens | Now | Packed | Packed, no overflow check (wrong answers) | No scales at all (wrong answers) |
|---|---|---|---|---|---|
| NVFP4 9216x3072 | 1 | 5.62 | 5.65 | 5.41 | 5.02 |
| | 2 | 5.84 | 5.95 | 5.73 | 5.49 |
| | 4 | 7.50 | 7.77 | 7.60 | 7.07 |
| Zero-skipping 3072x12288 | 1 | 2.21 | 2.73 | | |
| | 2 | 3.22 | 4.12 | | |

**Was the prediction right?** For memory yes (-68 MB, predicted -60). For speed no: I predicted 0.9 ms less per pass and got 0.5 to 2 ms more.

**Why:**
- The last column is the most that any packing of the scales could give. For two tokens, the most common pass, that is about 1 ms of 35 with *all* scales gone, so half of them gone is worth 1 to 1.5%. I had counted bytes, but only passes with one token are limited by bytes alone.
- The check for overflow costs as much as the smaller scales save. Only 5% of the groups need it, but 32 lanes run together, so if one takes the branch, all wait.
- The zero-skipping kernel jumps from column to column. For it, one more place to read is one more jump.

What is left is about +1% for the memory, and the FP8 values would add about 1.5%. That is far from the bar.

**Learned:**
- **Measure the ceiling first.** Deleting the thing you want to shrink takes two minutes and gives a wrong answer, but the right upper limit on what shrinking it can gain.
- **On a GPU, a rare branch is not cheap.** What counts is how often *any* of the 32 lanes needs it.
- **Bytes are the limit only while nothing else is.** That was true for one token per pass. With guesses, most passes have two or four.
