# 059: unpack weights two at a time

**Idea:** what the assembly climb found after D005: D010, D013, D015 to D018 and D028 · **Branch:** `win/059-paired-unpack` · **Date:** 2026-12-31

## Before coding

**Hypothesis:** a weight arrives as 4 or 8 bits and has to become a float before it can be multiplied. Today that takes about three integer instructions per weight: shift the sign to the top, shift back down, mask. A 16-bit float is wide enough for every NVFP4 and FP8 value, and two of them fit in one register, so one shift and one mask can serve several weights, and the step from 16 to 32 bits is a single instruction that the integer units have nothing to do with. Four edits, all exact:

1. **Short passes, NVFP4** (D015, D016): eight weights take seven shifts and masks and four byte moves, not 22 integer operations.
2. **Short passes, FP8** (D013): the GPU's own instruction turns two FP8 numbers into two 16-bit floats.
3. **Skipping zeros** (D017): a weight and its scale are multiplied as 16-bit pairs. Both have few digits, so nothing is rounded.
4. **Prompts** (D010): the same for the tensor cores' tiles, where the two weights only have to end up 16 bits apart.

And one from D028: 42 of 46 cores have no token to normalise in a short pass, but they all read the layer's parameters first. Now they look at the number of tokens before they read.

**Prediction.** The assembly judge gave each edit alone +0.3 to +0.6% decode, about 1.5% together, and 2.4% prefill. A first check of this patch on 48 questions of my own, before I wrote this note: the same 48 texts, 24,554 → 24,286 thousand cycles for a pass over four tokens (−1.1%), and +1.2 to +1.3% words per second. So decode ×1.012, prefill ×1.024, memory ×1.000, and a score of 1.012 × 1.024^0.25 = **+1.8%**. That is below the bar of +3.16%, and it is 16 lines longer, so I expect **a reject by the rules even if every round is won**. It is worth the judge's time because it says whether the C++ engine has caught up with the assembly one, and a later branch can build on it, as 021 did with 020.

**If I'm wrong:** the compiler had already found some of these, or the longer kernel has to put more numbers in slow memory (the stack of the four-token kernel grew from 8 to 16 bytes).

## Result

**Reject: +2.0%, five wins in five rounds, and a merge needs +3.2%.** As predicted.

| | 057 | 059 | |
|---|---:|---:|---:|
| Decode, tokens/s | 303.1 | 307.3 | +1.4% |
| Prefill, tokens/s | 2,146 | 2,204 | +2.7% |
| Memory, GB | 2.868 | 2.868 | 0 |
| Score | 6.68 | 6.82 | +2.0% |

The gates see no difference: KL 8.2e-8, top-1 100%, token gap 0.

On 48 questions that the judge doesn't use, three rounds each, with the assembly engine next to it:

| Tokens per second | Invented questions | Real people's questions | Milliseconds per pass |
|---|---:|---:|---:|
| 057 | 242.7 | 252.6 | 9.68, 9.75 |
| **059** | **246.4** | **256.3** | 9.54, 9.61 |
| Assembly, D029 | 246.7 | 256.9 | 9.53, 9.58 |

All 48 texts are the same in all three.

## Why

The prediction was +1.8%: decode ×1.012 and prefill ×1.024, against ×1.014 and ×1.027 measured. Thousand cycles in a pass over four tokens, by kind of work (mean of four texts):

| | 057 | 059 |
|---|---:|---:|
| Whole pass | 24,554 | 24,286 |
| Normalising | 536 | 428 |
| Skipping zeros, NVFP4 | 1,716 | 1,653 |
| Large NVFP4 matrices, 12288 × 3072 | 3,031 | 3,000 |
| Grouped matrices | 7,437 | 7,407 |

The largest saving is the one line that lets idle cores leave the normalisation before they read anything. Next comes skipping zeros, where every weight needs its own scale, so there was the most to unpack. The big matrices hardly change. They wait for memory, and faster arithmetic doesn't shorten that wait.

This also closes the gap between the two engines: the C++ one is now within 0.2% of the assembly one. The assembly climb found these edits, and the compiler can make the same code once the C++ says what is meant.

## Lesson

Arithmetic only costs time where the data is already there. The same trick saved 4% in the step that reads little, and 1% or less in the steps that read a lot. The change is exact and won every round, so a later branch may start from it, as 021 did from 020.

**Sources:** [D010](../asm/derived/experiments/D010-paired-unpack.md), [D013](../asm/derived/experiments/D013-native-fp8.md), [D015](../asm/derived/experiments/D015-nvfp4-halves.md), [D017](../asm/derived/experiments/D017-sparse-pairs.md) and [D028](../asm/derived/experiments/D028-active-norm.md) of the assembly climb, and NVIDIA's [PTX reference](https://docs.nvidia.com/cuda/parallel-thread-execution/) for `cvt` from FP8.
