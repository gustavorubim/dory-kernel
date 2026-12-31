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
