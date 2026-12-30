# 026: memory as it is needed

**Idea:** Windows 012 and 013, brought over (C4 and C3) · **Branch:** `exp/026-memory-as-needed` · **Date:** 2026-12-29

## Before coding

**On Windows**, 012 made room for past words (the KV cache) in blocks of 256 when the text reaches them, and 013 filled the gaps that CUDA leaves between arrays. Together they saved about 560 MB, part of it by 012's rough output head, which the Mac has since 017.

**What fits the Mac?** The gaps don't exist here: Metal gives each buffer its own pages of 16 KB, and the weights are used in place from the model's file. The counterpart is our own arrays. I counted them:

| | MB | Needed |
|---|---|---|
| KV cache, 9 layers, 4,096 words | 151.0 | 47.2 for 1,280 words, the longest text in the benchmark has 1,120 |
| Working space for a prompt's 256 words | 55.3 | 40.2, see below |
| State and past inputs of 34 recurrent layers | 45.1 | all |

**The changes:**

1. **The cache grows by 256 words at a time.** Windows needs a list of blocks for that. Here, CPU and GPU share one memory, so there is a simpler way: reserve addresses for all 4,096 words, which costs nothing, and give the GPU a longer view of the same addresses when the text grows. Nothing is copied. It only works if the words lie one after the other, so a word's 8 heads now lie together, instead of all words of one head.
2. **Two arrays share one place.** The MLP's inner numbers (12.6 MB) and the inputs of the recurrent state (12.0 MB) are never needed at the same time.
3. **No array of zeros** (3.1 MB). It was only there to copy numbers by adding zero to them.

**Prediction:** -103.8 -12.0 -3.1 = -119 MB, so 2.822 → 2.703 GB. Speed unchanged: attention reads 256 bytes at a time per head, as before, only from places that lie further apart. **Score +2.2%.** Too small alone.

## While building: a win that wasn't one

The first version saved 165 MB instead of the 119 I had predicted. More than predicted is a reason to look, not to celebrate. I counted again after texts of different lengths:

| The engine's own memory, MB | 25 words | 1,120 words | 3,000 words |
|---|---|---|---|
| Main | 330.9 | 331.3 | 338.7 |
| First version | 165.3 | 166.1 | 171.0 |
| **Final version** | **174.3** | **212.5** | **278.5** |

A cache that grows must need more memory for longer texts, and this one didn't. macOS counts a page of memory for a program when its CPU touches it for the first time. In the first version only the GPU ever wrote to the cache, so nobody was charged for it. The memory was used all the same, and the judge would have reported 47 MB too little.

Now the CPU writes zeros to new pages first. That takes less than a millisecond for 256 words, and the numbers fit: 331.3 - 212.5 = 118.8 MB.

## Result

**Verdict:** reject, attempt 1 · **Score ratio x1.038**, won 4 of 5 rounds, needed x1.053 · memory 2.821 → 2.703 GB, decode 52.58 → 52.33 tok/s, prefill 218.2 → 221.7, answers identical (KL 8e-8, all 8 texts the same)

## Why

**Memory did exactly what I predicted:** 2.703 GB. That alone is worth x1.022. The other 1.5% must be luck with the speed, because nothing in this branch makes the engine faster: decode went down by 0.5% and prefill up by 1.6%, both within what the judge measures for equal engines on a warm Mac.

**The new order of the cache costs nothing.** All heads of one word now lie together, so a head's numbers for the next word are 2 KB away instead of right behind it. Attention still reads 256 bytes in one go.

The branch stays, to be judged together with 022, 024 and 025.

## Lessons

- **On a computer with one memory, growing is free.** Windows needed a list of blocks and a kernel that walks through it. Here, the GPU just gets a longer view of the same addresses.
- **Check a gain that is too good as carefully as one that is missing.** The 47 MB too many were not saved but not counted.

**Sources:** [Windows 012](../../windows/experiments/012-store-less.md) and [013](../../windows/experiments/013-no-gaps.md). Apple's [newBufferWithBytesNoCopy](https://developer.apple.com/documentation/metal/mtldevice/makebuffer(bytesnocopy:length:options:deallocator:)) wants the address and the length to be whole pages.
