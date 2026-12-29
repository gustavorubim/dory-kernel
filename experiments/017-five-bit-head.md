# 017: a second try at the shortcut for the output head

**Idea:** A6, second try · **Branch:** `exp/017-five-bit-head` · **Date:** 2026-12-29

## Before coding

**Hypothesis:** the output head reads 415 MB in every pass, only to find the largest of 131,072 scores. 009 showed that a rough copy with a proven limit rules out nearly all words, and still gained nothing. Its copy was so rough that some states left over 1,000 words to check, and those rows, scattered over the exact matrix, came back from disk and into memory (181 MB).

So the copy should be a bit finer, not coarser. Simulated on 768 real states (the first 96 words of the benchmark and holdout answers):

| Copy | Size | Words left: median | 90% | Worst | Exact rows the benchmark pulls in |
|---|---|---|---|---|---|
| 3 bits | 164 MB | 21,965 | 105,800 | 130,982 | 403 MB (all of it) |
| 4 bits | 214 MB | 8 | 506 | 10,828 | 272 MB |
| 4 bits + 16 main directions stored exactly | 218 MB | 2 | 81 | 4,201 | 104 MB |
| 4 bits, 8 for the 512 largest columns | 247 MB | 1 | 19 | 689 | 26 MB |
| **5 bits** | **264 MB** | **1** | **11** | **127** | **12 MB** |

One more bit halves the limit, and the number of words left falls much faster than that. Uneven bits are no better than 5 bits everywhere, so I take the simplest.

**The change:** 32 weights share a scale and take 20 bytes: 16 for the upper four bits, 4 for the lowest. The GPU scores all words with this copy. The CPU then reads exact rows only if a second word could still win. The exact head is no longer given to the GPU, except for the `logits` command.

**Prediction:**
- The head's 4.2 ms becomes about 2.7 ms, in passes of about 39 ms: decode x1.037.
- Memory: 2.96 → 2.82 GB, worth x1.025.
- About 700 cold pages from disk: x0.994.
- Together about +5.7%. The bar is +5.3%, so this can go either way.

## Result

**Attempt 1: rejected at +5.18%, needed +5.31%.** It won 5 of 5 rounds: decode 45.30 → 46.53 tok/s, memory 2.964 → 2.829 GB. Close to the prediction of +5.7%.

**What was left:** with cold files, choosing the words took 88 ms over the benchmark, and 20 ms with warm ones. The rest is the GPU doing nothing while exact rows come from disk.

**Changed for attempt 2:** the next pass starts at once with the likely word, and the exact rows are read while the GPU is busy. If another word wins, that pass is thrown away.

| | Time hidden | Passes thrown away | Net |
|---|---|---|---|
| Always start early | 51 ms | 4 of 171 doubts, about 37 ms each | **slower** |
| Only with a clear lead | 39 ms | 0 of 147 | about +0.5% |

"Clear" follows from the arithmetic: what a rounded row lost adds up like noise, to about its limit divided by the square root of 3072, so 1/55. A lead of a tenth of the limit is more than five times that.

