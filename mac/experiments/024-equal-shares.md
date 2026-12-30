# 024: equal shares when skipping zeros

**Idea:** Windows 020 and 009, brought over · **Branch:** `exp/024-equal-shares` · **Date:** 2026-12-29

## Before the branch: what limits this kernel?

**On Windows** two experiments made the step that skips zeros faster. 009 divided its work equally (+14.1%). 020 put the inputs of the needed columns next to each other, all words of a column together, and worked on 6 columns at a time. The Mac's backlog said that equal shares are not needed here, because Metal hands out threadgroups to whichever core is free. I had never measured that.

**How much is there to skip?** Over real passes of four words, one word needs 12.3% of the columns, and all four together 27.0%. The Mac's kernel reads them for each word separately, so 49%.

**The step alone**, on real inputs, in µs per matrix (33 per pass):

| | 1 word | 2 words | 4 words |
|---|---|---|---|
| Main | 67 | 133 | 201 |
| Reading each column once for all words | 64 | 130 | 235 |
| Without reading weights at all | 72 | 117 | 206 |
| Only looking for the non-zeros | 15 | 34 | 58 |
| Listing the needed columns first, 4 at a time | 65 | 130 | 211 |
| **Listed, in 20 equal shares, then added up** | **50** | **94** | **140** |

The first four changes did nothing, so neither the weights nor the search was the limit. All these versions had one thing in common: a threadgroup took 256 rows and 32 KB of threadgroup memory. That is all that a core has, so it can only hold one. **3,072 rows make 12 threadgroups, and there are 10 cores.** So 10 of them ran, then 2, while 8 cores waited.

**The change:** three small steps instead of one.
1. `list` writes down the columns that at least one word needs, with the inputs of all words side by side.
2. `skip` has 20 threadgroups. Each takes 1/20 of that list, with all rows, and needs no threadgroup memory.
3. `gather` adds up the 20 results.

**Prediction**, from timing passes with a fixed number of words: x0.983 for one, x0.994 for two, x0.954 for four. With the benchmark's mix of passes that is **decode x1.03**, prefill x1, memory x1. **Score +3%**, too little alone. Windows had the same problem with its version, and judged it together with the drafter that remembers, which waits here as 022.

## Result

**Verdict:** reject, attempt 1 · **Score ratio x1.018**, won 5 of 5 rounds, needed x1.053 · decode 52.98 → 54.57 tok/s (x1.030), prefill 220.0 → 219.8, memory 2.822 → 2.824 GB, answers identical (KL 8e-8, all 8 texts the same)

## Why

Decoding gained what I predicted (x1.03). The score gained less because the judge takes the median of five rounds, and prefill and memory each cost a little in some of them.

Windows got +2.7% from its version in its own test, and didn't merge it alone either. This branch stays, to be judged together with 022.

**The backlog was wrong.** It said that equal shares are not needed on the Mac, because Metal gives the next threadgroup to the first core that is free. That is true, and it doesn't help when there are 12 large pieces for 10 cores.

## Lesson

Count the pieces and the workers. If there are only slightly more pieces than workers, most workers wait for the last few. And if four different versions of a kernel take equally long, stop changing it and look for what they have in common.

**Sources:** [Windows 009](../../windows/experiments/009-even-shares.md), [Windows 020](../../windows/experiments/020-inputs-within-reach.md). Apple lists 32 KB of threadgroup memory as the most that one threadgroup can use: [Metal feature set tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf).
