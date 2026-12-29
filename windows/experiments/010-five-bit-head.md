# 010: a smaller output head, with a proven limit

**Idea:** B4, credit to 009 and 017 on the Mac · **Branch:** `win/010-five-bit-head` · **Date:** 2026-12-29

## Before coding

**Hypothesis:** the output head reads 415 MB in every pass, only to find the largest of 131,072 scores. A copy with 5 bits per weight is 264 MB. It gives each score with an error, but also a limit that the error can't exceed. A word whose highest possible score is below another word's lowest possible score can't win. On the Mac that left 1 word in most cases, and 11 or fewer in 90%. Only those are scored with the exact weights, so the answer can't change.

**The copy:** 32 weights share a step, 1/16 of the largest of them, and each is rounded to the middle of one of 32 steps. So no weight is off by more than half a step, and

    |error of a score| <= sum over the blocks of: step / 2 x (sum of |x| in the block)

The sums of |x| are the same for all words, so each core works them out once. Per word the limit costs one multiplication for every 32 weights.

**On the GPU:**
1. Every core scores its words. It stores the highest possible scores, and passes on the best of the lowest possible ones.
2. After one wait, every core knows the best of those, and lists its words that could still beat it. There used to be a wait and a search here already, so this adds none.

**On the CPU:** if more than one word is left, it reads their exact rows from the model file and decides. The file is read, not mapped, so the rows don't stay in memory. The exact head is only sent to the GPU for the `logits` command.

**Prediction:**
- The head takes 2.5 of 25 million cycles in a normal pass, and of 30 in a checking pass. At the same bytes per cycle, 264 of 415 MB take 1.6: decode x1.034.
- Reading a few rows in about half of the passes: some 30 µs each, x0.998.
- Memory 3.388 → 3.237 GB, worth x1.023.
- Together about +5.5%. The bar is +3.2%.
