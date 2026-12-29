# 019: one line for a weight

**Idea:** A18 (new) · **Branch:** `win/019-one-line-per-weight` · **Date:** 2026-12-29

## Before coding

**The cost of unpacking.** For four words, the loop over a 4-bit matrix has 974 instructions per piece of 2,048 weights. I counted them in the compiler's output (`cuobjdump -sass`):

| What | Instructions |
|---|---|
| Multiply and add | 256 |
| Multiply | 136 |
| Unpack the weights: shift, mask, combine | about 260 |
| Addresses, loads, the sums at the end | about 320 |

**Two things can go:**

1. **Unpacking.** The code masks the size and the sign of a weight separately, shifts each into place and joins them, with different numbers for every position in the word. Instead, shift the weight up until its sign is the top bit, and shift it down again until its size is in place. A shift down copies the sign into the gap, and one mask clears the copies. That is one line for all positions, and three instructions instead of four.
2. **Scaling.** Each of the 16 sums is multiplied by the scale of its row, 4 times per piece, and the inputs by a power of two. If each weight is multiplied by its scale first, both disappear. That product is exact, because a weight has at most 4 significant bits and a scale 4. The step that skips zeros already does it this way.

**Prediction:** 974 instructions become about 850. In the lab, the large matrices wait for memory more than they calculate, so 13% fewer instructions give far less than 13%: decode x1.017 in my own test. Prefill and memory unchanged. **Score +1.7%.** That is below the +3.2% that a normal merge needs, but the code gets shorter, so the rule for simplifications applies: more lines deleted than added, and a score of at least 0.995.
