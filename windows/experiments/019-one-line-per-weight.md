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

## Result

**Merge**, as a simplification: score 4.904 to 4.991, x1.017, better in 5 of 5 rounds. 16 lines added, 28 deleted.

| | llama.cpp | Before | 019 |
|---|---|---|---|
| Decode, tokens per second | 64.2 | 224.1 | **227.8** |
| Prefill, tokens per second | 1,718 | 2,041 | 2,050 |
| Memory, GB | 5.131 | 2.838 | 2.838 |

**The prediction was right, because I measured it first.** From the instructions alone I would have hoped for more: 974 became 848, 13% fewer, and that gave 1.7%. A core mostly waits for weights. Fewer instructions only help in the moments when it doesn't.

**What didn't help on top:**

| Tried in the lab | Decode |
|---|---|
| Unpacking with multiply instructions instead of shifts, alone | -1.0% |
| No divisions when walking through the matrix, alone | -0.1% |
| Both, together with scaling once: 786 instructions | +2.3 to 2.4%, but longer and harder to read |
| Warps take the next piece when they are free (A16) | -8% |
| Asking for the next weights while calculating with these | -9% |

The last two were meant to shorten the waiting, and both made every matrix slower. Handing out pieces on demand breaks the order in which warps read, and then fewer reads find their data already on the way. That is my explanation, not something I measured.

**A correction to 017.** I wrote there that fetching the next operation's description early gives almost nothing on top of the faster sums. That's wrong: taking it out of today's engine costs 1.6%.
