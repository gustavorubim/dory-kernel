# 023: one line for a weight

**Idea:** Windows 019, brought over · **Branch:** `exp/023-one-line-per-weight` · **Date:** 2026-12-29

## Before coding

**On Windows** the 4-bit weights were unpacked with fewer instructions, and each weight was multiplied by its scale once, instead of every sum. That gave x1.017 and shorter code.

**Is unpacking a limit on the Mac?** In a profile of passes that check four words, the 4-bit matrices take longer than reading them should:

| Matrix | Calls per pass | Takes | At 100 GB/s |
|---|---|---|---|
| 9216 x 3072 | 32 | 223 µs | 159 µs |
| 12288 x 3072 | 20 | 289 µs | 212 µs |
| 3072 x 3072 | 33 | 84 µs | 53 µs |
| *For comparison, 8-bit: 12288 x 3072* | 10 | 409 µs | 389 µs |

So for four words about 4.6 of 44 ms go into arithmetic that the memory doesn't hide. For one word there is much less of that.

**The idea:** today every weight is looked up in a table of 16 numbers, which is a read from memory for each of them. But the four bits of a weight (sign, two of exponent, one of mantissa) are laid out like the top of a half-precision number, only with a narrower exponent. If they are put in the right place of a half, the hardware reads the correct value divided by 2^14, including 0 and 0.5, which are "denormal" in both formats. Getting them there takes a shift up, so that the sign is the top bit, a shift down by 3, which copies the sign into the gap, and one mask. The same for all four weights of a group.

**Prediction:** if this removes a third of the excess, a pass of four words takes 1.5 ms less (3.5%), one of two words perhaps 1% less, and one of one word nothing. Two thirds of the passes check four words. **Decode x1.025, prefill x1.01, score +2.7%.** Too little for the bar of +5.3%, unless the code also gets shorter.

## Measured before judging

Passes that check exactly this many right words, versions in turns, median of 6:

| | 1 word | 2 words | 4 words |
|---|---|---|---|
| Main | 36.0 ms | 38.6 ms | 47.0 ms |
| 4-bit weights with shifts, in the row kernels | x0.996 | x0.995 | **x0.948** |
| The same, and scaling each block's sum instead of each weight | x0.996 | x0.998 | x0.948 |
| Shifts everywhere (4 and 8 bits, by row and by column) | x1.002 | x0.992 | x0.959 |

The 1% between the second and the last row is within the noise: reverting the new parts one by one changed nothing I could measure. So I keep the last version, because it is the shortest: one line per format, no table, 17 lines added and 27 deleted.

In 002 I had tried shifts for one word, and they were no faster. That is still so. A pass of one word waits for memory, and only with four words does arithmetic become the limit.

## Result

**Verdict:** merge, attempt 1, as a simplification · **Score ratio x1.023**, won 4 of 5 rounds, 17 lines added and 27 deleted · decode 51.11 → 52.54 tok/s (x1.028), prefill 214.8 → 216.4, memory unchanged, answers identical (KL 8e-8)

## Why

Predicted x1.025 for decoding, measured x1.028. Four-word passes got 4 to 5% faster instead of 3.5%, and the others hardly at all. Windows got x1.017 from the same idea.

The table looked cheap in the code: one index per weight. But each lookup is a read from memory, with its own address to work out, and a pass over four words has little time to hide it. Two shifts and a mask do four weights at once.

## Lesson

Know what each kernel waits for before making it faster. The same change was worth nothing in 002, where one word at a time waited for memory. It's worth 5% now that most passes check four words and wait for arithmetic. An idea that failed can be right later, when something else has moved the limit.

**Sources:** [Windows 019](../../windows/experiments/019-one-line-per-weight.md). Metal's `half` keeps denormal numbers, which the values 0.5 (4 bits) and those below 2^-6 (8 bits) rely on. The judge's comparison with the golden logits confirms it.
