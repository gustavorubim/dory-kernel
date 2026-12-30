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
