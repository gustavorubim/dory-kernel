# 020: inputs within reach

**Idea:** B5 · **Branch:** `win/020-inputs-within-reach` · **Date:** 2026-12-29

## Before coding

**Where it came from.** I wanted to know why a pass over 8 words costs 1.73 times a pass over one, and tried versions that leave something out on purpose:

| A pass over 8 words | Million cycles |
|---|---|
| As it is | 35.5 |
| Without reading the inputs | 28.9 |
| Inputs always in the core's cache (always the same few) | 35.5 |
| Inputs from the core's shared memory | 30.2 |

So the inputs do come from the cache (L1), and still it takes too long. **A core can only start a limited number of loads.** Shared memory is in the same place on the chip, but it's faster to read, because nothing has to be looked up first.

**The worst case is the step that skips zeros.** It takes a column of weights that matters and multiplies it by that column's input. For four words, that is four loads, and all 32 lanes load the same number. The weights that go with them are only 4 bytes per lane. So most loads are for inputs, and each waits its turn.

**This is not new.** I measured B5 in experiment 010: passes that check guesses got 1.4% cheaper, decode 0.6% faster, and I put it aside as too small. In the lab it now makes them 4.1% cheaper:

| A pass over 4 words | Million cycles |
|---|---|
| 019 | 23.32 |
| Inputs in shared memory, 2 columns at a time as before | 22.56 |
| The same, 6 columns at a time | 22.36 |

So most of it comes without working on more columns. I haven't checked why it gave so much less in 010. My guess is that this version loads the inputs of all four words at once.

**The change:** after a core has listed its columns, it collects their inputs in shared memory, all words of a column side by side. One load of 16 bytes then brings the inputs of four words. That also saves registers, so a warp can work on 6 columns at a time instead of 2.

**Prediction**, from the profile of a pass over four words:

| Skipping zeros, 3072 x 12288 | Cycles before | After |
|---|---|---|
| 1 word | 38,100 | 36,400 |
| 4 words | 94,400 | 62,900 |

There are 33 of these in a pass. A pass over four words takes 23.3 million cycles and saves about 0.95. A pass over one word saves 0.05 of 20.4. Three of four passes check guesses, so decode x1.035. Prefill and memory unchanged. **Score +3.5%.**
