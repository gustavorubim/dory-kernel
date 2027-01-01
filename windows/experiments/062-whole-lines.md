# 062: whole lines of weights ahead for prompts, and a drafter trained once more

**Idea:** C13 and F20 · **Branch:** `win/062-whole-lines` · **Date:** 2026-12-31

## Before the judge

**What I saw.** When a prompt's matrix is stored by row, a warp reads 32 or 64 bytes of each of its 16 rows per step, then the same of the next columns. Memory delivers 64 bytes at a time and is fastest if it can send more of the same row. So reading 128 in a row should be cheaper than coming back two or four times.

**The change:**

1. **Whole lines.** At the start of every 128 bytes, a warp asks the L2 cache for this line and the next one of each row. Only for matrices of more than 3,072 rows, or if all tokens fit in one job per row: otherwise most lines are in the L2 cache by now and asking again costs time.
2. **The drafter** read 2,806 more answers to questions by real people and went through all texts once more: 10,000 steps from the weights on `main`, with the learning rate starting high again ([warm restarts](https://arxiv.org/abs/1608.03983), Loshchilov and Hutter, 2016). Same shape, same work per guess.

**In the lab**, milliseconds to read a prompt, median of three:

| Tokens | 24 | 32 | 40 | 64 | 80 | 96 | 128 | 256 | 512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 061 | 26.0 | 26.6 | 31.3 | 33.5 | 44.2 | 46.1 | 53.0 | 96.6 | 193.7 |
| **Whole lines** | **22.3** | **22.9** | **30.4** | **32.5** | **41.2** | **42.9** | **52.4** | 96.9 | 194.0 |

**Writing**, 48 questions that the judge doesn't use, 128 words each, two rounds. All texts are the same in every version:

| Tokens per second | Invented questions | Real people's questions |
|---|---:|---:|
| C++ 061 | 257.8 | 267.8 |
| **C++ 062** | **260.9 (+1.2%)** | **272.2 (+1.6%)** |
| Assembly with 062's prompt kernels, 061's drafter | 257.9 | 268.1 |
| **Assembly, both from 062** | **261.1 (+1.2%)** | **272.6 (+1.7%)** |

So both engines get faster, which is the owner's rule for a drafter.

**Prediction:** decode ×1.014, prefill ×1.015, memory ×1. Score **+1.8%**, below the bar of +3.16%: a reject. The judge's four questions can show anything from −2.6 to +5.5% for a drafter that is 1.4% better: that is the middle 90% of 100,000 draws of four from my 48. I haven't looked at the judge's own questions with this drafter. The run is for the record, and to check that nothing changed in the output.

## Result

**Reject** at 647c743: score +0.5%, 5 of 5 rounds, needed +3.2%.

| Median | 061 | 062 |
|---|---:|---:|
| Decode tokens/s | 311.1 | 311.3 (+0.1%) |
| Prefill tokens/s | 2,390 | 2,425 (+1.5%) |
| Memory GB | 2.868 | 2.868 |
| Score | | 7.076 |

Mean KL 8.0e-8, top-1 100%, token gap 0: the same as 061.

**Was the prediction right?** For prompts exactly: +1.5%. 78% of the judge's prompt time goes to the one of 1,024 tokens, where whole lines gain nothing, so 15% at 24 tokens becomes 1.5% in all. For writing not: I expected +1.4%, and these four questions gave +0.1%. That is within the range that four questions can show.

## What I learned

- **Memory likes whole lines also when it isn't the limit.** The same bytes arrive, but in half or a quarter as many requests. It only helps where the lines wouldn't be in the L2 cache anyway.
- **More text still helps, but less each time.** 36% more text and the average of six brought +3.7%. Another 9% of text and 10,000 more steps brought +0.6% in simulation, and +1.2 to +1.7% in the two engines on 48 questions.
- **The Windows judge can't see a drafter that is 1 to 2% better.** Its four questions took the same time with the last two better drafters (060 and 062), while 48 other questions got about 3.5% (060's drafter alone, in the assembly engine) and 1.2 to 1.7% faster. Changing the judge is up to the owner.

**What to do with it:** the drafter and the whole lines are ready to go on top of the next change that clears the bar.
