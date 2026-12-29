# 018: let the guesser look inside the model

**Idea:** A7, third step · **Branch:** `exp/018-deeper-guesses` · **Date:** 2026-12-29

## Before judging

**Hypothesis:** the guesser of 016 reads the final hidden state. That state is made for one thing, naming the next word, and may have dropped what the model already knows about the words after it. States from earlier layers should still have it.

**Measured first**, how often a linear map from the state (plus the last word) finds the word after next, 76,570 examples:

| State read | Left out of training | Benchmark | Holdout |
|---|---|---|---|
| Final (as now) | 35.2% | 35.5% | 30.0% |
| After loop 1 of 2 | 28.2% | 27.6% | 21.8% |
| After loop 2 | 34.8% | 35.0% | 28.4% |
| After layer 44 of 52 | **36.3%** | **37.6%** | **32.9%** |
| Final + after loop 2 | 38.4% | 41.6% | 29.2% |

Layer 44 alone beats the final state.

**The network**, trained on the same 92,480 words each time, simulated against the table of 014 at the judge's 96 words per answer:

| Reads | Right, left out of training | Decode, benchmark | Decode, holdout |
|---|---|---|---|
| Final state (016) | 37.1% | x1.039 | x1.061 |
| + after loop 2 | 40.1% | x1.078 | x1.102 |
| + after layer 44 | 39.6% | x1.098 | x1.119 |

**The change:** two small GPU copies per pass keep these states, and the network's first matrix becomes three times as wide. It is also trained on more text.

**Prediction:** decode x1.055 over main, less 0.4% for the wider matrix on the CPU, prefill unchanged, memory +2 MB. About +5%, so right at the bar of +5.3%. More training text may add 1%.

**Measured before judging, with the final network** (271,040 words of text): the text is identical everywhere, but the gain is smaller than predicted.

| Prompts | Decode against main |
|---|---|
| 4 benchmark prompts | x1.046 |
| 4 holdout prompts | x1.019 |
| 40 fresh prompts, seen by neither guesser | **x1.022** (1.84 words per pass, was 1.80) |

The fresh prompts are the largest sample, so about 2% is the real size of this idea.

## Result

**Attempt 1: rejected at +4.1%, needed +5.3%.** It won 5 of 5 rounds: decode 45.28 → 47.08 tok/s, memory +2 MB.

**Was the prediction right?** Too high. Decode x1.040 instead of x1.055, and only about x1.02 on fresh prompts.

**Why:** I compared one depth with three depths on 77,000 words of text, where three won by 5.5%. The guesser already in the engine had learned from 212,000 words. On this one task, more text and more inputs teach the network much the same things, so the lead shrank to about 2% once both had plenty.

**Learned:**
- **Compare against what is really in the engine.** A comparison where both sides are handicapped the same way still is not the comparison that counts.
- **Four prompts are a small sample.** The gain was x1.046 on the benchmark, x1.019 on the holdout, x1.022 on 40 fresh prompts. The benchmark was the lucky one.
- **The state gets less useful for the word after next near the end of the model.** A linear map finds more from layer 44 of 52 than from the final state.
- Learning from the model's full odds instead of its chosen word made no clear difference.

The idea is sound and could return together with cheaper passes for three and four tokens.

## Second attempt

**Changed:** the same network, better taught.

- **It learns from the model's odds**, not only from the word the model chose. If the model found two words almost equally good, the network now hears about both.
- **More, and more varied, text:** 1,988 answers instead of 835. More on this below.

Tested on 270 answers it had not learned from, at the first 95 words of each. All rows learned from the same 212,000 words:

| Training | First guess right | First two | Right guesses per word |
|---|---|---|---|
| Guesser on main (final state only) | 57.5% (on 95 of the answers) | | |
| Three depths | 58.9% | 31.6% | 1.064 |
| **+ learning from the odds** | **59.6%** | **32.2%** | **1.080** |
| + a random fifth of the input hidden each time | 58.1% | 30.0% | 1.026 |
| + the odds, and 6 rounds instead of 4 | 60.1% | 32.2% | 1.082 |

At a third of the text, learning from the odds had made no clear difference. Again: test at the size that will be used.

**Then a surprise.** I counted passes with this network, trained on 1,375 one-line questions. On questions in my own style it was 5% better than main, on the benchmark's prompts 0%. So it had learned my style of asking. I checked with prompts of another kind: users' messages that the model made up itself, and tasks about documents and code that were on this Mac. How often the first guess is right:

| Prompts | Main | Attempt 1 | More one-line questions |
|---|---|---|---|
| One-line questions | 57% | | 60% |
| Varied users' messages | 37% | 41% | 41% |
| Documents | 35% | 38% | 37% |
| Code | 25% | 30% | 30% |

So I had been training on the easiest text there is. The remedy is to train on the hard kinds. Right guesses per word, on 40 varied answers that no network learned from:

| Learned from | Varied answers count | Right guesses per word |
|---|---|---|
| 510 old + 150 varied | the same | 0.796 |
| | 3 times as much | 0.833 |
| | 9 times as much | 0.852 |
| 510 old + 340 varied | 4 times as much | 0.952 |
| | **13 times as much** | **0.959** |
| 340 varied only | | 0.946 |

Twice as many varied answers gained about twice as much as the weights did, and the old answers are nearly worthless. The final network learned from 1,375 old and 613 varied answers, with the varied ones counting 12 times.

None of the new prompts shares more than the chat template with the benchmark, the holdout or the quality prompts (checked by looking for runs of 8 equal tokens).

**Counted before judging** (passes, which do not depend on heat, times what each kind of pass costs):

| Prompts | Main | This network | Change |
|---|---|---|---|
| Benchmark (4) | 47.6 tok/s | 53.0 | +11% |
| Holdout (4) | 39.8 | 38.6 | **-3%** |
| Varied messages (16) | 46.7 | 53.1 | +14% |
| Varied documents (17) | 43.0 | 57.1 | +33% |
| Varied code tasks (7) | 44.6 | 57.7 | +30% |

The 40 varied prompts were kept out of the training. Still, those numbers flatter: the tasks are worded like the ones it learned from, and some documents may come from the same manual. The holdout is four prompts, too few to prove anything, but there it is slower. I did not go looking for a version that does better on it, because then it would no longer be a holdout.

**Prediction:** +8 to +11%, going by the pass counts.

**Result: merge, +10.6%, 5 of 5 rounds.** Generation went from 46.7 to 51.7 tok/s, prompt reading and memory stayed the same, and the text is identical. Score 4.92.

**Was the prediction right?** Yes: +8 to +11% predicted, +10.6% measured. Counting passes is a reliable way to compare guessers. It needs no cool machine and has no noise.

**Why the second attempt worked and the first did not:** the engine is the same in both. Only the training text changed. Attempt 1 learned from one-line questions, whose answers are the easiest to continue, so it practised what it could already do.

**What it did not do:** on the four holdout prompts it is about 3% slower than before, by the pass counts. The gain depends on what you ask. Text that looks like the training tasks gains most.

**Learned:**
- **Look at where the guesser fails, not at its average.** 57% on my own questions hid 25% on code.
- **More of the same text did nothing; other text did a lot.** 540 extra one-line questions gave 0% on the benchmark, 613 varied prompts gave 11%.
- **If you write both the training and the test questions, the test tells you little.** I only saw the problem after testing on text of another kind.
- **A bigger gain than most kernels gave.** At this point the engine is quick at checking guesses, so better guesses are worth more than faster arithmetic.

## Correction, after the merge

The verdict stands, but I checked where the gain comes from, and the numbers above flatter it.

**1. One prompt gives two thirds of it.** Estimated from the pass counts:

| Benchmark prompt | Faster by | Share of the time saved |
|---|---|---|
| Long (summarise a document) | 34% | 67% |
| Chat | 6% | 19% |
| Code | 10% | 15% |
| Math | 0% | 0% |
| **Without the long prompt** | **4.9%** | |

The new training tasks include "Summarize this text in three bullet points" about other documents. The model starts such answers in its own fixed way, and the guesser learned that: a third of the 8-word runs in the long prompt's answer also occur in training answers. No text from the benchmark was used, and the skill is a real one, but the benchmark happens to contain a task that I trained for.

**2. The "unseen" prompts were not all unseen.** Three of the 16 messages share 38 to 59% of their text with a training prompt, because the model repeats itself when it makes up messages. All 17 document answers share phrases with training answers. On the 13 clean prompts the estimate is 46.0 to 50.9 tok/s, **+10.6%**, instead of the +14 to +33% in the table.

**What to believe:** about +10% on everyday messages and more on summaries, but nothing on math, and about -3% on the four holdout prompts.

**Learned:**
- **Keep the test set apart by content, not by number.** Leaving out the last 40 prompts is not enough if the same generator made them all.
- **Split a gain by prompt before believing it.** An average over four prompts can be one prompt.
