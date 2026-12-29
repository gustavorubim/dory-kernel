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
- **More varied text:** 1,375 prompts instead of 835, 368,000 words instead of 271,000.

Tested on 270 answers it had not learned from, at the first 95 words of each. All rows learned from the same 212,000 words:

| Training | First guess right | First two | Right guesses per word |
|---|---|---|---|
| Guesser on main (final state only) | 57.5% (on 95 of the answers) | | |
| Three depths | 58.9% | 31.6% | 1.064 |
| **+ learning from the odds** | **59.6%** | **32.2%** | **1.080** |
| + a random fifth of the input hidden each time | 58.1% | 30.0% | 1.026 |
| + the odds, and 6 rounds instead of 4 | 60.1% | 32.2% | 1.082 |

At a third of the text, learning from the odds had made no clear difference. Again: test at the size that will be used.

**Prediction:** attempt 1 gave +4.1%. Better teaching is worth 1 to 2% more, so +5 to +6%, around the bar.

