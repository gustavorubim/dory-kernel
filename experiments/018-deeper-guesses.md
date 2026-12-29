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

