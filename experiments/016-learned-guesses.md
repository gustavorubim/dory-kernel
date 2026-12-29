# 016: guess from what the model is thinking

**Idea:** A7, second step · **Branch:** `exp/016-learned-guesses` · **Date:** 2026-12-29

## Before judging

**Hypothesis:** the table of 014 only sees the last two words. The model's last hidden state, 3,072 numbers, sums up the whole text and is already in memory after every pass. A tiny network that reads it should guess better than any table. And since 015, one guess adds only 1.9 ms to a pass of 35 ms, so even a guess that is right one time in ten pays.

**The change:** `guesser.h` replaces the table.

    a = V h + E[last word]     z = a + d max(a, 0)     odds = softmax(U z)     then a = A z + E[guess], and again

- It runs on the CPU between passes and gives three guesses, each with its chance of being right.
- The engine then checks as many guesses as should gain the most time, using the measured cost of a pass: 35, 36.9, 43.1 and 44.1 ms with 0 to 3 guesses. If the text offers something to copy (010), that competes on the same terms.
- Every guess is still checked, so the output cannot change.

**Training:** `train_guesser.py`, NumPy only, slopes worked out by hand and compared with numerical ones. It learns from 215,040 words of the model's own answers to the 660 prompts in `guess_prompts.txt`. I compared those with every prompt and answer of the benchmark, the holdout and the quality set. They share only the chat template, openings such as "Summarise the", and the model's stock phrases ("Thinking Process: 1. **Analyze the Request:**").

**How often the first guess is right, at every position:**

| | Answers left out of training | Benchmark | Holdout |
|---|---|---|---|
| Table of 014 | | 21% | 14% |
| Best linear map from the hidden state | 36% | 37% | 29% |
| This network (256 numbers wide) | 42% | 37 to 38% | 28 to 29% |

**What I tried** (simulated decode speed against main, benchmark / holdout). Four prompts each, so differences of 1 to 2% are noise:

| Variant | Benchmark | Holdout |
|---|---|---|
| Linear map squeezed to 256 / 1,024 numbers | x1.00 / x1.08 | x1.05 / x1.10 |
| Network, random start | x1.06 | x1.04 |
| Network, started from the model's own word vectors | x1.11 | x1.10 |
| Same, with 47% more text | x1.10 | x1.11 |
| 512 numbers wide | x1.10 | x1.11 |
| With the word before last as extra input | no change, dropped | |

The benchmark was in view while I compared these, but the choices rest on the answers left out of training.

**Measured on the engine:** identical text on all 8 prompts. Decode x1.103 on the benchmark, x1.058 on the holdout. A guess costs 0.27 ms, or 0.7% of a pass.

**Prediction:** decode x1.10, prefill x1.00, memory +9 MB (0.3%), so about +10% score.

**Costs:** an 8.6 MB file of numbers in the repository, and pass times measured on this machine written into the code.

## Result

**Verdict:** merge · +6.9% score, won 5 of 5 rounds (on battery) · decode 42.3 → 45.2 tok/s, prefill unchanged, memory +10 MB, answers identical

**Was the prediction right?** Too high: x1.10 predicted, x1.070 measured for decode. The judge asks for 96 tokens per answer, and I had simulated and measured with 128. Repeating my own test with both lengths settles it:

| Tokens per answer | All | chat | code | math | long |
|---|---|---|---|---|---|
| 96 (as the judge) | x1.074 | x1.03 | x1.06 | x1.13 | x1.08 |
| 128 | x1.104 | x1.03 | x1.14 | x1.12 | x1.15 |

The model opens its answers with stock phrases, and the table of 014 already guessed those. The network pulls ahead once the real content starts, so longer answers gain more than the official number says.

**Learned:**
- The best input for a guesser was already lying in memory. The model's last hidden state knows far more about the next words than the last two words do: 37% right instead of 21%.
- Begin from what the model knows. Starting the network from the model's own word vectors was worth more than any other choice. From random numbers it lost over half of its gain on the holdout.
- Give every guess a price. Because each guess comes with its chance of being right, the engine can weigh it against the milliseconds it costs, and choose not to guess.
- Measure with the judge's settings. I wrote that down in 008 and still used the wrong answer length here.
- Time code where it really runs. A separate test program said a guess costs 1.75 ms. It slept between calls, so the processor had slowed down. In the engine it is 0.27 ms.
