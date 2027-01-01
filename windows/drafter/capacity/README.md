# A better drafter: attention, more text, more size

31 December 2026, afternoon. The drafter's three guesses take 0.17 ms of a pass of 9.9 ms, so a drafter that guesses better may cost much more than today's. This study asks what makes it guess better: a cheaper attention whose savings buy something else (the owner's idea), more text, or more numbers.

The trainer stays in C++/CUDA. A drafter counts as better only if **both** engines get faster with it: the C++ one and the assembly one.

## Predictions, written before the long runs

The plan changed at 16:09, before any of these runs started: averaging finished drafters gave a better start (see below), so the long runs begin there, with the two settings that helped on both seeds in the [coupled climb](../coupled/README.md): 80% of the loss is total variation, and no input is dropped.

| Run | Change | Prediction |
|---|---|---|
| `more_text` | Today's shape, 10,000 steps at seven guesses from `soup_top`, on 7,803 new questions by real people as well (36% more text) | +3 to +4% tokens per second over today's drafter, most of it on real people's questions. `soup_top` alone gives +2.0% |
| `deep4` | The same with four layers. The two new ones start as doing nothing | +1.5% words over `more_text`, but the layers cost 0.15 ms, which is 1.5% of a pass: no gain in speed |
| `size_1x` | 31 million numbers, 4,000 steps from nothing on all text | The base of the ladder |
| `size_2x` | 72 million: 1,024 wide, 2 layers | +1.5% words. It needs +5.3% to pay for itself |
| `size_3x` | 97 million: 1,024 wide, 4 layers | +2.5% words. It needs +10.8% |
| `size_5x` | 154 million: 1,536 wide, 3 layers | +3% words. It needs +18.4% |

## Which attention?

Two published ways to make attention cheaper. **GQA** ([Ainslie and others, 2023](https://arxiv.org/abs/2305.13245)) lets several heads share one key and value. **MLA**, from [DeepSeek-V2](https://arxiv.org/abs/2405.04434), stores one short summary of each word and makes every head's keys and values from it. Each run: 6,000 steps from nothing, the same texts, words and seed. The score is words per pass, minus the drafter's time and memory.

![Training curves and scores of five attentions](plots/attention.png)

| Run | Words per pass | Loss | Share of a pass | Score |
|---|---:|---:|---:|---:|
| Today: 8 heads, each with its own keys | 2.156 | 1.776 | 3.08% | 1.840 |
| GQA, 2 keys for 8 heads | 2.140 | 1.826 | 2.47% | 1.838 (−0.1%) |
| MLA, 128 numbers per word, shared by the layers | 2.101 | 1.910 | 2.37% | 1.808 (−1.7%) |
| MLA, 256 numbers per word, 16 heads | 2.140 | 1.825 | 2.78% | 1.832 (−0.4%) |
| **GQA, and a third layer from what it saves** | **2.164** | **1.762** | 3.08% | **1.847 (+0.4%)** |

Cheaper attention alone makes the drafter worse, and it saves little, because all the drafting takes 3% of a pass. Spending the saving on a third layer gives the only version that beats today's. The gain is smaller than the 0.5% that luck can give.

## What did not help, in simulation

The seven-guess recordings of today's drafter say how each rule would have done with the engine's measured times.

- **Knowing in advance how many guesses are right** would give +12.3%. That is the most any better rule could bring.
- **A learned estimate** ([SpecDec++](https://arxiv.org/abs/2405.19715) does it with a small network, `surer.py` with a logistic model that also sees the earlier guesses and the last passes) is a little better than today's table for the first five guesses and a little worse for the last two. The engine would still get 0.4 to 1.0% slower with it.
- **Kernels for 5, 6 and 7 tokens** would give +0.4 to +0.8%, because a pass over eight tokens is only used 18% of the time.

## Averaging finished drafters

Networks that were tuned from the same start usually lie in one valley, and the middle of a valley is lower than its sides. [Model soups](https://arxiv.org/abs/2203.05482) (Wortsman and others, 2022) average their weights. The coupled climb left about 40 such networks: the same start, but other seeds, losses or lengths. An average costs no training, and the engine does the same work. Estimated tokens per second on 458 test texts, with the engine's measured times:

| Drafter | Tokens per second | Gain | Words per pass |
|---|---:|---:|---:|
| Deployed: `seven_all` | 260.0 | | 2.605 |
| Best single network, `third_epoch` seed 2 | 264.6 | +1.76% | 2.662 |
| **Average of 6**: `third_epoch`, `tv80` and `clean_input`, two seeds each | **265.3** | **+2.03%** | **2.670** |
| Average of the four longest trainings | 264.3 | +1.65% | 2.659 |
| Average of 4, 8, 9 and 14 networks | 265.0, 264.6, 265.0, 264.4 | +1.7 to +1.9% | 2.659 to 2.668 |
| 15% and 35% beyond the average of 6, away from the start ([ExPO](https://arxiv.org/abs/2404.16792)) | 265.2, 265.1 | +2.0% | 2.668, 2.667 |

The average of 6 gains 0.5% over the mean of its six parts (+1.50%), and the average of the four longest 0.3% over theirs (+1.37%). Which parts matters little, and going further than the average brings nothing. I chose the mix on the same texts that score it, so expect a little less than +2.03% elsewhere. On 48 other questions both engines wrote the same texts as before with 1.4% (invented) and 2.0% (real people) more words per pass.

## More text

`more_text` keeps today's shape and starts from the average of six. It reads 9.6 million tokens instead of 7.1, for 10,000 steps or 22 minutes. The new part is Dory's answers to 7,803 questions by real people that no earlier network saw.

| Tokens per second, estimated | All | Dory's old questions | Invented | Real people |
|---|---:|---:|---:|---:|
| Deployed: `seven_all` | 260.0 | 274.8 | 269.9 | 235.3 |
| `soup_top`, its start | 265.3 (+2.0%) | 281.1 | 275.5 | 239.3 |
| **`more_text`** | **269.5 (+3.7%)** | 284.5 | 280.2 | 243.8 |

I had predicted +3 to +4%, and most of it on real people's questions. The first part is right. The second is not: the gain is 3.5, 3.8 and 3.6%, the same for all three kinds. More text by real people also helped where the questions are invented.

![Training curves and estimated speed of the long runs](plots/more_text.png)

**In the engines.** All 48 texts are the same in every version. 128 words each, median of three rounds:

| Tokens per second | Invented questions | Real people's questions |
|---|---:|---:|
| C++ 057, `seven_all` | 245.2 | 255.0 |
| **C++ with 059's kernels, `more_text`** | **257.6 (+5.1%)** | **268.0 (+5.1%)** |
| Assembly D029, `seven_all` | 249.3 | 259.5 |
| **Assembly D029, `more_text`** | **258.2 (+3.6%)** | **268.5 (+3.5%)** |

So it passes the owner's rule: both engines are faster with it. The Windows judge saw nothing of that, because its four questions take exactly 123 passes with both drafters ([060](../../experiments/060-more-text.md)). It reached `main` with [061](../../experiments/061-last-round.md).

## Once more, with 9% more text

Dory answered another 2,806 questions by real people, and `more_text` went through all texts once more: 10,000 steps with the learning rate starting high again ([warm restarts](https://arxiv.org/abs/1608.03983)). Same shape and same work in the engine.

| Tokens per second, estimated | All | Dory's old questions | Invented | Real people |
|---|---:|---:|---:|---:|
| `more_text` | 269.5 (+3.7%) | 284.5 | 280.2 | 243.8 |
| **`again`** | **271.1 (+4.3%)** | 284.7 | 282.7 | 246.0 |
| Average of the two | 271.1 (+4.3%) | 285.2 | 282.4 | 245.7 |

In the engines, 48 questions of 128 words, two rounds, all texts the same:

| Tokens per second | Invented questions | Real people's questions |
|---|---:|---:|
| C++ 061, `more_text` | 257.8 | 267.8 |
| **C++ 062, `again`** | **260.9 (+1.2%)** | **272.2 (+1.6%)** |
| Assembly with 062's prompt kernels, `more_text` | 257.9 | 268.1 |
| **Assembly with 062's prompt kernels, `again`** | **261.1 (+1.2%)** | **272.6 (+1.7%)** |

Averaging helped when it joined six networks that had gone different ways. These two are one training run after another, and their average is no better than the later one. The judge rejected [062](../../experiments/062-whole-lines.md) at +0.5%, because its four questions took the same time again.

## And again, with 8% more text

`again2` starts from `again`, with 808,000 more tokens of answers to questions by real people, and trained another 10,000 steps.

| Tokens per second, estimated | All | Dory's old questions | Invented | Real people |
|---|---:|---:|---:|---:|
| `again` | 271.1 (+4.3%) | 284.7 | 282.7 | 246.0 |
| **`again2`** | **273.5 (+5.2%)** | 286.9 | 285.9 | 247.6 |

In the engines, 48 questions of 128 words, two rounds, all texts the same:

| Tokens per second | Invented questions | Real people's questions |
|---|---:|---:|
| C++ 061, `more_text` | 258.2 | 268.2 |
| **C++ 063, `again2`** | **262.5 (+1.7%)** | **274.6 (+2.4%)** |
| **Assembly with 063's prompt kernels, `again2`** | **262.7 (+1.8%)** | **274.7 (+2.4%)** |

The judge measured 316.8 tokens per second with it, 1.8% more than `main`, and rejected [063](../../experiments/063-column-ranges.md) at +2.3% in all. This step gained more (+0.9%) than the one before (+0.6%), with less new text, so the drafter hasn't had enough yet.

## More layers

`deep4` had the same start, the same texts and as many steps, with four layers instead of two.

| | Words per pass | Tokens per second, estimated |
|---|---:|---:|
| `more_text`, 2 layers | 2.719 | **269.5 (+3.7%)** |
| `deep4`, 4 layers | 2.730 (+0.4%) | 266.6 (+2.6%) |

I had predicted +1.5% words. Twice the depth gave 0.4%, and the layers cost 1.3% of the engine's speed. A network that starts from a finished smaller one may also need more than 10,000 steps to use its new layers.

## Two to five times as many numbers

The owner asked for this ladder: 4,000 steps from nothing, three guesses, the same texts, words and seed. Training was tuned on the smallest one and is the same for all.

![Training curves of four sizes, and what each must gain](plots/size.png)

| Numbers in the network | Shape | Words per pass | Loss | Share of a pass | Minutes of training |
|---|---|---:|---:|---:|---:|
| 31 million, today's | 512 wide, 2 layers | 2.051 | 2.025 | 3.1% | 5.3 |
| 72 million, 2.3× | 1,024 wide, 2 layers | 2.037 | 1.985 | 8.3% | 12.3 |
| 97 million, 3.1× | 1,024 wide, 4 layers | 2.038 | 1.986 | 14.0% | 20.6, with pauses |
| 154 million, 5× | 1,536 wide, 3 layers | 1.789 | 2.556 | 21.4% | 19.3 |

The table counts words on the texts that were only used for reporting. On the texts of the training curve, two and three times as large guess 0.3 and 0.4% more words. Either way they are far from the 5.3 and 10.8% that would pay for their time. I had predicted +1.5, +2.5 and +3% words.

**What this doesn't show.** The larger networks were still behind at 2,000 steps and level at 3,000, so they learn more slowly and might win with much longer training. The largest one got worse in its first 1,000 steps: the learning rate that suits 512 numbers is probably too high for 1,536. Four times as large was not run. What speaks against hoping for more: `deep4` had 10,000 steps, seven guesses and a finished start, and still gained only 0.4% words.

## The rule for guessing further

With a better drafter the engine might want to guess further more often. It doesn't: any limit from 0.45 to 0.55 gives 269.5 or 269.6 tokens per second (`limit.py`), and today's prices for wider passes are at their best (`prices.py`).

## Where it ended

![Tokens per second of both engines at the end of the day](plots/final.png)

What helped the drafter, in order: more text by real people, averaging networks that had gone different ways, training on. What didn't pay: a cheaper attention, more layers, more numbers, another rule for guessing further.

**Next:** more questions by real people, answered by Dory, and train on from `again2`. Each round of 2,800 questions takes 15 minutes to answer and 22 to train on, and brought +0.6 and +0.9%.
