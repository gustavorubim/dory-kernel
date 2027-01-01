# Windows drafter studies

The [capacity study](capacity/README.md) compares more data, wider networks, grouped-query attention and multi-head latent attention. The [agentic study](agentic/README.md) measures how many tokens survive verification on multi-turn tasks and includes the [optional cache launcher](agentic/trial.py). Use the bundled drafters or local study exports. The official engines keep their own defaults.

## Three proposals

For a worked example and the full pipeline, see [How Dory learns to draft tokens](../../docs/TRAINER.md).

The [original trainer chart](climb.html) follows the three-proposal study. The drafter guesses tokens and the full model verifies them in one pass. This report also covers the first seven-proposal trials. Its timings and references to unmerged work describe the 30 December 2026 study.

[Windows #025](../experiments/025-conditional-seven.md) later deployed the `seven_all` weights with conditional extension. The [seven-proposal study](coupled/README.md) has its own ledger and timing profiles. Only the [inference judge](../experiments/ledger.jsonl) decides whether a trained candidate replaces the deployed weights.

**Score** = words in the time of one plain pass × (memory of today's engine / memory with this drafter)^0.5.
- The words are counted by following whole passes through texts that the drafter never learned from. A pass that checks 0, 1, 2 or 3 guesses takes 1, 1.09, 1.12 or 1.15 plain passes, as measured in the engine, plus the drafter's own time. That was measured in the engine's profile at 11:35 on 30 December: a layer takes 0.92% of a plain pass for its three guesses, and everything else 1.23%. Before, the score only counted the bytes, which made layers look too cheap. All earlier tries were scored again (`climb.py again`), and no verdict changed. The ledger keeps the old numbers.
- Three kinds of texts count the same: answers to my own questions, to questions that the model invented, and to an **exam** of 440 questions by real people. No text of the exam is ever learned from.
- Half of the test texts decide. The other half is only looked at for reports, because a climb slowly fits itself to the texts that decide.

- Drafters that guess all words at once (DFlash, DSpark, diffusion) run each layer once per pass, or once per round for diffusion, instead of once per guess. The score counts that since 11:58 on 30 December, before the first of them was tried. It's an estimate from the measured cost of a layer, because the engine has no kernels for them.

**The diffusion study** (from 12:20 on 30 December, on the owner's request) asks whether guessing a block at once beats guessing word by word. All designs see the same hidden states, texts, steps and number of layers as the champion:

| Design | How it guesses three words |
|---|---|
| ours | one after the other; each guess knows the one before |
| DFlash | all at once, one step |
| diffusion (Mask-Predict) | all at once, then again in further rounds with the sure words filled in |
| DSpark | all at once, then a table corrects each guess by the word before |

In the last three, the words of a block look at each other in every layer (`--among 1`).

Results (12,000 steps each, one run each; the score of our design is 1.947):

| Design | Words per pass | Drafting, in % of a pass | Score |
|---|---|---|---|
| **ours, 2 layers** | **2.28** | 3.1 | |
| DSpark, 4 layers | 2.23 | 3.1 | -3.0% |
| DSpark, 2 layers | 2.17 | 2.3 | -4.3% |
| diffusion, 4 layers | 2.15 | 3.9 | -5.7% |
| DSpark, 2 layers, the loss of its paper | 2.11 | 2.3 | -6.2% |
| DFlash, 2 layers | 2.08 | 1.3 | -6.4% |
| diffusion, 2 layers | 2.06 | 2.4 | -7.8% |

- The first guess is nearly as good in all of them. The later ones decide: in our design a guess knows everything about the guesses before it, in DSpark only the last word, in DFlash nothing.
- More rounds don't help diffusion (`rounds_of_diffusion.py`): 2.03 words per pass with one round, 2.07 with two, 2.09 with three rounds strictly from left to right, and each round costs 1.1% of a pass.
- **Blocks of seven words** (`seven.py`): both designs trained for 4,000 more steps on seven words, scored with 1.51 plain passes for a pass over five to eight words. That is the fastest unmerged version of the engine, timed in its profile; today's engine takes 4.3. Up to seven words instead of three bring our design +4.0% (+3.6% on the texts for reports) and DSpark +2.5%.
- So guessing at once doesn't pay here. Drafting takes only 3% of a pass, so there is little time to save, and longer blocks help our design more.

**The size** of our own design, 12,000 steps each, score of the champion 1.947:

| | Loss on unseen texts | Words per pass | Drafting, in % of a pass | Score |
|---|---|---|---|---|
| **2 layers, 512 wide, hidden layer of 2,048** | 1.525 | 2.28 | 3.1 | |
| 3 layers (two runs) | 1.481 | 2.30 | 4.0 | +0.0% |
| 768 wide | 1.505 | 2.28 | 5.4 | -2.0% |
| hidden layer of 8,192 | 1.486 | 2.29 | 5.6 | -1.4% |

All larger networks learn a little more, and none guesses enough more words to pay for its time. So the size is right for this large model, whose passes are short.

**The final network** (`all_data`): the champion's design, trained for 15,000 steps on 20,326 texts, 4,495 of them new answers to questions of real people. Score 1.978, +1.6%, 2.32 words per pass. Most of the gain comes from the exam: +3.4% words per pass, against +0.7% on my own questions and +1.5% on invented ones. In a test copy of the engine (the judge's questions with `engine/on_judge.py`, the others with `engine/versus.py`):

| Tokens per second | llama.cpp | Engine now | With this drafter |
|---|---|---|---|
| the judge's 4 questions | 64 | 241 | **262** (+8.6%) |
| 24 questions by real people | 65 | 207 | **245** (+18.4%) |
| 24 invented by the model | 66 | 226 | **239** (+5.8%) |

- All 52 texts are the same in both engines of ours. Of the 48 that aren't the judge's, 33 are the same in llama.cpp.
- The drafter's score had promised more for the judge's questions: +13.9%, about 275 tokens per second. The gain differs a lot by text: 16% on the judge's chat question, 11% on code, 5% on maths and 2% on the long text.
- With 4,000 more steps on seven words (`seven_all`), its score with blocks of up to seven is 3.9% higher than with three (3.4% on the texts for reports). That needs the engine's faster pass over eight words, which isn't merged. `engine/same.py` finds the same best words with it, and scores that differ by at most 0.0007.
- A blemish of the exam: 6 of the 4,500 questions in `real0` are about the same passage as a question of the exam. Five such questions were taken out of `real1` before the model answered them.

**Rules**
1. Write down why it should help and how much, in `queue.json`, before it runs.
2. One change at a time, on top of the champion.
3. It is merged if the gain is at least 0.5% and at least 1.65 standard deviations of luck. Luck is measured in two ways: other random numbers in training (`climb.py noise`) and other test texts (drawn 500 times).
4. An optimiser has another goal: the same loss with fewer steps. It is merged if it reaches the champion's loss on unseen texts with at least 10% fewer steps and no more minutes, while the score stays (at most 0.25% lower, in two runs each). Loss is only compared between runs with the same data and network. (Added at 10:40 on 30 December, on the owner's request, after 7 tries. It holds from then on, and earlier verdicts stay.)
5. A close call runs once more for both sides with other random numbers.
6. Nothing in `ledger.jsonl` is ever changed or deleted.
7. No question shares 12 tokens in a row with the benchmark.
8. Only methods that are published, and ablations of their sizes and settings. Each try names its source.
9. All code is our own: the matrix product, the gradients and the optimisers.

**Files**: `src/train.cu` trains, `climb.py` judges, `report.py` draws the page, `pipeline.py` builds and collects, `queue.json` holds the tries.

## How to run it

The page is [climb.html](climb.html), the results are in `ledger.jsonl`, and the training curves of every run are in `runs/`. To draw the page again: `uv run --with numpy python report.py climb.html`.

Texts, hidden states and trained weights are too large for git (about 100 GB), so they are made again in `build/`:

1. **Questions.** `data/more_prompts.py` makes simple questions of our own. `data/make_real.py` takes questions by real people from four public sets (OpenAssistant 2, Dolly, GSM8K and MBPP). Only their questions are used. It also sets 440 of them apart as the exam.
2. **Answers.** `data/collect.sh` lets the large model answer them, 64 at a time, and keeps its hidden states. That needs a copy of the engine as of experiment 014 (commit 4dd2e65) with `data/collect.patch` applied.
3. **Contamination.** `clean.py` checks that no question shares 12 tokens in a row with the benchmark.
4. **Words.** `pipeline.py words` lists the words that the model uses, and shrinks its own embedding as a starting point.
5. **The climb.** `climb.py run queue.json` trains and judges the tries that have no result yet.
6. **Into the engine.** `export.py` writes the network as 8-bit numbers. `engine/make_deep.py` changes the engine for a network of several layers, `engine/same.py` checks that its scores stay the same, and `engine/versus.py` compares two engines on speed, words per pass and text.

`publish.sh` copies all of this here from `build/train/arena`, where the climb runs.
