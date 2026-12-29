# 018: a drafter that remembers

**Idea:** F5 and part of F1 and F11 · **Branch:** `win/018-drafter-with-memory` · **Date:** 2026-12-29

## Before coding

**The drafter now:** from the state that the model leaves behind for the latest word, a small network guesses three words, one after the other. It knows nothing about earlier words, except what that state says about them.

**Hypothesis:** often the next word is somewhere in the text already: a name, a variable, the next step of a list. A layer of attention lets the drafter look that up. For each of the last 508 words it keeps a note of two times 512 numbers, a key and a value. Before each guess it asks a question, and gets the values of the keys that fit best.

**Chosen by training, not by taste.** I trained each kind of drafter for the same 3,000 steps on the same texts, all in our own trainer. Words per pass, if each pass checks three guesses, on texts that none of them has seen:

| Drafter | Words per pass |
|---|---|
| One word at a time, no attention (as now) | 2.203 |
| The same, twice as wide | 2.220 |
| [DFlash](https://arxiv.org/abs/2602.06036): all three at once, with attention | 2.089 |
| [DFlash 2](https://inco.ai/blog/dflash2/): the same, then a small step that knows the word before | 2.237 |
| [DSpark](https://arxiv.org/abs/2607.05147): the same with tables of its own, and a loss that rewards accepted words | 2.263 |
| DSpark with two layers | 2.284 |
| **One word at a time, with attention** | **2.326** |

Guessing all words at once loses because the second guess doesn't know the first. The small extra step repairs most of that, but not all. It's made for blocks of 8 or 16, where guessing one word at a time takes too long. With three guesses by a small network that isn't a problem: a guess takes 0.1% of a pass per matrix.

Then I trained the winner until it stopped improving, after 17,500 steps: **2.616 words per pass on unseen texts. The drafter that we have now gets 2.415.**

**The change:**

- For a prompt, the kernel makes the notes on all tokens at once: three steps that multiply the states with V, and one that adds the next word and makes keys and values.
- A guess now takes 6 steps instead of 3. The new ones ask the question, search the notes (each core takes a head and a part of the notes), and multiply what was found.
- The rest is the same: the output head, the choice of how many guesses to check, and copying from the text.

**Prediction:** on six prompts of my own the lab version writes 1.93 words per pass, where main writes 1.81, so +6.7%. The new steps take about 0.5% of a pass. Making notes takes about 1% of the time for a prompt, and they need 4 MB. Decode x1.06, prefill x0.99, memory x0.999. **Score +5.5%.**

## Attempt 1

**Reject:** score x1.021, and a merge needs x1.032. It was better in 5 of 5 rounds.

| | llama.cpp | Before (017) | 018 |
|---|---|---|---|
| Decode, tokens per second | 64.2 | 223.5 | 229.4 |
| Prefill, tokens per second | 1,718 | 2,036 | 1,989 |
| Memory, GB | 5.131 | 2.838 | 2.836 |

**Why less than predicted.** It depends on the prompts. Words per pass:

| Prompts | Before | 018 |
|---|---|---|
| 6 of my own, from the prediction | 1.81 | 1.93 |
| 24 of my own | 2.00 | 2.14 |
| Judge: chat | 1.49 | 1.53 |
| Judge: code | 2.89 | 2.65 |
| Judge: maths | 2.23 | 2.44 |
| Judge: long text | 2.31 | 2.31 |

On my 24 prompts it gains 6.8%. On the judge's four, two get better, one worse and one stays the same. The holdout prompts show the same mixed picture. My training texts answer questions that I wrote, and they are too alike. So the next training set has questions that the model invents itself, as in [Magpie](https://arxiv.org/abs/2406.08464), in many subjects and languages.

**Lesson:** a few prompts say little about a drafter. Six of them happened to agree with 24, but not with the four that count.

## Three more ideas from DSpark and DPara, tested before building them

**1. DSpark's loss.** It rewards the odds of accepted words directly. I trained the finished drafter further with it, in two variants: 2.651 and 2.656 words per pass on the test texts, against 2.661 before. No gain. The usual loss had already brought this small network to the same place.

**2. DSpark's confidence score.** A small extra output predicts whether a guess is right, and that decides how many to check. Now I use the odds of the guess itself, corrected by a table. How well both predict (lower is better):

| | Guess 1 | Guess 2 | Guess 3 |
|---|---|---|---|
| The odds and a table, as now | 0.3622 | 0.3297 | 0.3063 |
| Trained score that also sees the drafter's state | 0.3634 | 0.3287 | 0.3062 |

They are equal, and so is the speed that follows from them (2.005 against 2.000). We always take the most likely word, so the odds already say how sure the drafter is.

**3. DPara: draft while the model checks.** Then the drafter doesn't know the states of the words that are being checked. I simulated that with real texts:

| | Words per pass | Words in the time of a plain pass |
|---|---|---|
| Draft after the check, as now | 2.253 | 1.998 |
| Draft during the check | 2.055 | 1.819 |

It loses 9%. DPara saves the time for drafting. In its paper that is a quarter of all time, and here it's 1%. But one part of it has been in our engine since 007: we draft for every number of words that could turn out right, in the same launch, so nobody waits for that number.

These simulated words per pass are lower than in the table of drafters above, because here each pass starts where the last one ended. Passes gather at the hard places in a text, since one that fails moves only one word.

## What next

The drafter itself is good, so it goes on in 021, together with 020. A retrained one follows when the new texts are ready.
