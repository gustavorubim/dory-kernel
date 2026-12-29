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
