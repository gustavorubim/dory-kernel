# 060: a drafter that has read more, on 059's kernels

**Idea:** F19, more text and averaged weights for the drafter, on top of A42 · **Branch:** `win/060-more-text` · **Date:** 2026-12-31

## Before coding

**Hypothesis:** the drafter's three guesses take 0.17 ms of a 9.6 ms pass, so its speed hardly matters. What matters is how often it is right, and there it is short of text, not of size: larger versions only learned their texts by heart. So this one keeps its shape and its cost, and changes how it was made:

1. **More text.** Dory answered 7,803 more questions by real people, from OpenAssistant 2, Dolly 15k and GSM8K: 9.6 million tokens to learn from, up 36%. None of the questions shares 12 tokens in a row with the benchmark or with the test texts.
2. **A better start.** The average of the weights of six earlier drafters ([model soups](https://arxiv.org/abs/2203.05482)), which alone is worth 2.0%.
3. **Two settings that helped twice** in the [coupled climb](../drafter/coupled/README.md): 80% of the loss is total variation, as in [DSpark](https://arxiv.org/abs/2607.05147), and no input is dropped. 10,000 steps, 22 minutes on this PC.

The branch also takes the kernels of [059](059-paired-unpack.md), which won five rounds of five but stayed below the bar, as 021 did with 020.

**Prediction.**

- The drafter: 2.605 → 2.719 words per pass on 458 test texts, an estimated +3.65% tokens per second with the engine's own times. On 48 more questions, the C++ and the assembly engine both write the same texts as before, with 4.0% (invented) and 4.8% (real people) more words per pass.
- 059: decode ×1.014, prefill ×1.027.
- So decode ×1.037 × 1.014 = ×1.051, prefill ×1.027, memory ×1.000, and a score of **+5.8%**. The bar is +3.2%.

**If I'm wrong:** the judge asks only four questions, and one pass more or less is 0.8% there. In 053 a drafter that gained 1.7% on many texts lost 1.8% on those four. The same bad luck would leave about +2%.

## Between the attempts

**Attempt 1 was invalid, and that was my mistake.** The branch also changed the assembly engine's export, which insists on finding the old drafter in `windows/src`. An experiment may only change the engine. That change is out again, and has to go to `main` on its own if this branch is ever merged.

**A second prediction, before attempt 2: +2.1%, so a reject.** Between the attempts I ran the assembly engine with both drafters on the judge's questions: 311.98 → 312.31 tokens per second, +0.1%. So on these four questions the new drafter brings nothing, and only 059's +2.0% is left. On 48 other questions it is a different picture:

| | Judge's 4 questions | 48 varied questions |
|---|---:|---:|
| Passes with the old drafter | 123 | 1,801 |
| Passes with the new one | 123 | 1,717 |
| Gain | 0.0% | **+4.9%** |
| Questions with fewer, equal, more passes | 1, 2, 1 | 32, 9, 7 |

The judge writes 4 × 96 words, in 123 passes, so a single pass is worth 0.8%. I drew 100,000 sets of four from the 48 questions, to see what a test of that size can tell about a drafter that really gains 4.9%. Nine in ten sets say something between 0.0 and +10.4%. In 7% of them the gain is zero or less, and in 29% it is below the bar of +3.2%.
