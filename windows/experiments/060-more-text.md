# 060: a drafter that has read more, on 059's kernels

**Idea:** F19, more text and averaged weights for the drafter, on top of A42 · **Branch:** `win/060-more-text` · **Date:** 2026-12-31

## Before coding

**Hypothesis:** the drafter's three guesses take 0.17 ms of a 9.6 ms pass, so its speed hardly matters. What matters is how often it is right, and there it is short of text, not of size: larger versions only learned their texts by heart. So this one keeps its shape and its cost, and changes how it was made:

1. **More text.** Dory answered 7,803 more questions by real people, from OpenAssistant 2, Dolly 15k and GSM8K: 9.6 million tokens to learn from, up 42%. None of the questions shares 12 tokens in a row with the benchmark or with the test texts.
2. **A better start.** The average of the weights of six earlier drafters ([model soups](https://arxiv.org/abs/2203.05482)), which alone is worth 2.0%.
3. **Two settings that helped twice** in the [coupled climb](../drafter/coupled/README.md): 80% of the loss is total variation, as in [DSpark](https://arxiv.org/abs/2607.05147), and no input is dropped. 10,000 steps, 22 minutes on this PC.

The branch also takes the kernels of [059](059-paired-unpack.md), which won five rounds of five but stayed below the bar, as 021 did with 020.

**Prediction.**

- The drafter: 2.605 → 2.719 words per pass on 458 test texts, an estimated +3.65% tokens per second with the engine's own times. On 48 more questions, the C++ and the assembly engine both write the same texts as before, with 4.0% (invented) and 4.8% (real people) more words per pass.
- 059: decode ×1.014, prefill ×1.027.
- So decode ×1.037 × 1.014 = ×1.051, prefill ×1.027, memory ×1.000, and a score of **+5.8%**. The bar is +3.2%.

**If I'm wrong:** the judge asks only four questions, and one pass more or less is 0.8% there. In 053 a drafter that gained 1.7% on many texts lost 1.8% on those four. The same bad luck would leave about +2%.

**What else changes:** the assembly engine D029 was accepted with the old drafter, and its export insisted on finding that file in `windows/src`. It now takes it from Git's history, like its other sources of 055. So does the check of the coupled trainer, which compares with the old drafter on purpose.
