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

## Result

**Attempt 2: reject. +2.3%, five wins in five rounds, and a merge needs +3.2%.** The first prediction, +5.8%, was wrong for the judge. The second, +2.1%, was right.

| | 057 | 060 | |
|---|---:|---:|---:|
| Decode, tokens/s | 306.1 | 311.1 | +1.6% |
| Prefill, tokens/s | 2,173 | 2,221 | +2.2% |
| Memory, GB | 2.868 | 2.868 | 0 |
| Score | 6.77 | 6.92 | +2.3% |

The gates see no difference: KL 8.2e-8, top-1 100%, token gap 0.

On 48 questions that the judge doesn't use, 128 words each, median of three rounds, with the assembly engine next to it:

| Tokens per second | Invented questions | Real people's questions | Words per pass |
|---|---:|---:|---:|
| C++ 057, on `main` | 245.2 | 255.0 | 2.350, 2.462 |
| **C++ with 059 and the new drafter** | **257.6** (+5.1%) | **268.0** (+5.1%) | 2.444, 2.579 |
| Assembly D029, on `main` | 249.3 | 259.5 | 2.350, 2.462 |
| **Assembly with the new drafter** | **258.2** (+3.6%) | **268.5** (+3.5%) | 2.444, 2.579 |

All 48 texts are the same in all four.

## Why

The new drafter needs 4.7% fewer passes on varied questions (1,801 → 1,717) and exactly as many as before on the judge's four (123 → 123). What the judge saw is 059 once more.

Both engines gain from the drafter, a little less than the extra words per pass (+3.5% for +4.0 to +4.8%). The passes that take more words over also check more guesses, and they take longer: 9.43 → 9.47 and 9.49 → 9.61 ms in the assembly engine.

## Lesson

More text helped where more size did not. The same training with four layers instead of two made only 0.4% more words per pass, and those layers cost 1.3%.

A test with four questions can't resolve a drafter that gains 5%. It is a fair test for a kernel, because every pass gets faster by the same share, but a drafter changes how many passes there are, and that number depends on the text. The gate stays as it is. Whether drafters should get a test with more questions is for the owner to decide.

The weights are kept on this branch, in `windows/src/guesser.bin`.

**Sources:** [model soups](https://arxiv.org/abs/2203.05482), [DSpark](https://arxiv.org/abs/2607.05147) for the loss, and [059](059-paired-unpack.md) for the kernels.
