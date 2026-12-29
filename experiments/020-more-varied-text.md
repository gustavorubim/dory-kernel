# 020: more varied text for the guesser

**Idea:** A7 · **Branch:** `exp/020-more-varied-text` · **Date:** 2026-12-29

## Before coding

**Hypothesis:** in 018, 613 varied answers did what 1,375 one-line questions could not. If variety is still what is missing, about 120 more answers of the same kinds should help again. The engine does not change, only `guesser.bin`.

**Prediction:** going from 150 to 340 varied answers raised the right guesses per word by 0.107. If each doubling is worth about the same, a fifth more text gives about +0.03, which is **+1 to +2%** in generation. That is below the bar of 5.3%, so I expect to stop before judging. The point is to learn whether the curve is still rising.

**Stop rule, set in advance:** judge only if the pass counts on the benchmark promise at least +5%.

**A cleaner test than in 018:** the test answers may share at most 20% of their prompt and 5% of their 8-word runs with the training text.

## Result

**Not judged: stopped by the rule above.** 766 varied answers instead of 613, everything else the same.

| | Guesser on main (018) | With 25% more varied text |
|---|---|---|
| Right guesses per word, 18 clean test answers | 0.709 | 0.705 |
| Right guesses per word, all 65 test answers | 1.192 | 1.209 |
| Benchmark, estimated from the pass counts | 53.0 tok/s | 53.0 tok/s |

## Why

I predicted +1 to +2% and got nothing. The curve I extended came from the first test answers of 018, and many of those shared phrases with the training text. More text of the same kinds teaches more of the same phrases, and that is what the middle row shows: a little better on answers that resemble the training text, no better on the clean ones.

So the network has learned what these kinds of text can teach it. What could still help is text of other kinds, or a guesser that sees more, not a longer collection run.

## Lesson

A learning curve is only as honest as its test set. Measured on answers that resemble the training text, more text always seems to help. Measured on clean ones, it had already stopped.
