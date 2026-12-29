# 020: more varied text for the guesser

**Idea:** A7 · **Branch:** `exp/020-more-varied-text` · **Date:** 2026-12-29

## Before coding

**Hypothesis:** in 018, 613 varied answers did what 1,375 one-line questions could not. If variety is still what is missing, about 120 more answers of the same kinds should help again. The engine does not change, only `guesser.bin`.

**Prediction:** going from 150 to 340 varied answers raised the right guesses per word by 0.107. If each doubling is worth about the same, a fifth more text gives about +0.03, which is **+1 to +2%** in generation. That is below the bar of 5.3%, so I expect to stop before judging. The point is to learn whether the curve is still rising.

**Stop rule, set in advance:** judge only if the pass counts on the benchmark promise at least +5%.

**A cleaner test than in 018:** the test answers may share at most 20% of their prompt and 5% of their 8-word runs with the training text.
