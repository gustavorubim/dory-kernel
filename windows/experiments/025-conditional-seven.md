# 025. Extend a confident draft to seven

**Idea F2** · **Branch** `win/025-conditional-seven` · 2026-12-30

## Before coding

The three-guess control is 024. Use the sequential two-layer seven_all continuation of all_data. Compute three guesses first. Only pay for another four if the probability of getting the first three right together is at least 0.55. Check the selected prefix using the same K=2 model and exact output decision. Reuse our local eight-token verifier study, preserving the short paths. This tests the integrated policy. A direct comparison with seven_all capped at three isolates extension.

The convolution needs the last three inputs, even after rejecting the first guess. Eight speculative writes must leave two older inputs intact. Grow both the convolution ring and the drafter note space to cover rollback. Keep GDP replay independent of the rejected tail. Compare sequential output across lengths and rejection positions before judging.

**Prediction.** In the trace replay at a 1.51× verifier price, conditional extension bought +3.45% on reserved training-study texts. The body-only profile misses launch, head and replay costs. Allow 0.5% for the extra launch and 1% for more verification work. Decode ×1.019, prefill ×1, memory ×1.006 if one 16 MiB arena allocation is added. Score ×1.019 / √1.006 = **+1.6%**. Getting above the bar probably requires a 1.40× verifier or a more favorable mix of prompts.

**Sources.** [Policy study](../IDEAS.md), [seven-word training](../drafter/seven.py), [export](../drafter/export.py), our local build/make_nine.py and variants/a1, [020 on multi-token loads](020-inputs-within-reach.md).
