# 022. The two-layer drafter trained on all the data

**Idea F6** · **Branch** `win/022-all-data` · 2026-12-30

## Before coding

Replace 021's one-layer network with the trainer winner `all_data` and the matching two-layer inference path from our local `build/variants/deep_final` study. Keep the same three sequential guesses, copy rule, pass prices, verifier and K=2. No retraining.

The extra layer lets a second question depend on the first answer from the notes. Each layer still builds keys and values from the same input, so both sets of prompt notes can be made in parallel. Training ran for 15,000 steps on 20,326 texts. This measures the whole trained candidate. The trainer's separate trials tell us about the effects of depth and data.

**Prediction.** The earlier three-round comparison on the speed questions got 2.535 instead of 2.305 tokens per pass. Time per pass rose from 9.57 to 9.69 ms. That predicts (2.535 / 2.305) × (9.57 / 9.69) = 1.086 in decode, about 262 tok/s. Allow 2% slower prefill for making the second set of notes. Weights grow by 3.17 MB and another 512 × 512 × 2 floats cost 2.10 MB. At 2.836 GB, memory ×1.002. Predicted score ratio 1.086 × 0.98^0.25 / √1.002 = **1.079**.

The study saw +18.4% on 24 real questions and +5.8% on 24 invented ones. The speed set is small. Check the official holdout separately after the decision.

**Sources.** [Trainer results](../drafter/README.md), [paired timings](../drafter/engine_test.json), [export format](../drafter/export.py), [engine adaptation](../drafter/engine/make_deep.py), [previous engine](021-two-small-gains.md).
