# 022. The two-layer drafter trained on all the data

**Idea F6** · **Branch** `win/022-all-data` · 2026-12-30

## Before coding

Replace 021's one-layer network with the trainer winner `all_data` and the matching two-layer inference path from our local `build/variants/deep_final` study. Keep the same three sequential guesses, copy rule, pass prices, verifier and K=2. No retraining.

The extra layer lets a second question depend on the first answer from the notes. Each layer still builds keys and values from the same input, so both sets of prompt notes can be made in parallel. Training ran for 15,000 steps on 20,326 texts. This measures the whole trained candidate. The trainer's separate trials tell us about the effects of depth and data.

**Prediction.** The earlier three-round comparison on the speed questions got 2.535 instead of 2.305 tokens per pass. Time per pass rose from 9.57 to 9.69 ms. That predicts (2.535 / 2.305) × (9.57 / 9.69) = 1.086 in decode, about 262 tok/s. Allow 2% slower prefill for making the second set of notes. Weights grow by 3.17 MB and another 512 × 512 × 2 floats cost 2.10 MB. At 2.836 GB, memory ×1.002. Predicted score ratio 1.086 × 0.98^0.25 / √1.002 = **1.079**.

The study saw +18.4% on 24 real questions and +5.8% on 24 invented ones. The speed set is small. Check the official holdout separately after the decision.

**Sources.** [Trainer results](../drafter/README.md), [paired timings](../drafter/engine_test.json), [export format](../drafter/export.py), [engine adaptation](../drafter/engine/make_deep.py), [previous engine](021-two-small-gains.md).

## Result

**Merge.** Attempt 1, commit `7a80b49`, score 5.453. All five paired rounds won. Median score ratio **1.0841** against 1.03158 required. KL 8.25e-8, top-1 agreement 100%, worst token gap zero.

| Metric | 021 in the same run | 022 |
|---|---:|---:|
| Decode, tok/s | 232.90 | 252.51 |
| Prefill, tok/s | 1,936.68 | 1,934.03 |
| Memory, GB | 2.8360 | 2.8371 |

## Why

The predicted relative gain in decode held (+8.4% versus +8.6%). Both engines ran about 3% slower than in the earlier study. The extra work to build notes barely changed prefill (−0.14%). The external memory difference was 1.1 MB. File size and allocated bytes do not directly measure the peak counted by the judge.

## Lesson

The paired comparison matters. Comparing 252.5 to yesterday's 241.5 would suggest a gain of only 4.6%. The same-session baseline tells us what we gained from changing the drafter. The earlier study points to more tokens per pass paying for slightly more time per pass.
