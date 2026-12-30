# 023. Three query heads share one read

**Idea A20** · **Branch** `win/023-grouped-attention` · 2026-12-30

## Before coding

Decode issues the same KV load three times, once per query head sharing that KV head. At four tokens, 96 jobs on 46 blocks need three rounds. Only four jobs occupy the last round. Let one block handle all three heads of a token as a group. This gives 32 groups. Each warp reads a key and a value once and maintains three independent softmax results in registers. The order of past tokens and the reduction order for each head stay unchanged. Keep the one-token path where eight groups would leave 38 blocks idle. Leave prefill and the drafter alone.

**Prediction.** Earlier long-context measurements rose from 9.53 ms at 250 to 13.45 ms at 8,000, about 0.51 ms per thousand. The texts and acceptance varied, so only part of that is recoverable. If we halve that slope on multi-token passes, at 400 past tokens and 75% multi-token passes we save 0.25 × 0.4 × 0.75 = 0.075 ms of 9.7. Decode ×1.008, prefill ×1.000, memory ×1.000, **score +0.8%**. At 4,000 past tokens this could save 0.75 ms of 11.36, **+7% decode**. Smaller groups, registers and extra reductions could erase the gain. Even a real long-context gain may be below the official bar.

Measure real generations, checking emitted tokens, plus the standard judge. The long study is diagnostic. Do not use the holdout to choose a configuration.

**Sources.** [Model](../../docs/MODEL.md), [014 on key reuse](014-read-ahead.md), [017 on partial rounds](017-lean-kernels.md), [context study](../drafter/engine/long_context.py).

## Result

**Reject.** Commit `f254e39`, attempt 1. Median ratio 0.9973, zero of five rounds won, required 1.03158. KL 8.25e-8, top-1 100%, token gap zero.

| Metric | 022 in the same run | 023 |
|---|---:|---:|
| Decode, tok/s | 262.72 | 262.22 |
| Prefill, tok/s | 2,011.39 | 2,003.98 |
| Memory, GB | 2.83710 | 2.83714 |

## Why

I expected +0.8% score. The small negative result is within the noise. The longer the history, the more reads a group can share. With a short history, grouping leaves fewer independent jobs and the block must combine partial results three times. The change in pass time with length supports this explanation. I have no direct measurement of memory traffic.

**Long-context check.** Two rounds, 022 then 023 and the reverse, 96 generated tokens per text. As in the context study, concatenate the texts from `build/real/exam.tokens` without their two length fields, then take slices starting at 0 and 40,000. Keep ctx 4,096. Each engine warms up twice per round. Pool the 95 timed intervals per answer. Every token matched on all six texts in both rounds. Pass counts estimated from gaps over 1.5 ms agreed too.

| Prompt tokens | 022 tok/s | 023 tok/s | Change | Mean ms per pass, before → after |
|---:|---:|---:|---:|---:|
| 256 | 210.10 | 209.87 | −0.11% | 9.52 → 9.53 |
| 1,024 | 181.36 | 183.63 | +1.25% | 10.07 → 9.95 |
| 3,999 | 146.10 | 155.10 | +6.16% | 11.41 → 10.75 |

## Lesson

The 4,000-token prediction was close. The pass saved 0.66 ms versus the expected 0.75 ms. The benefit at shorter lengths was too small to show up on the official workload. Keep the branch for future long-context work. No code from 023 goes into main.
