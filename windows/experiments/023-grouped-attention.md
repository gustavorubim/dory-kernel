# 023. Three query heads share one read

**Idea A20** · **Branch** `win/023-grouped-attention` · 2026-12-30

## Before coding

Decode issues the same KV load three times, once per query head sharing that KV head. At four tokens, 96 jobs on 46 blocks need three rounds. Only four jobs occupy the last round. Let one block handle all three heads of a token as a group. This gives 32 groups. Each warp reads a key and a value once and maintains three independent softmax results in registers. The order of past tokens and the reduction order for each head stay unchanged. Keep the one-token path where eight groups would leave 38 blocks idle. Leave prefill and the drafter alone.

**Prediction.** Earlier long-context measurements rose from 9.53 ms at 250 to 13.45 ms at 8,000, about 0.51 ms per thousand. The texts and acceptance varied, so only part of that is recoverable. If we halve that slope on multi-token passes, at 400 past tokens and 75% multi-token passes we save 0.25 × 0.4 × 0.75 = 0.075 ms of 9.7. Decode ×1.008, prefill ×1.000, memory ×1.000, **score +0.8%**. At 4,000 past tokens this could save 0.75 ms of 11.36, **+7% decode**. Smaller groups, registers and extra reductions could erase the gain. Even a real long-context gain may be below the official bar.

Measure real generations, checking emitted tokens, plus the standard judge. The long study is diagnostic. Do not use the holdout to choose a configuration.

**Sources.** [Model](../../docs/MODEL.md), [014 on key reuse](014-read-ahead.md), [017 on partial rounds](017-lean-kernels.md), [context study](../drafter/engine/long_context.py).
