# 049. Replay the verified recurrent update factors

**Branch** `win/049-replay-updates`

## Before coding

**Idea A33.** One GPU pass computes each accepted recurrent update, then the next pass recomputes it from the saved input. The state depends on the decay and three outer products per token. Save each exact scalar multiplying a key in place of the earlier value vector. Reapply the same decay and three updates in order during replay, with no need to recompute the row projection, normalization, gate, or query. Retain keys and the decay input. Preserve all full-precision intermediate values needed for replay and compare the resulting state directly.

**Prediction.** At seven accepted proposals the [048 profile](../drafter/coupled/p048.json) shows .306 ms extra. At 1.59 replayed tokens on average this is about .085 ms of a 10 ms pass. Saving half after extra stores would give +.43% decode. Keep prefill unchanged. Removing the saved gate inputs saves 34 × 8 × 288 × 4 = .31 MB. Expected score +.44%. Check all replay counts including zero, new prompts, and 4096 tokens.

**Sources.** Local gdp and keep kernels, [model equations](../../docs/MODEL.md), and [048](048-partial-sums.md).
