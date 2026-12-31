# 049. Replay the verified recurrent update factors

**Branch** `win/049-replay-updates`

## Before coding

**Idea A33.** One GPU pass computes each accepted recurrent update, then the next pass recomputes it from the saved input. The state depends on the decay and three outer products per token. Save each exact scalar multiplying a key in place of the earlier value vector. Reapply the same decay and three updates in order during replay, with no need to recompute the row projection, normalization, gate, or query. Retain keys and the decay input. Preserve all full-precision intermediate values needed for replay and compare the resulting state directly.

**Prediction.** At seven accepted proposals the [048 profile](../drafter/coupled/p048.json) shows .306 ms extra. At 1.59 replayed tokens on average this is about .085 ms of a 10 ms pass. Saving half after extra stores would give +.43% decode. Keep prefill unchanged. Removing the saved gate inputs saves 34 × 8 × 288 × 4 = .31 MB. Expected score +.44%. Check all replay counts including zero, new prompts, and 4096 tokens.

**Sources.** Local gdp and keep kernels, [model equations](../../docs/MODEL.md), and [048](048-partial-sums.md).

## Result

**REJECT** on 4f62363, attempt 1. Median paired score change +0.09%, 4 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.435. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 295.88 | 296.66 |
| Prefill tok/s | 2010.52 | 2011.97 |
| Memory GB | 2.86804 | 2.86799 |

## Why

The first prototype stored the three scalar updates instead of values. It matched the generated tokens but lost 1.3–1.5% on 24 varied prompts, increased the eight-token kernel stack from 288 to 320 bytes and changed 365465 logits by up to 1.38e-5. It did not go to the judge.

Diagnostic copies of both engines wrote every recurrent and convolution state after the first occurrence of each replay length 0–7. Forcing separate rounded decay and fused updates still left differences. Saving just gates and decay, or just gates, changed the same state values. Saving only decay matched all 102,498,304 float values. This isolates an effect of moving gate evaluation but does not establish which compiler instruction caused it. The submitted version retains the other inputs at full precision and computes their gates in the original location.

All 16,777,216 checked logits and all generated tokens agreed. Decode moved from 221.79 to 221.56 and 221.14 to 221.61 on 24 prompts. At 3968 + 128, decode went from 178.50, 190.70 and 204.04 to 178.74, 190.66 and 204.16. Prefill 2111.0, 2118.9 and 2117.3 to 2109.9, 2121.8 and 2117.2. Both peaked at 2874.22 MB dedicated and 81.79 MB shared with 7774 MiB free. The second official pair lost 2.6%.

## Lesson

Precomputing a single factor removes little of the recurrence. A cached value must also preserve the floating point evaluation of its consumer. Compare state and logits before investing in any wider replay cache.
