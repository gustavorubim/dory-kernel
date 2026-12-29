# 015: don't wait unless you must

**Idea:** B4 and B3 · **Branch:** `exp/015-fewer-waits` · **Date:** 2026-12-29

## Before judging

**Hypothesis:** this is experiment 003 again. It let independent kernels overlap, won only +2.0% and was rejected, with the note "worth retrying later: as everything else gets faster, the same 1 ms becomes a bigger share". Since then something else changed too: 010 and 014 check several guesses per pass, and before the next pass the GDP state must be replayed for the words that were right. That adds 34 small kernels, run one after another, to most passes.

**The change:** four waits that nothing depends on are removed.

1. Independent kernels run together: the projections of a GDP or attention layer, the two KV writes, and all 34 state replays.
2. `z_proj` runs next to the GDP update. The first is limited by memory, the second by arithmetic and latency.
3. The output head is queued with the layers instead of in a batch of its own, which saves a round trip to the CPU for every pass.
4. The first layer is sent off as soon as it is queued. Before, the GPU sat idle for about 0.3 ms per pass while the CPU queued 660 kernels.

**Measured on scratch copies** (all speed and holdout prompts, order of engines alternating, identical text):

| Version | Decode, benchmark | Decode, holdout | Prefill |
|---|---|---|---|
| 1 | x1.038 | x1.027 | x1.023 |
| 1 + 2 | x1.037 | x1.035 | x1.041 |
| 1 + 2 + 3 | x1.045 | x1.041 | x1.036 to x1.053 |
| **1 + 2 + 3 + 4** | **x1.059** | **x1.051** | **x1.064** |

**Prediction:** decode x1.055 and prefill x1.05, so about +7% score. The rows above differ by about 1% from noise alone.

