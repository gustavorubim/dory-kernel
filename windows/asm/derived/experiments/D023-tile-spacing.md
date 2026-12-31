# D023 · Retune prefill warp synchronization after widening and unpacking

## Prediction before coding

Parent cec49b2. Within a prompt tensor loop the warps compute distinct output rows and read the same 32 tokens. The barriers inside the tile loop protect cache locality by keeping the warps together, without sharing arithmetic results. The current 128-tile spacing was chosen before D005 widened input reads and D010 shortened unpacking. Try 256 tiles. For 3,072 columns this leaves one barrier per 192 tiles instead of two. For 12,288 columns it leaves three per 768 instead of six. This keeps the initial barrier, tail participation, all operation boundaries and every output order.

If fewer stalls save 2% over 70% of prefill, expect +1.42% prefill and +0.35% score. Decode and memory should be flat. Warp drift could easily reverse the effect. Sources include 005-in-step, 011-cheap-half, D005 and D010.

## Attempt 1 and prediction for attempt 2

**Reject** at bcc4f58be. Paired score 0.050%, 3/5 wins. Decode 310.853, prefill 2266.917, 2.865869 GB. Score 6.949243. KL 8.2470e-8, top-1 1, gap 0. Matched 240+128 tokens. Dedicated 2874216448, shared 81788928 bytes, 7999 MiB free. All pairs remain in [the ledger](ledger.jsonl).

At 256 tiles the development profile fell from 254.59 to 252.52 M cycles. The NVFP4 down and MXFP8 up groups each fell about 1.2%, while the NVFP4 up group stayed flat. Remove just the optional locality barriers from the tensor loops. The lanes share no intermediate state here, the input is read-only and each warp owns disjoint rows. Keep all unrelated waits. Predict another 0.8% prefill from avoiding the startup and recurring barriers, about +1.15% total prefill and +0.29% score. Earlier Windows 005 suggests long matrices might regress if warps drift.
