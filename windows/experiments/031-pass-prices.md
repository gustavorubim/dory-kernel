# 031. Price verification lengths from complete passes

**Branch** `win/031-pass-prices`

## Before coding

**Idea F14.** The eight-token path arrived after we measured the original verifier and 026 changed its drafting work. Measure CPU wall time for drafting, checking and choosing the exact token, with replay active, on varied local prompts. Capture all seven guesses and compare their prefixes and the copy rule against generated answers at every position. Fit prices and a confidence cutoff using real0 only. Reserve fresh.json, the trainer reporting split and the official holdout from that selection. Test the frozen choice against today's policy in live generation before judging. Keep the model and exact verification untouched.

**Prediction.** On 24 varied questions 025 saved 101 of 996 passes but each pass cost 11% more. Suppose 20% of passes use eight tokens, and a quarter of those could check four for the same acceptance. Cutting the cost from 1.51 to 1.15 on 5% of passes saves .05 × .36 / 1.23 = 1.46%. Allow another half percent for avoiding low-confidence extensions. Decode ×1.020, prefill ×1.000, memory ×1.000, **score +2.0%**. A speed merge needs better copy choices or larger measured cost differences.

**Sources.** [025](025-conditional-seven.md), [026](026-draft-one-row.md), the engine's draft function and the existing local Windows drafter replay studies.

## Result

**REJECT** on c525c58, attempt 1. Median paired score change +0.77%, 5 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.237. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 286.06 | 287.81 |
| Prefill tok/s | 1995.67 | 2007.16 |
| Memory GB | 2.86993 | 2.86992 |

## Why

On 96 real0 questions sampled evenly across six slices with seed 123, two 160-token runs each, a randomized trial of the eight widths and a one-token trace produced equal answers. Across 6668 passes including warmup, median verification and selection took 8.900, 9.177, 9.369, 9.528, 12.743, 13.008, 13.087 and 13.285 ms. Drafting the first three took 0.229 ms and extending took another 0.241 ms. Replay was active. Residual time rose by about 0.18 ms between zero and seven replayed tokens.

Replaying the seven proposals and actual copy matches at each generation position predicted +0.44% with just the new prices. With a penalty of 3.0 expected tokens per base pass and the unchanged 0.55 cutoff the gain rose to +1.80%. This took 5891 passes instead of 5819, but the number checking five or more tokens fell from 1358 to 882. The replay uses median width costs, so it misses some conditional costs.

With those settings fixed, four alternating runs on 24 separate prompts, 160 generated tokens each, averaged 221.86 → 226.37 tok/s (+2.03%). Estimated passes rose from 1661 to 1676 while time per pass fell from 10.36 to 10.06 ms. All generations matched. The judge measured only +0.61% decode.

## Lesson

The cost of the fifth token dwarfs the incremental cost of the second, third or fourth. It pays to check four often and to be selective about longer runs. Copying after a short match deserves a separate study. The replay suggested that the current constant 85% continuation probability spends too much on those copies.
