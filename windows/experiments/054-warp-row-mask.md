# 054. Combine active rows with a warp OR

**Branch** `win/054-warp-row-mask`

## Before coding

**Idea A37.** Each participating lane knows its row index and whether the row is nonzero. Reduce these votes with a hardware warp OR. This preserves the row order and replaces extraction and folding of individual bits from the ballot. Every lane in the warp takes part even if its vote is zero.

**Prediction.** At 40 projections and 500 saved cycles each over roughly 25 million cycles, that gives +0.08%. [042](042-row-mask.md) found +0.26% with less live state. Expect decode ×1.002, prefill and memory ×1.000, score +0.2%. Confirm the bit pattern, logits and 4096-token generations. Check stack use on the wide kernel.

**Sources.** 042 and the existing matrix and list_columns code. The target is the local sm_89 build.

## Result

**MERGE** on 31fdc50, attempt 1. Median paired score change +0.03%, 3 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.456. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 297.16 | 297.72 |
| Prefill tok/s | 2018.63 | 2009.35 |
| Memory GB | 2.86803 | 2.86796 |

## Why

Each voting lane previously set ballot bit k × EACH. The loop turned it into row k mod R, already known to that lane as r. Every lane can therefore contribute either zero or 1 << r to a warp OR. The old and new expressions agreed on each basis bit and 5000 random ballots for each shape, 15,096 cases.

Combining both halves before one OR gave +0.11% and +0.28% on 24 varied prompts. The simpler version uses one reduction per half only on projections that need it. Both lowered wide stack use from 272 to 264 bytes per thread and matched all 16,777,216 logits across 26 lengths. The submitted version went from 222.23 → 222.31 and 221.95 → 222.44 tok/s. Both used an estimated 1780 passes.

At 3968 + 128, decode was 178.95, 191.12 and 204.04 → 179.22, 191.52 and 204.34. Prefill was 2106.0, 2112.2 and 2109.8 → 2102.9, 2112.5 and 2110.8. All outputs matched. Both peaked at 2874.22 MB dedicated and 81.79 MB shared with 7774 MiB free.

## Lesson

042 needed extra code to fold the ballot. Letting each lane contribute its row directly eliminates the dependence on the ballot layout. The benefit is simpler code at equivalent speed. Prefill variation offset most of the small decode gain.
