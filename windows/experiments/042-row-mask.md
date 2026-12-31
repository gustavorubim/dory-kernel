# 042. Fold nonzero flags for all tokens by row

**Branch** `win/042-row-mask`

## Before coding

**Idea A28.** Each feed-forward projection constructs a mask of rows that are nonzero for any token. It currently extracts 16 bits separately per warp on the common four-token pass, or 32 twice for eight tokens. Each group of lanes holds the same row order. Combine the ballots across halves and test one repeated bit pattern per row. Preserve the order of the live columns and all floating point work.

**Prediction.** If 40 projections each save 500 cycles over 25.8 million cycles per four-token pass, the direct gain is 0.08%. Reduced register pressure may double it. Expect decode ×1.0015, prefill ×1.000, memory ×1.000, score +0.15%. Check each bit against the old formula and generated outputs at full context.

**Sources.** [037](037-decode-index.md), [041 profile](../drafter/coupled/p041.json) and the existing matrix and list_columns routines.

## Result

**REJECT** on a4bbce4, attempt 1. Median paired score change +0.26%, 4 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.428. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 295.41 | 296.47 |
| Prefill tok/s | 2009.55 | 2008.25 |
| Memory GB | 2.86806 | 2.86792 |

## Why

For four or eight tokens the votes for each row are eight lanes apart. Single-token passes contribute just one vote per row. A CPU comparison of the two row formulas agreed for each basis bit and 5000 random ballots per shape, 15096 cases. The version with a per-half ballot cut the wide kernel's stack from 280 to 272 bytes per thread, but moved decode by −0.14% and +0.23% in opposite orders.

Merging each lane's nonzero votes before a single ballot cut the stack to 264 bytes. The two orders gained +0.17% and +0.32% on 24 prompts. Outputs matched for 160 generated tokens each, with the same 1780 passes. At 3968 + 128, all outputs matched and decode went from 177.81, 190.04 and 203.19 to 178.26, 190.71 and 203.62 tok/s. Prefill moved from 2107.4, 2113.6 and 2111.2 to 2103.4, 2110.7 and 2109.5 tok/s. Both peaked at 2874.22 MB dedicated, 81.79 MB shared, minimum free 7774 MiB. The official fifth pair lost 2.3%.

## Lesson

Folding for one ballot helped a little but added two lines and depended on the current lane assignment. The narrow part of each projection is too small to move overall speed much. Retain this branch for review.
