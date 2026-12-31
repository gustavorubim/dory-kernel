# D012 · Prefer dense activation vectors for retention in L1

## Prediction before coding

Parent 309d68d. Give only the 128-bit dense input reads the L1 evict_last hint. Four rows of 3,072 floats need 49,152 bytes and eight need 98,304. D003 made the much larger one-use weights bypass allocation. Retaining input lines across adjacent jobs might still protect them from scales and other traffic. Test all three decode widths without touching sparse inputs, prefill, weight reads, arithmetic or barriers.

A 1.2% saving over 55% of decode would imply 1 / (1 - .55 × .012) = 1.0066× decode and score, with flat memory and prefill. Windows 020 found an issue-rate limit even with hot inputs, so a tie is plausible. Sources are 020, D003 and the four-token development profile.

## Result

**REJECT** at 9e80f68e9, attempt 1. The paired score changed by 0.135% with 3/5 wins. The one-batch speed threshold was 1.000%. Decision basis was insufficient evidence. The weighted score was 6.848085.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 307.124 | 306.849 |
| Prefill tokens/s | 2248.497 | 2254.998 |
| Counted GB | 2.867941 | 2.868044 |

Paired ratios 1.001687, 1.001349, 0.992280, 0.993601, 1.001351. The change from the frozen D000 control score was 5.467%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 12 samples the process reached 2876313600 dedicated bytes and 81788928 shared bytes, with at least 7998 MiB free. See [the ledger](ledger.jsonl).

All 104 sites became LDG.E.EL.128. Total slots and local stack traffic in each decode kernel were unchanged. The score gained only 0.135% with 3/5 wins.

## Lesson

Higher retention priority for dense activations produced no reliable gain. D003 already avoids pollution by the largest competing stream. Further work should address the unpack or issue cost of the reads.
