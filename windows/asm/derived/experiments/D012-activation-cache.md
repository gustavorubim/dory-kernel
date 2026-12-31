# D012 · Prefer dense activation vectors for retention in L1

## Prediction before coding

Parent 309d68d. Give only the 128-bit dense input reads the L1 evict_last hint. Four rows of 3,072 floats need 49,152 bytes and eight need 98,304. D003 made the much larger one-use weights bypass allocation. Retaining input lines across adjacent jobs might still protect them from scales and other traffic. Test all three decode widths without touching sparse inputs, prefill, weight reads, arithmetic or barriers.

A 1.2% saving over 55% of decode would imply 1 / (1 - .55 × .012) = 1.0066× decode and score, with flat memory and prefill. Windows 020 found an issue-rate limit even with hot inputs, so a tie is plausible. Sources are 020, D003 and the four-token development profile.
