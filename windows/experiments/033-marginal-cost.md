# 033. Compare only the incremental cost of guesses

**Branch** `win/033-marginal-cost`

## Before coding

**Idea F16.** A verifier pass always emits one token. The score for each candidate prefix is 1 + expected accepted guesses − rate × verifier cost. Subtract the same 1 − rate from every choice. Then the no-guess score is zero and every prefix pays only its incremental cost. Store that cost directly in expected tokens. This removes the separate rate and base-price arithmetic. The seven values are 3 × (relative price − 1) using the rounded measurements and rate in [031](031-pass-prices.md). Preserve both copy lengths and the extension rule.

**Prediction.** A separate calibration found 031 won 15/15 against its control on unchanged engine sources, with median paired score +0.742%. The price simplification should leave that gain intact. Expect decode ×1.007, prefill ×1.000, memory ×1.000, **score +0.7%**. This is a simplification candidate. Check live generations and the number of passes against both main and 031, because the new subtraction order could affect a tie.

**Sources.** Windows IDEAS review on 30 December, [031](031-pass-prices.md) and [032](032-copy-confidence.md).

## Result

**MERGE** on c624c09, attempt 1. Median paired score change +0.82%, 5 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.239. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 285.83 | 287.90 |
| Prefill tok/s | 1997.38 | 2008.01 |
| Memory GB | 2.87003 | 2.86989 |

## Why

The no-guess alternative always pays for a pass and gets one token. Removing those constants leaves one array of incremental charges. The rate from 031 is fixed, so it can be folded into the array. The jump from 0.21 to 1.29 tokens reflects the more expensive kernel that starts at width five.

In two alternating runs on 24 separate questions, 160 generated tokens each, main averaged 222.19 tok/s, 031 averaged 226.69 and the new calculation averaged 226.69. Estimated passes were 1661, 1676 and 1676 respectively. All three returned the same tokens. The separate 15-pair confirmation of 031 is described in the Windows backlog. The official decision for this exact commit was a simplification.

## Lesson

A fixed cost common to every choice need not be represented in a policy. Expressing the remaining tradeoff directly in tokens removed work and preserved a small, reproducible improvement. Preserve the two short copy lengths.
