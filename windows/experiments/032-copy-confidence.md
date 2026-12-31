# 032. Require a stronger match before copying

**Branch** `win/032-copy-confidence`

## Before coding

**Idea F15.** On short recurring phrases, the last occurrence may lead into a different continuation. Use 031's real0 traces to test a single minimum suffix length for copying in place of the current fallback from three to two tokens. Also check whether the existing continuation probability is too high for short matches. Keep all current neural probabilities, pass prices and the exact token chooser.

**Prediction.** Current replay makes 627 copy choices out of 5819 passes. If 300 of those pay for an eight-token verification instead of four and gain little, 300 × (13.28 − 9.53) ms / 61.67 s = 1.82% potential. Losing 35 useful copies at 10 ms each costs 0.57%. Decode ×1.013, memory ×1.000, prefill ×1.000, **score +1.3%**. A single well-chosen minimum would also remove the loop over match lengths.

**Sources.** [031](031-pass-prices.md) traces on local real0 training data, and the existing copy selection in draft().

## Result

**REJECT** on edacc41, attempt 1. Median paired score change -3.21%, 0 of 5 rounds won, 3.16% needed for a speed win. Absolute score 5.992. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 285.99 | 276.70 |
| Prefill tok/s | 1997.43 | 2001.61 |
| Memory GB | 2.86989 | 2.86996 |

## Why

Using 031's real0 traces, matching the most recent suffix predicted the first token correctly 63% of the time for two tokens, 74% for three, 84% for five and 89% for seven. This is conditional on finding a match. Longer matches are rarer. Replay favored cutting confidence on short matches. Compare two orders on real1, 60 questions at 160 generated tokens and 12 repeat cases at 128. A repeat case takes a real answer and appends its own question and first 16 answer tokens. All outputs agreed.

| Suffix | Probability of continuing | Error factor | Ordinary tok/s | Repeated tok/s |
|---|---:|---:|---:|---:|
| Current | .85 | .40 or .65 | 259.48 | 303.09 |
| 2 | .55 | .80 | 264.09 | 291.55 |
| 4 | .65 | .80 | 264.50 | 307.31 |
| 5 | .65 | .25 | 264.06 | 313.78 |
| 7 | .85 | .65 | 264.25 | 318.13 |
| 8 | .85 | .40 | 264.08 | 316.45 |

Seven won on repetitions and nearly tied the best on ordinary texts. Yet the official workload lost about 3.2% in every round. Requiring a long suffix eliminates short matches entirely, including the first few opportunities to start a useful copy. The repeat cases had supplied a long prefix to start from.

## Lesson

Accuracy conditional on finding a match is only part of the calculation. Also measure missed opportunities and time to begin copying. Keep the current policy until confidence on short matches can be improved without throwing them away.
