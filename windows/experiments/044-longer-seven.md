# 044. Integrate the seven-proposal winner trained for 7000 steps

**Branch** `win/044-longer-seven`

## Before coding

**Idea F17.** Change only the deployed drafter weights and the associated confidence tables. Use the standard exporter for seven steps and first verify that it reproduces the deployed binary with the same inputs as 025. Use the winning checkpoint from trainer decision 13. Keep all verification, copy and pass pricing logic unchanged.

**Prediction.** Using the measured [041 costs](../drafter/coupled/p041.json), 2.6363 verified outputs per pass instead of 2.6047 gives +1.21% before incremental verification time. The wide share rose from 18.14% to 18.67%, worth roughly .0053 × 3.5 / 10 = .19% more time. Estimated speed 257.32 → 259.87 tok/s on selection. Expect decode ×1.010, prefill and memory ×1.000, score +1.0%. The new model could behave differently on the small official workload. Compare both orders, exact outputs and full context before judging.

**Sources.** [Trainer series](../drafter/coupled/README.md), [ledger](../drafter/coupled/ledger.jsonl) and [025](025-conditional-seven.md).

## Result

**REJECT** on 3d02932, attempt 1. Median paired score change -3.10%, 0 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.208. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 295.65 | 286.61 |
| Prefill tok/s | 2011.02 | 2001.00 |
| Memory GB | 2.86805 | 2.86803 |

## Why

The exporter recreated 041's guesser.bin byte for byte. The new file is the same 30,085,560 bytes. It was made from build/trainer-v2/arena/runs/longer7_1 with the original export.py configured for seven proposals, build/batch/data.scale, two layers and tied weights.

On 24 fresh and 24 real1 questions with 160 generated tokens, performance changed from 236.20 and 235.50 to 237.18 and 237.27 tok/s in opposite orders. Estimated pass count fell from 3281 to about 3259. On three 3968 + 128 sequences the individual rates went from 178.07, 190.19 and 203.02 to 195.82, 200.00 and 197.02. Prefill was 2099.8, 2111.3 and 2108.2 before and 2099.3, 2105.8 and 2102.4 after. Outputs matched in every case. Both peaked at 2874.22 MB dedicated and 81.79 MB shared, with at least 7722 MiB free.

All five official rounds lost about 3%. The selection model predicted the sign of the effect on the larger varied sample but missed the official outcome. Changing guesses changes where the next pass begins. The difference between the three full-context sequences illustrates how far the speed impact can vary even with the same engine and number of generated tokens.

## Lesson

Keep longer7 as the trainer champion and seven_all deployed on 041. A timing model can get the cost of a pass right while the mix of accepted prefixes varies enough to move a small benchmark the other way. Keep the same selection distribution and compare future finalists on separate prompts. Do not select checkpoints on the official workload.
