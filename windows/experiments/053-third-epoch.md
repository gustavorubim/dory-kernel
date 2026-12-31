# 053. Test the 10500-step seven-proposal drafter

**Branch** `win/053-third-epoch`

## Before coding

**Idea F18.** Trainer 22 improved the expected rate on all three selection groups. Use seed one, the same exporter as [044](044-longer-seven.md) with seven guesses, and replace only the weights and calibration file. First reproduce the old binary exactly. Leave pass pricing, extension and verification unchanged.

**Prediction.** Relative to deployed seven_all, 2.6575 / 2.6047 outputs per pass gives +2.03%. Wide share rises by .00825, costing about .00825 × 3.5 / 10 = .29%. The [051](../drafter/coupled/p051.json) rates predict 259.51 → 263.80 tok/s. Expect decode ×1.0165, prefill ×1.000, memory ×1.000 and score +1.65%. Compare generated tokens, speed in both orders and full-context memory. Small prompt sets can invert the average gain as in 044.

**Sources.** [Trainer ledger](../drafter/coupled/ledger.jsonl), [025](025-conditional-seven.md), 044 and 051.

## Result

**REJECT** on b8768f3, attempt 1. Median paired score change -1.84%, 0 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.321. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 297.33 | 291.51 |
| Prefill tok/s | 2005.25 | 2009.78 |
| Memory GB | 2.86800 | 2.86799 |

## Why

The exporter configured as in 044 reproduced the deployed binary byte for byte. Both files occupy 30,085,560 bytes. The candidate comes from build/trainer-v2/arena/runs/third_epoch_1 with build/batch/data.scale, seven proposals, two layers and tied weights.

Across 24 fresh and 24 real1 questions with 160 generated tokens per question, the two orders gave 237.74 → 241.32 and 237.26 → 241.42 tok/s. The estimate of 3281 passes fell to 3218. Each pass cost slightly more, as predicted. On three 3968 + 128 runs decode changed from 179.05, 191.22 and 204.27 to 187.19, 189.29 and 199.39. Prefill changed from 2106.4, 2113.1 and 2111.7 to 2101.3, 2110.2 and 2107.6. Both peaked at 2874.22 MB dedicated and 81.79 MB shared, with 7772 MiB free. Generated tokens matched throughout.

The trainer predicted the magnitude on the varied set well. All five official comparisons went in the opposite direction. Rerunning a fixed prompt set measures timing noise, while changing the prompt mix can change acceptance and pass count much more.

## Lesson

Keep third_epoch for training and seven_all for inference. Two integrations now show the same discrepancy. Preserve those results and keep the official prompts out of trainer selection.
