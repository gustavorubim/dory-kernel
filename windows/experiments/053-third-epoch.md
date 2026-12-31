# 053. Test the 10500-step seven-proposal drafter

**Branch** `win/053-third-epoch`

## Before coding

**Idea F18.** Trainer 22 improved the expected rate on all three selection groups. Use seed one, the same exporter as [044](044-longer-seven.md) with seven guesses, and replace only the weights and calibration file. First reproduce the old binary exactly. Leave pass pricing, extension and verification unchanged.

**Prediction.** Relative to deployed seven_all, 2.6575 / 2.6047 outputs per pass gives +2.03%. Wide share rises by .00825, costing about .00825 × 3.5 / 10 = .29%. The [051](../drafter/coupled/p051.json) rates predict 259.51 → 263.80 tok/s. Expect decode ×1.0165, prefill ×1.000, memory ×1.000 and score +1.65%. Compare generated tokens, speed in both orders and full-context memory. Small prompt sets can invert the average gain as in 044.

**Sources.** [Trainer ledger](../drafter/coupled/ledger.jsonl), [025](025-conditional-seven.md), 044 and 051.
