# 044. Integrate the seven-proposal winner trained for 7000 steps

**Branch** `win/044-longer-seven`

## Before coding

**Idea F17.** Change only the deployed drafter weights and the associated confidence tables. Use the standard exporter for seven steps and first verify that it reproduces the deployed binary with the same inputs as 025. Use the winning checkpoint from trainer decision 13. Keep all verification, copy and pass pricing logic unchanged.

**Prediction.** Using the measured [041 costs](../drafter/coupled/p041.json), 2.6363 verified outputs per pass instead of 2.6047 gives +1.21% before incremental verification time. The wide share rose from 18.14% to 18.67%, worth roughly .0053 × 3.5 / 10 = .19% more time. Estimated speed 257.32 → 259.87 tok/s on selection. Expect decode ×1.010, prefill and memory ×1.000, score +1.0%. The new model could behave differently on the small official workload. Compare both orders, exact outputs and full context before judging.

**Sources.** [Trainer series](../drafter/coupled/README.md), [ledger](../drafter/coupled/ledger.jsonl) and [025](025-conditional-seven.md).
