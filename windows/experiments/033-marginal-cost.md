# 033. Compare only the incremental cost of guesses

**Branch** `win/033-marginal-cost`

## Before coding

**Idea F16.** A verifier pass always emits one token. The score for each candidate prefix is 1 + expected accepted guesses − rate × verifier cost. Subtract the same 1 − rate from every choice. Then the no-guess score is zero and every prefix pays only its incremental cost. Store that cost directly in expected tokens. This removes the separate rate and base-price arithmetic. The seven values are 3 × (relative price − 1) using the rounded measurements and rate in [031](031-pass-prices.md). Preserve both copy lengths and the extension rule.

**Prediction.** A separate calibration found 031 won 15/15 against its control on unchanged engine sources, with median paired score +0.742%. The price simplification should leave that gain intact. Expect decode ×1.007, prefill ×1.000, memory ×1.000, **score +0.7%**. This is a simplification candidate. Check live generations and the number of passes against both main and 031, because the new subtraction order could affect a tie.

**Sources.** Windows IDEAS review on 30 December, [031](031-pass-prices.md) and [032](032-copy-confidence.md).
