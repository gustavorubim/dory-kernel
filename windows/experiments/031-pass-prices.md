# 031. Price verification lengths from complete passes

**Branch** `win/031-pass-prices`

## Before coding

**Idea F14.** The eight-token path arrived after we measured the original verifier and 026 changed its drafting work. Measure CPU wall time for drafting, checking and choosing the exact token, with replay active, on varied local prompts. Capture all seven guesses and compare their prefixes and the copy rule against generated answers at every position. Fit prices and a confidence cutoff using real0 only. Reserve fresh.json, the trainer reporting split and the official holdout from that selection. Test the frozen choice against today's policy in live generation before judging. Keep the model and exact verification untouched.

**Prediction.** On 24 varied questions 025 saved 101 of 996 passes but each pass cost 11% more. Suppose 20% of passes use eight tokens, and a quarter of those could check four for the same acceptance. Cutting the cost from 1.51 to 1.15 on 5% of passes saves .05 × .36 / 1.23 = 1.46%. Allow another half percent for avoiding low-confidence extensions. Decode ×1.020, prefill ×1.000, memory ×1.000, **score +2.0%**. A speed merge needs better copy choices or larger measured cost differences.

**Sources.** [025](025-conditional-seven.md), [026](026-draft-one-row.md), the engine's draft function and the existing local Windows drafter replay studies.
