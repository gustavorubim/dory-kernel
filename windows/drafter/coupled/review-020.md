# Trainer decisions 11–20 · 31 December, 05:02 Eastern

The [ledger](ledger.jsonl) holds twenty distinct decisions. The [050 comparison](windows-seven-v2-p050-comparisons.json) uses one timing model for the first nineteen. Decision 20 already used 050. All checkpoints retain the same inference footprint.

- **Training duration** produced the first promotion. The additional 3,000 steps of longer7 earned +0.988% at the time of selection. The 050 comparison gives +0.983%. On actual inference [044](../../experiments/044-longer-seven.md) gained 0.41–0.75% on 48 varied prompts but lost 3.10% on the official judge. Keep seven_all deployed.
- **The strongest follow-ups** were 80% total variation (+0.393%) and removing input dropout (+0.359%). Each gained in two seeds but was below the 0.5% floor. Small changes to internal dropout were flat to negative. Training with only the greedy labels saved time but lost 0.209% generation speed.
- **The accepted engine advanced independently** through 041, 048 and 050. The [new timing profile](p050.json) fitted 9.915 ms per pass versus 9.947 measured. Deployed selection speed is now estimated at 259.42 tok/s and longer7 at 261.97. These are estimates on the trainer distribution, independent of measured official throughput.

Next focus on pass starts and additional training time, and keep the official comparison independent of checkpoint selection.
