# Ten new trainer decisions · 31 December, 00:12 Eastern

The [chart](climb.html) and [ledger](ledger.jsonl) show ten independent changes, including four paired reruns. All used the deployed shape and none increased inference memory. No result reached the 0.5% minimum. The retained trainer remains seven_all. These are estimated verified rates on selection texts. No reporting texts informed these decisions.

- Emphasizing the first few predictions was the most promising direction. The two trials with faster decay gained 0.332% and 0.355% across two seeds. Slower decay lost 0.173%. The two positive trials added fewer than .015 verified words per pass.
- Teacher sharpness and the hard/soft mixture moved throughput by less than 0.1% either way. A 20% total variation term helped both seeds slightly, averaging 0.141%. Larger changes in the old trainer score did not always predict similar throughput changes.
- Doubling real1 reduced the overall rate by 0.174%. Removing real0 improved the mean by 0.107% but lost speed on real questions on both seeds. Retain the full mix.

Next test the remaining 50% overlap loss and the existing feature prediction objective. On the engine, revisit the dedicated one-row drafter with compact scratch, then investigate why the four-to-five verification boundary is so expensive. Run the official judge before any deployment.
