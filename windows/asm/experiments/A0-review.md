# A0 · Control stability review, 31 December 2026, 09:05 Eastern

[All five pairs](A0-20261231-090508.json) · [Earlier Windows chart](../../experiments/chart.html) · [Frozen control review](../../experiments/review-20261231.md)

A freshly built Windows 055 compared with itself passed quality with KL 8.247e−8, 100% top-1 and zero token gap. The 10.812% maximum absolute score swing exceeded the 5% stop. Performance judging is paused. No assembly baseline or verdict exists yet. The earlier sandboxed run stopped when PDH counters were unavailable and supplied no timings to this batch.

| Pair | Decode A / B | Prefill A / B | Score change B/A |
|---|---:|---:|---:|
| 1 | 298.16 / 298.87 | 2016.02 / 2019.90 | +0.285% |
| 2 | 298.92 / 298.94 | 2029.56 / 2011.23 | −0.218% |
| 3 | 270.18 / 293.68 | 1857.12 / 2005.87 | **+10.812%** |
| 4 | 295.50 / 294.67 | 2006.17 / 2009.84 | −0.267% |
| 5 | 289.51 / 286.81 | 1997.31 / 1952.37 | −1.497% |

    Score difference, paired percentage points
                   0         +5         +10
    1              │▌
    2             ▌│
    3              │██████████████████████
    4             ▌│
    5           ███│

1. A median of −0.218% hides a large single swing. The Windows noise rule uses the largest absolute swing.
2. In pair three decode and prefill rose together by 8.70% and 8.01% with a memory difference of 0.002%. This points to variable execution time. The measurements cannot identify a specific cause.
3. The same control's earlier frozen comparison stayed within 0.424% on every pair. A successful session does not guarantee a quiet board later.

The frozen 055 score is 6.4582 and the highest accepted Windows score was 6.4602 on 050. The existing frozen holdout medians for 055 are 205.64 decode, 1953.92 prefill and 2.873 GB. No additional holdout was run during the pause.

Continue correctness work under owner direction. Run a new separate five-pair control when ready for speed work. Keep the old calibration intact. See [the assembly spec](../SPEC.md).
