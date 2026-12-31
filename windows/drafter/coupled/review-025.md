# Windows trainer closeout · 31 December 2026

The [chart](climb.html) and [ledger](ledger.jsonl) contain **25 distinct decisions**. Only longer7 and third_epoch passed the trainer gate. The first ten decisions preceded any new engine work. See [1–10](review-010.md) and [11–20](review-020.md). Every candidate uses the same inference architecture with seven proposals, two layers and a 512-wide hidden state. The measured cost model charged for extending even where a shorter block or copy won.

| Decision | One change | Estimated gain | Seeds | Verdict |
|---|---|---:|---:|---|
| 21 | Downweight positions outside old pass starts | −0.010% | 1 | Reject |
| 22 | Extend training from 7,000 to 10,500 steps | +0.677% | 2 | Promote |
| 23 | 3% input dropout | +0.331% | 2 | Reject |
| 24 | 95% total variation loss | −0.047% | 1 | Reject |
| 25 | Increase peak learning rate to 0.00075 | −0.002% | 1 | Reject |

The original score, current score, estimated verified tok/s and change in inference MB are recorded per seed. Decision 22 improved the estimate from 262.15 to 263.92 tok/s against longer7. Its checkpoint uses the same memory. The candidate had the expected advantage on 48 varied prompts but lost all five official pairs in [053](../../experiments/053-third-epoch.md). Keep seven_all as the engine control. The remaining registered experiments begin with teacher_only and wait for a future trainer session.

## Frozen reporting split

Only after freezing the engine and trainer decisions, evaluate the same two seed-one checkpoints, with zero training steps, on 456 reserved texts. Their regenerated selection rollout and calibration files matched the originals byte for byte. These are estimates from the [055 costs](p055.json), separate from measured engine rates. See [raw reporting results](reporting-20261231.json).

| Checkpoint | Verified tokens per pass | Estimated tok/s | Wide passes | Estimated score | Extra MB |
|---|---:|---:|---:|---:|---:|
| seven_all | 2.533 | 254.11 | 16.89% | 2.1813 | 0 |
| third_epoch | 2.570 | 257.07 | 17.56% | 2.2068 | 0 |

The estimated gain of 1.17% held across all three text groups. The standard deviation of 500 paired text resamples was 0.159 percentage points. This measures sampling variation within these texts. It cannot establish a deployment speedup. The earlier data caveat about six real0 questions sharing passages with exam material remains.

## Timing drift and next steps

The [latest comparison](windows-seven-v2-p055-comparisons.json) reprices 24 earlier decisions without revising a verdict. Trial 25 used 055 directly. On 96 real1 training prompts the accepted engine delivered 261.59 tok/s. The timing model predicted 9.894 ms per pass versus 9.916 observed. The first three guesses took 0.166 ms and the next four 0.170 ms, paid on 16.82% of live passes. Verification costs 9.153 ms at width four and 12.128 ms at five. Replay of seven accepted guesses adds 0.309 ms.

In a future trainer study, measure how predictions change pass boundaries on independent prompt mixes before deployment. Keep the frozen reporting texts out of the search. The assembly comparison should hold the deployed weights and controller fixed to separate acceptance effects from kernel speed.
