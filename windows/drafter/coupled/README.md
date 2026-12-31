# Windows Drafter · Seven Proposals

The [25 trainer decisions](review-025.md) used a series of timing profiles. [Windows #037](../../experiments/037-decode-index.md) supplied the initial calibration, `windows-seven-v2-p037`. The [active profile](active.json) at the 31 December closeout was [windows-seven-v2-p055](p055.json), calibrated on [Windows #055](../../experiments/055-matrix-barriers.md).

The deployed drafter remains `seven_all`, with two layers of width 512 and 18,072 output tokens in its vocabulary. The inference judge rejected both trainer winners, [longer7](../../experiments/044-longer-seven.md) and [third_epoch](../../experiments/053-third-epoch.md). The [trainer chart](climb.html) shows estimated performance. The [inference chart](../../experiments/chart.html) shows measured engine results. The [three-proposal study](../README.md) has a separate ledger, chart and noise estimate.

The [current trainer selection](status.json) is `third_epoch` at 10,500 steps. [CUDA #057](../../experiments/057-stream-weights.md) and [D029](../../asm/derived/experiments/D029-norm-parameters.md) share the deployed weights. Measure a new cost profile before treating estimates as specific to either build. See the [team guide](../../../docs/ENGINES.md) for integration steps.

## What changes a decision

- The queue names a published method, one change to the current trainer champion and an expected gain before each run. Candidates use the same widened starting checkpoint and 4,000-step fine-tune as seven_all. The original checkpoint selection criterion and 500-step interval stay fixed.
- Fixed selection windows consist of 114 own questions, 124 invented questions and 220 exam questions. Each group has equal weight. The remaining 456 reporting windows are excluded from the search. The engine holdout is only for checkpoint reports. The original data caveat about six real0 questions concerning passages also used in the exam still applies.
- The trainer writes its usual teacher-forced odds on the selection windows. An additional evaluation uses the drafter's own previous guess for each subsequent step. This gives the controller the confidence it would actually see after a wrong guess. Until the first error the two paths must have identical accepted prefixes. The model still uses saved hidden states and training arithmetic. Deployment rounding and unseen workloads can change actual results.
- Use the exported 12-bin calibration and the live price vector in dory.cpp. Buy four extra guesses when the product of the first three probabilities reaches 0.55. Charge that cost even if the controller later prefers a short block or a copy. Try the most recent matching 3-gram, falling back to a 2-gram. Count the first output plus the exact matching prefix. Charge the following pass for replay of accepted guesses. Omit incomplete starts in the last seven positions as in the original trainer.
- Pool tokens per millisecond in each group. The score is the mean rate times the plain verification time and the square root of the ratio of control to candidate engine memory. The initial queue has identical inference shapes and zero extra bytes. A new shape requires timing first. Also store estimated verified tokens per second and a comparison with the old trainer's seven-step score, whose price assumptions differ.
- Use the original rule from climb.py. Measure between-seed relative standard deviation on three controls and paired text noise on 500 stratified bootstrap samples. Require the larger of 0.5% and 1.65 times combined noise. Gains between 0.3 and 1.5 times the first threshold trigger a second seed for both sides. Reuse exact cached controls. Average paired ratios and recalculate the threshold. A trainer promotion never authorizes an engine merge.
- Each completed comparison appends one entry to ledger.jsonl. status.json and climb.html are derived from it. Repeated seeds, profiles, rescoring and controls never count. The candidates, including faster rejects, keep their checkpoints locally in build/trainer-v2/arena/runs. The official engine judge alone decides which exact engine commit can merge.

## Initial timing on Windows #037

The [037 profile](p037.json) uses 96 real1 training prompts sampled with seed 123 and 160 generated tokens each. A freshly built unmodified engine produced the reference answers. The instrumented build used a randomized width sweep with forced extension, then the live policy. All generated tokens matched across the three runs. Raw pass traces remain in build/trainer-v2/p037. Each row records position, width, prior replay count, accepted guesses, terminal flag and four wall times for draft including policy, extension alone, verification including replay, and host selection.

Drop the first 16 passes and terminal writes. Fit median stage costs from the forced sweep only. Estimate the verifier cost for each width and additive replay increments by alternating conditional medians five times, anchored at zero replay. Selection is grouped by accepted length. The live policy is an independent check of the timing fit on the same prompts, with 10.058 ms predicted against 10.082 ms observed. The timing fit does not measure how well a new drafter generalizes.

| Tokens verified | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Verification ms before replay | 8.66 | 8.92 | 9.12 | 9.25 | 12.23 | 12.43 | 12.59 | 12.70 |
| Replay ms for width minus one accepted | 0 | .067 | .095 | .135 | .179 | .209 | .261 | .296 |

Three guesses cost .222 ms and four more cost .242 ms. The 2.98 ms jump between widths four and five makes crossing that boundary expensive. The live sample paid for extension in 16.8% of nonterminal passes. Forced and live timings were measured separately.

## Local commands

From the repository root, set PYTHONUTF8 and UV_OFFLINE to 1. Prefix the following arguments with `uv run --offline --with numpy python -B windows/drafter/coupled/` joined to the script name. Run only one GPU job at a time.

- `measure.py NEW_LABEL` rebuilds the current engine and a temporary instrumented copy. Review instrumentation anchors after each engine change. Use `fit.py NEW_LABEL SOURCE_SHA` to write a fresh timing file. Preserve previous versions.
- `train.py 1 2 3` reconstructs the frozen control and repeats training with seeds 2 and 3. Exact completed runs are reused. `check.py` checks 037's exported confidence tables and policy. `runner.py controls` saves the baseline and noise.
- `runner.py run 1` completes the next comparison. `runner.py status` rebuilds the chart and count. Read each decision before selecting the next research direction. The overnight time limit in train.py applies to the 30–31 December 2026 session.
