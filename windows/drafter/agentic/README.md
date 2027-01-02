# Agent task drafter study

1 January 2027. Windows training research only, based on 48d810f. The official engines and judges stay on main. No engine promotion follows from training scores. An engine candidate requires its own numbered experiment and a merge verdict.

<a id="running-the-optional-d4-drafter"></a>

## Running the optional tool drafters

Use a checkout with local Git history, the local Dory model and the Windows toolchain. `--weights bundled` loads each engine's original drafter. `--weights R` runs `again2` on any of the three versions. CUDA 061 and 064 are reconstructed from commits `725ac13` and `d43c6dd`. ASM uses the accepted [D029 export](../../asm/derived/README.md). These commands stage copies in the local lab and leave the official programs unchanged.

The two tool-trained drafters require local inference files. The launcher checks each SHA-256 before use. The network files are separate from the source and plots.

| Option | Local file under `build/agent-draft-20270101/runs/` | Training study |
|---|---|---|
| `--weights D4` | `D4.bin` | [Complete conversations](D4.md) |
| `--weights I4` | `I4.bin` | [Mixed tool workflows](https://github.com/gustavorubim/dory-kernel/blob/78d7a2c/windows/drafter/overnight/I4.md) |

From this folder, run the first command with the local Python environment to stage the lab copy and exit. The second starts the token-based chat protocol with two loops and context 4,096. Use the same flags for both commands. Replace `bundled` with `D4` or `I4` to try a local tool drafter. Omit `--prefix-cache` for an unchanged executable. Use `--check` to verify the staged files without starting inference.

| Engine flag | Source | Bundled weights |
|---|---|---|
| `--engine cuda064` | Windows 064 | `again2` |
| `--engine cuda` | Windows 061 | `more_text` |
| `--engine asm` | ASM D029 | `seven_all` |

```powershell
python -B trial.py --engine cuda064 --prefix-cache --weights bundled --prepare
python -B trial.py --engine cuda064 --prefix-cache --weights bundled
```

When using the cache, send `{"op":"cache_reset"}` before an independent conversation. Do not share a process between users. No generated answer is served from cache. The optional study build is separate from either official judge. The full-precision training checkpoints, teacher rows, logs and original model stay local under the repository's generated-data rules.

## Development hill climb

[D4 is the frozen candidate for confirmation](D4.md). It kept 94% of the full-dose agent speed gain with under 0.5% change on both ordinary controls. D5 repeated the recipe with a second seed and gained 22.50% on the same development set. The independent tests will not be used to change this choice.

![Agent decode rates and ordinary-text comparisons](hill.png)

The [matched comparison](matched.json) verifies all output tokens and stops against the same R reference. With 10,000 steps, A4 delivered 253.28 tokens/s and B4 delivered 309.66 tokens/s. The gain was 22.26%, with paired task-resampling bounds of +20.40% to +24.25%. A4 and R had effectively identical decode speed. The ordinary bars appear only where measurements exist. [D4's prediction](D4.md) was recorded before the change in dose.

## Agent development

![Actual pass counts on independent agent-development tasks](acceptance.png)

The frozen R control processed 193 requests across 40 tasks. It emitted 32,950 tokens after the initial prompt choices in 12,919 passes. Two replies reached the 448-token limit. Preserve those exact requests, including the capped outputs, in all comparisons. The opening category is the first request of each conversation. Tool and answer bars group passes by where the pass began. See [measurements](measurements.json).

The study uses 24 training tool families and 10 unseen development families. All use a two-stage directory pattern, so gains here could reflect the template. The separate transfer test below changes the workflow as well as the tools. D4 was [fixed before confirmation](https://github.com/gustavorubim/dory-kernel/commit/92b706b).

### Why it ran faster

![D4 first proposal audit](misses.png)

In the [development traces](misses.json), R accepted 20,166 guesses in 12,919 passes. D4 accepted 23,157 in 9,956 passes. The average rose from 1.561 to 2.326 accepted guesses per pass. A pass also emits the verifier's next token unless the reply already stopped. That gives 2.551 and 3.310 emitted tokens per pass. All seven guesses were accepted in 638 passes with R and 1,355 with D4. Total pass count fell 22.94%, while mean time per pass rose from 10.07 to 10.62 ms. The speedup came from doing less verification work overall.

The [audit](misses.py) reconstructs the latest matching three-token history, falling back to two, and checks each logged copy against that history. It reads only development runs. D4 had 2,873 passes with space to propose and no correct first guess. In 179 the network had the right first token and lost to a copy, in 78 the usual copy would have worked, and in 33 another matching history contained the right token. The remaining 2,583 first misses included 2,139 tokens already in the shortlist. The corresponding count for D5 was 2,122. Changing the choice between existing proposals can address only a fraction of these misses. The counts use observed pass starts. They cannot predict the gain of changing a decision and moving the following pass.

For a next training study, vary the tool protocols, argument structures and follow-up patterns in new training families. Compare an equal-dose control for the same number of updates. Count first misses and accepted runs on fresh tasks alongside ordinary reasoning and answers. Freeze the selection before collecting a new reporting set. Keep this study's reserved tests out of training, calibration and selection.

Run `python -B misses.py --collect` for the local pass audit. Use `python -B misses.py` to render the plot from committed counts.

## Different tool workflows

![Transfer across four workflow families](transfer.png)

The [20 transfer scenarios](transfer.py) cover calendars, in-memory configuration edits, inventory allocation and hourly power readings. They require two or three arguments, comparisons, state changes and undo operations. Both runs regenerated the conversations with simulated tools and a limit of 640 tokens per response. This is a one-pair, synthetic test on CUDA 061.

D4 decoded 253.30 tokens/s against 235.39 for R. The 7.61% gain was smaller than on two-stage directory tasks. Request time fell from 117.02 to 111.53 seconds for 116 requests, including reading 95,678 prompt tokens. The two runs agreed on all 18,765 generated tokens, stops, prompts, tool calls and final states. Here R was the speculative reference. The separate 40-task test uses a single-token greedy reference.

D4 was faster on 17 of 20 tasks. The 95% interval for decode gain was +3.33% to +11.71% when resampling complete conversations. Six conversations hit a limit and remain in the main result. In the 14 uncapped conversations the gain was 10.95%. With only five examples per family, most individual intervals cross zero. These results measure throughput on identical outputs. They cannot establish task quality or expected speed on real projects.

[Aggregate data](transfer.json) · [Analysis](transfer_report.py). Use `python -B transfer_report.py --collect` to verify the two local runs, or omit `--collect` to draw the chart from the committed aggregates.

## Training progress

[A4 control result](A4.md) · [B4 agent mixture](B4.md) · [C4 tool markers](C4.md) · [Development replay](ordinary.json) · [Collector and tool pilot](pilot.md)

![Ordinary-text policy replay and training progress](training.png)

A4 is the ordinary continuation with seed 4. The chart at left replays actual decisions with prices from 055. The right chart gives each of three development groups equal weight and uses known preceding words. The dotted line marks the starting network. Only complete 10,000-step arms appear at left. For measured rates use the clean-engine comparisons below when available.

## Validation records

![Independent clean comparisons, counts shown in plot](confirmation.png)

The [original deployments](pairs/originals.json) used the weights bundled with each engine at the start of the study. In a single uncached run, CUDA 061 with `more_text` (M) decoded 238.47 tokens/s, while ASM D029 with `seven_all` (S) decoded 232.92. Each matched all 32,470 greedy outputs and stops. The [identity check](deployed.py) verified the same executable bytes for original, R and D4 on each platform. R is the later `again2` drafter and the starting point for training. Windows 064 now bundles R. Use the alternating R versus D4 runs for a repeated comparison.

D4 won all five [ASM comparisons](pairs/confirm-asm.json). Whole-run medians were 242.59 tokens/s for R and 297.42 for D4. The median gain within pairs was +23.86%. D4 exceeded 300 in two runs. In the first pair R dropped from about 242 to 208 tokens/s midway through the run. Across the last four runs R measured 241.66 to 242.93. With the first pair retained, the range divided by the median was 7.70% for R and 3.48% for D4. The study does not establish the cause of the slowdown.

Using each task's median duration, D4 was faster on all 40 tasks. The gain was +23.78% with a paired task-bootstrap interval of +21.83% to +25.68%. [Complete and capped tasks](pairs/sensitivity-asm.json) use mean durations, which give the slow first run more weight. On the 27 uncapped tasks, R and D4 averaged 239.73 and 304.69 tokens/s. On the 13 capped tasks they averaged 236.11 and 281.71. These comparisons are outside the official judges.

The reserved 40-task set produced 171 requests with 141,143 input and 32,470 output tokens. The 32,299 decoded tokens exclude each request's first choice. Thirteen conversations reached the fixed 448-token reply cap. The primary returned action occurred for 34 tasks. That check does not grade the model's answers. Report both the full set and the 27 uncapped tasks in [the separate sensitivity analysis](pairs/sensitivity-cuda.json). All timed replays compare every generated ID and stop against the greedy reference with speculation disabled. Prefix-cache timing is separate.

D4 also won all five [clean CUDA pairs](pairs/confirm-cuda.json). Whole-run medians were 242.05 tokens/s for R and 298.01 for D4. The median gain within pairs was +23.12%. The range divided by the median was 0.69% for R and 2.38% for D4. The fifth D4 run measured 292.79 tokens/s and is included. Comparing median durations by task, D4 was faster on all 40 tasks, gaining +23.66% with a paired task-bootstrap interval of +21.71% to +25.54%. On the 27 uncapped tasks, mean durations gave 243.29 and 304.00 tokens/s.

The bars show whole-run median rates. Each point on the right divides D4 by R within one pair and subtracts one. The median of those five changes can differ from the ratio of the bars. The task-level analysis instead takes the median seconds for each task across repetitions, sums those 40 durations, and compares using the same token counts. The 95% intervals resample paired tasks 10,000 times. They characterize variation across tasks and do not capture machine drift.

[Aggregate validation results](validation.json) distinguish single-step references, instrumented passes and clean timings. The pilot compares a single-token decoder with a speculative engine to establish equality. Its two rates use different execution paths. Use the matched clean timings for the effect of changing the drafter. `validation.py` rechecks output tokens and stop decisions against the reference, plus prompt and tool fields. A replay sends the recorded requests and copies the tool fields. The live cache and transfer tests separately regenerate tool calls, returned observations and state.

### Same workload as the 317.7 tokens/s result

The [archived ASM port of 063](https://github.com/gustavorubim/dory-kernel/blob/6a5d181/windows/asm/derived/experiments/port-063.md) measured 317.71 tokens/s with `again2` in a previous five-pair comparison against D029. It remained an experiment outside main. The Windows speed set contains four fixed prompts generating 96 tokens each. The agent comparison uses 171 requests, with stops and variable output lengths. Comparing the two rates directly would confound the drafter, workload and executable.

For a direct diagnostic after selection, [port063.py](port063.py) verifies the local archived executable and original weight hash. It stages two isolated copies, changing only the weights. Use the Windows `speed_run` function unmodified, alternating R then D4 with D4 then R. The initial plan allowed one or two pairs before 18:00. The owner extended the window before testing began, so the plan now specifies five pairs. Compare each of 384 output token IDs against the first R run. Decode throughput uses the 380 tokens after the first choices. Report every observation. No holdout, tuning, formal verdict or promotion follows from this short check.

[The five-pair result](pairs/port-063.json) does not establish a speed improvement over 317.71. R measured 312.88, 307.81, 308.43, 280.87 and 272.65 tokens/s. D4 measured 313.99, 313.19, 310.11, 292.99 and 270.22. The median within-pair difference was +0.54%. All tokens matched. The range over the R median was 13.07%, so performance judgment paused. A group of CPU workers appeared at approximately the same time as the late slowdown. There is no causal test for that association. The next step is a fresh control with the same weights on both sides. Preserve these runs, regardless of the repeat.

### Timing review protocol

The subsequent controls use `python -B repeat.py control 1`. This runs ten copies of R on the archived 063 port, checks every output and measures five A/A paired scores. Require both a maximum absolute A/A score deviation of 5% or less and a full R decode range divided by its median of 5% or less. Record every review under its own label. Only after a stable control, `repeat.py repeat 1` may repeat the frozen comparison. The same 5% range limit applies to its reference. Use the same label with `repeat.py ordinary 1` to extend both ordinary forms to five alternating pairs including the first pair. All numbers are research measurements. The official ledger and noise file are untouched.

To verify the recorded totals and paired medians, run `python -B windows/reports/check_agentic.py` from the repository root. Add `--local` with the original local study recordings to verify the episode hashes, output IDs, stops, tool calls and task states again. This does no GPU work. The 40 complete runs contain 790,740 output IDs including repeated prompts and both controls.

## Repeat measurements after the timing review

![D4 versus again2 on tool and ordinary tests](outcomes.png)

Ten [identical R controls](pairs/control1.json) on the archived 063 port had a 0.92% decode range divided by the median. The largest paired score deviation was 0.88%. Both clear the 5% noise limit. Only this fresh control reopened timing. The subsequent [five alternating R and D4 pairs](pairs/repeat1.json) on the original four prompts measured 314.71 and 314.66 tokens/s. The median paired change was +0.13%. Every 384-token sequence matched. The original 317.7 measurement remains a historical result from a different session. This test gives no evidence of a new record.

On the two forms of 48 ordinary questions we kept the first pair below and ran four more, alternating order. Whole-run medians for R and D4 were [255.55 and 255.46](pairs/ordinary-general.json) with reasoning and [210.56 and 210.51](pairs/ordinary-direct.json) for direct answers. The median paired changes were −0.10% and −0.04%. On per-task median times the changes were −0.10% (95% interval −1.08 to +0.90%) and −0.05% (−0.95 to +0.85%). The point estimates meet the 1% ordinary loss target. The interval for reasoning still permits slightly more than 1% loss. All output IDs and stops matched. No reporting examples were used to adjust the drafter.

The [figure](outcomes.py) uses the task-level estimates. Rates are separate medians of full runs, so their ratio can differ from the median paired change and from the ratio of accumulated median task times. The 95% intervals come from 10,000 whole-task bootstrap draws. They describe task variation on these workloads. The five ASM pairs include the slow first control. See the [four-pair sensitivity check](pairs/sensitivity-asm.json).

## Ordinary text

All 48 general development prompts use 160-token continuations. The first run with thinking enabled spent the entire budget reasoning. A second view uses the same prompts and the template's thinking-disabled suffix to measure answers, including code and math.

The [first ordinary confirmation](ordinary-confirm.json) used 48 different questions and clean CUDA 061. With reasoning enabled, D4 measured 245.47 versus 251.71 tokens/s (−2.48%). Direct answers measured 200.16 versus 207.78 (−3.67%). All 7,680 reasoning and 6,454 direct output tokens matched R exactly. All 48 reasoning replies and 35 direct replies reached the token cap. These point estimates miss the 1% development guard. The separate 063 diagnostic saw timing drift soon afterward, so use fresh controls and repeated alternating pairs to assess the size of the effect. The original result stays visible.

The [separate cache experiment](https://github.com/gustavorubim/dory-kernel/tree/win/agentic-prefix/windows/agentic-prefix) times prefix reuse while keeping the drafter fixed. Its first live pair took 192.5 and 165.0 seconds, with identical outputs.

## Method and exposure

The [completed training shard](shard.md) contains 529,537 usable first proposal positions from 3,307 assistant replies.

Run `checks.py` with the existing local Python environment. It checks split isolation and the proposed attention indexes. The new training path keeps 508 positions, including the current note. It uses a negative encoded sequence start for the new conversations only. Both backward passes address the same positions as forward attention. Existing short examples keep the old indexing. The full teacher reads every prompt and verifies every emitted token on the original 061 path.

Each assistant reply stores the most recent 509 prompt rows, including the last row which predicts the first emitted token. The first output token comes from the teacher. A training sample with an output of length L therefore has L − 1 possible first proposals. Only current assistant targets count, including stop decisions. The collector checks all retained input token IDs after speculative rollback. Incomplete replies and turns shorter than nine tokens are excluded from the training shard. The tensors of the previous turns supply context only.

The old mix has 8,420,023 first proposal opportunities before vocabulary masking. Aim for 2,105,006 agent opportunities per epoch, using at most four references to the same shard. Collect at least about 526,000 positions for four references. Record the achieved first-position share and normalized loss share. The new turns require more masked history per target. Matching optimizer updates does not guarantee an equal number of supervised positions. Quantify this difference before interpreting a speed change.

## Reproduction

The scripts use this checkout's Windows sources and the repository's full Git history. They check the historical trainer, chat renderer, 061 sources and D029 export. Use the local offline Python with NumPy and tokenizers. Run one phase at a time. The training deadline in `lab.py` covers the GPU allocation for this study. A later study needs a fresh authorized time window and output folder. The chat launcher is independent of this training deadline.

The [chat renderer](../../agentic/chat.py) is pinned to ab745d2. The [exporter](../capacity/export7.py) and trainer use 0c87b2b and the local files in `build/attention/arena`. Training needs the nine original sources, scales, initialization, calibration windows and model. The aggregate charts can be drawn with Python, NumPy and Matplotlib using `chart.py`, `validation.py chart`, `misses.py`, `transfer_report.py` and the cache folder's `turns.py` and `combined.py`. No separate study checkouts are required.

| Phase | Command from this folder |
| --- | --- |
| Local source and index checks | `python -B checks.py` |
| Matched continuation | `python -B lab.py build` then `python -B lab.py A` |
| Clean copies | `python -B stage.py cuda M R --build` and `python -B stage.py asm S R --build` |
| Pass counters and training collector | `python -B stage.py trace R M --build` |
| Export and verify | `python -B checkpoint.py R` then `python -B checkpoint.py A4` |
| Optional markers | `python -B checkpoint.py markers` |
| Pilot | `python -B play.py pilot --count 12 --capture` |
| Check pilot rows | `python -B shard.py pilot-shard pilot --audit` |
| Turn training | `python -B mix.py build` then smoke-test B and C with `--data pilot-shard --smoke` |
| Full training shard | Follow the exact collection ranges and audit in [shard.md](shard.md) |
| Training | `python -B mix.py B`, `python -B mix.py C`, `python -B mix.py D --vocabulary C` and `python -B mix.py D --vocabulary C --seed 5` |
| Stage each completed network | `python -B checkpoint.py D4` for D4 and the corresponding names for the other arms |
| Agent development | `python -B play.py dev-R --split dev --count 40 --warm` |
| General development | `python -B play.py general-R --kind general --split dev --count 48 --limit 160 --warm` and repeat with `direct-R` and `--kind direct` |
| Replay a candidate | `python -B play.py dev-D4 --weights D4 --source dev-R --warm`. Use the other weights and source names for the remaining development arms. |
| Frozen confirmation | `python -B play.py confirm-greedy --single --split confirm --count 40 --warm` |
| Clean paired timings | `python -B paired.py confirm-cuda confirm-greedy cuda R D4 --repeats 5` and the same with both occurrences of `cuda` replaced by `asm` |
| Verify full runs | `python -B held.py cuda 5` and `python -B held.py asm 5` after all five pairs, then `python -B validation.py chart` |
| Additional deployed controls | `python -B play.py confirm-M --engine cuda --weights M --source confirm-greedy --warm` and `python -B play.py confirm-S --engine asm --weights S --source confirm-greedy --warm` |
| Verify original deployments | `python -B deployed.py` then `python -B validation.py chart` to add both original weight sets to the plot |
| Separate workflow comparison | `python -B play.py transfer-R --engine cuda --kind transfer --split confirm --count 20 --limit 640 --warm` then change the run name to `transfer-D4` and add `--weights D4 --reference transfer-R` |
| Instrumented acceptance | `python -B stats.py dev-R --verbose` |
| Refresh training chart | `python -B replay_policy.py more_text again A4` then `python -B chart.py --refresh A4` |

Each task contains up to two questions and four requests per question. The simulator records the exact generated argument strings and tool responses. The task's primary-operation flag only checks the intended primary reference. It does not certify the quality of an answer. Clean decode time includes the interval between prefill completion and the last streamed response. Decode counts exclude the first token. For the separate cache study, end-to-end time includes reading the prompt. Bootstrap intervals resample complete tasks in pairs, keeping their turns together.

## Predictions and comparisons recorded before training

The question is whether matching the teacher on tool-using conversations buys longer accepted prefixes at the same network size. Start all continuations at the full precision again2 checkpoint from the 0c87b2b capacity study. Use its 512-wide two-layer eight-head network, optimizer reset, 10,000 steps of cosine decay from 0.0005, seed 4, TV weight 0.8, no input dropout and the final step. Keep old selection windows for calibration only. Exclude reporting windows, BFCL tasks and judge prompts from training and tuning.

* R is frozen again2. Compare the native 061 and D029 weights separately on their respective engines.
* A repeats training on the same nine sources. Predict 0 to 0.6% more ordinary tokens per second from a further restart, given diminishing gains on the last two continuations.
* B replaces about 20% of training targets with synthetic, multi-turn tool interactions generated by Dory. Predict +0.06 to +0.13 emitted tokens per pass over A on new agent tasks. From 2.2 tokens per 11.1 ms pass, 2.26 to 2.33 yields +2.7% to +5.9% at fixed cost. A stretch goal of 2.4 would give +9.1%. Guard against losing more than 1% on ordinary text.
* C repeats B with four more live vocabulary entries, IDs 14 through 17, in existing padding. Predict under 1% beyond B since only two appear in assistant replies and only at tool boundaries.

Separate train, development and confirmation by complete tasks, families and schemas before generating replies. Aim for at least 40 development tasks, 48 ordinary prompts and independent confirmation of the same size. Count real emissions and guesses separately, including stops, copied tokens and replay. No changes to greedy verification, context limit, copy or conditional extension. Check pilot alignment before bulk training. Compare exact tokens on the same engine and replay one job at a time with dedicated-memory headroom. Log limitations and deviations. Before proposing promotion, seek a repeat-seed win, paired positive task-level confidence bounds and over 3% faster agent decode on both engines, ordinary loss under 1%, zero correctness regressions and clean end-to-end evidence from five paired repetitions. Reserve confirmation until the candidate is frozen. Smaller or unfinished studies remain exploratory.
