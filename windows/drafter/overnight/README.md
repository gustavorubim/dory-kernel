# Windows drafter research, 1–2 January 2027

The aim is to reduce verification passes without changing a single output token. Compare general and tool workloads separately. Keep the original Windows and ASM judges, defaults, records and official controls intact. The earlier [D4 study](../agentic/README.md) stopped selecting networks before confirmation. Its reserved tasks, transfer tasks and ordinary confirmation remain closed to selection here.

## Four original prompts with the selected drafter

![All 15 four-prompt pairs with I4](speed-confirmation.png)

The [I4 drafter](I4.md) reached a median of 319.02 decode tokens/s in ten runs on CUDA 064 and 319.17 in five on ASM D029. Both comparisons used `again2` as the control. The [first CUDA block](speed-064agent.json) reached 319.07. The [opposite-order block](speed-064reverse.json) reached 318.59. The [ASM block](speed-D029agent.json) reached 319.17. I4 won all 15 pairs and exceeded 318 on 12 runs. The [single-step check](greedy-speed.json) confirmed identical output IDs for all four configurations. The [official 064 result](../../experiments/064-short-verify.md) remains 317.02 tokens/s with the bundled drafter in a separate session. ASM still ships with `seven_all`.

## Development comparisons

![Live development decode](live.png)

![Drafter calibration progress and estimated gains](training.png)

[Ordinary data](E4.json) · [Separate predictors](U4.md) · [Tool and ordinary data](F4.md) · [First-choice loss](G4.md) · [Averaging](H.md) · [Varied tools](I4.md) · [Separate predictors with tool data](J4.md) · [Selection rules](SELECTION.md)

## E · Additional ordinary training data

The two previous additions of 8–9% more ordinary data gave estimated gains of 0.6% and 0.9% on the same 458 calibration windows. A4 with a restart and no fresh data barely changed live throughput. Continue from the same full-precision `again2` network with a fresh set of previously unused questions from the existing local training collections. Use only in-memory or local material. Screen for duplicates and exclude overlap with exam, benchmark and study questions before the teacher answers. Do not weaken source quality filters to reach a quota.

Aim for 2,800–5,000 genuinely new prompts, about 0.8 to 1.4 million targets. At roughly +0.08% speed per 1% extra data, predict +0.7 to +1.2% on the ordinary development estimates. If the local collections are depleted, record the available count and adjust the prediction in proportion before training. Use a clean continuation control, matching the 10,000 updates, 512-wide network, 2 layers, 8 heads, seed 4, TV 0.8, no input dropout, 0.0005 initial rate, cosine and the final checkpoint. Check calibration replay and fresh generation. This idea changes training data alone.

### E data selection

[The selector](fresh.py) follows the local capacity study's OASST2, Dolly and GSM8K training filters. It excludes exact previous prompt IDs, repeated normalized questions within the candidate input, and 12-token question matches against the exam, ordinary study questions, Windows benchmark and held training windows. The selection used the original task shares where possible, then filled shortfalls up to twice each group's quota. No unused English opening questions or instruction-with-passage items remained under those filters. [4,800 questions](fresh.json) were selected from 25,536 available, with 1,600 instructions, 1,114 math questions, 1,282 English follow-ups, 485 non-English starters and 319 non-English follow-ups.

Use `python -B fresh.py` to count and `--save` once to write the local prompt IDs. Use `python -B collect.py --generate` with the pinned local batched teacher. It checks every prompt against the selection and validates row alignment and the packed file size. The two previous 2,806-question collections averaged roughly 240 generated tokens per prompt. At 4,800 prompts that gives 1.15 million generated tokens, about 13.7% of the current target count. Predict an ordinary throughput gain near 1.1% before checking coverage.

## Architecture and selection

The development audit found that most passes missing the first guess already have the right token available in the neural shortlist. Changing the vocabulary or copy rule alone has limited potential. Compare a change to the way later predictions use the first prediction with an equal-data training control. Record its exact design and arithmetic before implementation. Also test more varied simulated tool protocols on training-only families if time permits.

For each new checkpoint, collect development-only estimates and actual passes before selecting a candidate. Distinguish accepted guesses per pass from emitted tokens. Preserve stops, rollback and replay. Freeze a candidate before any new independent reporting. Keep the same score and gates for default Windows promotion. A proposal, fast development run or old rejected branch cannot replace a merge verdict.

Use the machine serially, with a clean preflight, cool starts and dedicated VRAM headroom. Stop launching work in time to finish integration, validation, plots, the owner report and GitHub checks before 08:00 Eastern on 2 January 2027. No base model, raw data or training checkpoints belong in these records.

## Testing the original speed workload

The archived 063 assembly port used `again2` and once reached 317.7 decode tokens/s. The [fresh five-pair check](../agentic/pairs/repeat1.json) put that control at 314.71. Reaching 318 from this control requires 1.05% more live decode throughput. Report a single-run peak separately from the median of at least five complete runs per arm. Compare on the same executable, same control, four fixed prompts, 96 greedy outputs each and exact ID checks. Warm up and alternate process order. Keep control range, paired gains and all attempts. Select by development evidence before comparing with these four prompts. No silent changes to the Windows judge, ASM evaluator, official ledgers or original defaults.

A new architecture should beat the corresponding equal-data shared model in live decode, after accounting for any extra time and memory per pass. On ordinary tasks the first choice will use the geometric mean of the 458-window policy estimate and development decode in reasoning and direct modes, with equal weights. Require a positive direction on at least two of the three measures. On tool tasks, first require a gain over R, then compare D4 with a mixed-data candidate using emitted tokens per pass, matched development decode and ordinary retention. Use paired clean-engine comparisons for any promotion decision. A single noisy gain or an instrumented diagnostic alone is insufficient.

## Profiling the current 063 kernels

The [context measurement](context_cost.py) isolates operation costs on the frozen 063 trial at 48, 512, 2,048 and 3,880 input tokens. The local development fixture has SHA-256 `3b0e6d736e31802f757fe4180a274f4e52524210e9716332c34741fd90aff450`. Time only one process. Raw checks use 40 context lengths plus greedy continuations, preserving the original 063 reduction order. Unjudged configuration comparisons remain distinct from the two official Windows climbs.

### E4 result

The [teacher audit](teacher.json) matched all 4,800 input prompts, 1,245,416 generated tokens and 1,456,830 state rows. There were 1,240,616 new first-guess training targets before masking, a 14.73% addition. The final [E4 continuation](E4.json) took 1,328 seconds and has the original 18,072 entries. Its ordinary replay needed 42,450 verification passes, down from 42,697 with R. Mean emitted tokens per pass rose from 2.767 to 2.780 and estimated throughput from 273.48 to 274.53 (+0.38%). This missed the 1.1% estimate. More data helped less this time, and the earlier mix could not be maintained after removing duplicates. A single seed cannot separate the effects of task mix and diminishing returns. These are model-based estimates.

The first [profile export](profile-C063.json) retained only the last request at each length. The [corrected aggregation](aggregate-C063.json) uses all three requests from the same saved logs and weights by pass count. For four-token verification the attention shares are 0.90%, 2.30%, 6.50% and 11.12%, respectively. For eight tokens they are 1.25%, 3.26%, 9.27% and 15.61%. The 4,096-token context limit is unchanged. Any attention improvement is likely to matter more to long conversations.

### Short verification in Windows 064

The [064 raw comparison](raw-C064.json) with 063 covers 51,118,080 scores and 865 generated IDs, all exact. In [the 064 profile](profile-C064.json), skipping unused work in two- and three-token passes helped those passes by 1.0–1.8%. The effect across all widths was at most 0.43%. The [official 064 result](https://github.com/gustavorubim/dory-kernel/blob/eceb059/windows/experiments/064-short-verify.md) includes the earlier changes since 061, including the move to `again2`. The verification comparison used a development build. The [additional measurements](SELECTION.md) will use the separately rebuilt 064 from the judge.

### Diagnostics on the official binary

Use `python -B current.py validate reference` on the local PC, then `validate text` after ordinary selection and `review` after agent selection. The latter checks D4 and the leader on the same executable. `current.py measure text` and `current.py measure agent` use the [same paired loop](speed.py) as the archived 063 diagnostic. All three copies must come from the verified local run. The executable digest includes build metadata, so a new build of the same sources would require a separate record. `reporting.py repeat --engine cuda064 --kind agent` is a separate, longer comparison on simulated engineering tasks.

## Per-conversation speed

![Each tool task's decode rate](spread.png)

This chart gives each conversation equal weight. Decode pools the generated tokens after the first choice in each request and divides by time spent decoding. [The first 40 development conversations](distribution-dev.json) all ran below 300 tokens/s with R. D4 reached 300 in 29, with a median of 311.4. J4 reached it in 33, with a median of 314.2. For comparison, R's median was 249.3. J4's central 80% ran from 291.2 to 335.8. That range describes variation across tasks. Repeating one fixed workload measures a different source of variation. The 300 and 318 counts are descriptive and never used to choose a network.

## Frozen engineering comparison

![Decode and follow-up latency on independent engineering tasks](engineering.png)

[I4 was selected](I4.md) in [78d7a2c](https://github.com/gustavorubim/dory-kernel/commit/78d7a2c) before the additional reporting tasks were opened. The [overlap check](review-audit.json) compared 1,644 twelve-token spans from 128 questions against 45,857 training records, with zero exact matches. The 32 reporting tool names were also disjoint from the 72 new and 48 original training tool names. The engineering tasks use simulated operations. Exact matching measures agreement with Dory's greedy output and says nothing about whether that output solves a real engineering problem.

Use [reporting.py](reporting.py) for the non-speculative reference and the five paired runs per engine. For [cache measurements](cache_review.py), compare the unchanged control with prefix reuse using identical, frozen weights. Start a fresh process for each run and reset cache state between independent conversations. Reconstruct expected reuse at each boundary and compare every returned token and stop. Measure elapsed time including resets and separately report model service time, prefill and time to first token on all requests and follow-ups. A speed ratio and a fraction of time saved have different denominators.

### Cache comparison

[Windows 064](review-cache-cuda064.json) reused 96,000 of 168,292 prompt tokens on 141 follow-up requests. Median elapsed time for 40 conversations fell from 196.99 to 160.73 seconds. The median paired time saving was 18.41%. Mean follow-up time to first token across requests dropped from 400 to 142 milliseconds at the median of five runs. Peak allocated cache storage on these tasks was 277,544,960 bytes. Longer boundary tests allocated 832,634,880 bytes. The cost saved came from prefill.

After all ten measurements, the first summary writer stopped on a NumPy integer. The local incomplete summary was archived. The corrected writer converts the count to a Python integer and serializes the full report before opening a file. It validated all ten saved runs again without invoking the GPU.

[ASM D029](review-cache-asm.json) reduced median elapsed time from 199.01 to 161.97 seconds (18.63% paired saving). [CUDA 061](review-cache-cuda.json) measured 197.55 to 161.18 seconds (18.40%). All 15 cache pairs had identical outputs and saved time. The 56 boundary checks per build matched all 664 IDs per build.

### Independent tasks by conversation

![Five-run median rates on each engineering conversation](engineering-spread.png)

[The per-task results](distribution-report.json) show why 300 tokens/s cannot be treated as a floor. On the new engineering tasks only three of 40 conversations reached that rate with I4 on each of the three builds. All 40 were faster than with R. The median of individual conversation rates and the pooled rate of one complete run give different weight to long conversations.

## One failed comparison on reasoning

The first [D029 comparison](ordinary-divergence.json) with the CUDA 061 greedy reference stopped at request index 39, output offset 156. The first 39 requests passed. The partial file and its digest are preserved locally. The control `again2` produced ID 11092 where the reference produced 27597. There is no five-pair ASM reasoning rate. No prompt was removed, retried for speed or used for tuning.

The same one-token difference reproduced twice each with the original `seven_all`, `again2`, D4 and I4 on D029. Both CUDA builds and the 061 single-step reference chose 27597. The [untimed host trace](score-check.json) compared the two close scores on positions with identical input tokens. With speculation disabled, 055 and D029 chose 11092 by 0.002420, while 061 chose 27597 by 0.000408. The D029 linked GPU module retained SHA-256 `b995eaecc0e7b7b96a55bcec08d7a6dff0923b3e88c4e39d5489d129a5945a7c`. The hidden vectors differed between the two CUDA generations starting at the initial prompt. This distinguishes a difference in the base engines from a change of drafter. The specific kernel responsible is unresolved.

The [additional check](native-checks.json) compares each engine to its own single-step outputs. All three drafters matched all 48,334 output IDs per engine. The 055 and D029 hidden vectors matched bit for bit for all 160 positions in the affected response, both with and without speculation. The [060 trace](transition.json) also matched 055. The first tested build selecting the other token was 061, which [split prompt projections](../../experiments/061-last-round.md) across warps. Summing partial results in a different order can shift a close decision. This isolates the change between the tested builds without attributing it to one instruction. The original cross-engine failure remains recorded.

## Checking the records

From this folder, run `python -B check_results.py` to recalculate the ranking, paired medians, checks on the different outputs and cache savings using the public records. Add `--local` with the original lab, tokenizer and NumPy available to verify the stored output IDs and all reconstructed tool states again. These checks use no GPU. The recorded checks cover 120 complete timed runs and 2,059,830 output IDs counting repeats, in addition to the cache comparisons. Historical training and collection scripts have a time limit for the original session. The [interactive launcher](../agentic/README.md) is independent of the training runner.
