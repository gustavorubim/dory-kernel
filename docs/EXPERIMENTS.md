# How to inspect an experiment

Use the [team guide](ENGINES.md) to identify the accepted builds and trainer. Each series has its own sequence. [Mac #027](../mac/experiments/027-four-small-gains.md) and [Windows #027](../windows/experiments/027-lean-head.md) are different experiments. A branch may have several attempts. The first three digits identify the idea. The chart follows ledger order.

Use **Mac Inference · Metal** for the Mac ledger and **Windows Inference · CUDA** for the Windows ledger. The [Windows Inference · Assembly](figures/hill-climb-assembly.html) plot follows the D-series, which tunes the PTX extracted from [CUDA #055](../windows/experiments/review-20261231.md). Its reassembled starting point is D000. The D-series has its own decisions and a [separate ledger](../windows/asm/derived/experiments/ledger.jsonl) on main. For ASM, match `id` and `attempt`, inspect `base` and `revision` and read `duel` for paired results. The [D030 review](../windows/asm/derived/experiments/review-D030.md) uses #055 as its comparison. To refresh the plot and table from a committed research revision, run `python docs/snapshot_assembly.py REVISION` in a documentation checkout with that revision available locally. The [three-proposal](../windows/drafter/README.md) and [seven-proposal](../windows/drafter/coupled/README.md) drafter studies record training decisions separately from measured inference results.

## Follow a result back to the code

1. Start with the [Mac ledger](../mac/experiments/ledger.jsonl) or [Windows ledger](../windows/experiments/ledger.jsonl). Read in file order. Select the platform, `id` and `attempt`.
2. Open the matching `NNN-slug.md` in that ledger's directory. The note explains the prediction, implementation and outcome. Some exploratory ideas have a note but no judged attempt.
3. Compare the recorded `parent` (the incumbent at judging time) with `commit` (the candidate). For example, to inspect the Windows memory simplification and the Mac combination:

```sh
git diff dbd7663 038eb56 -- windows/src windows/build.cmd
git diff 249184f be99e21 -- mac/src mac/Makefile
```

4. Read `quality`, `metrics` and `score` for the candidate. Where available, `best` holds the incumbent's same-session medians. Use `ratio`, `wins`, `rounds` and `needed` for the paired decision. The [methodology](METHODOLOGY.md) explains the difference.
5. Check `verdict` and `reason`. A simplification can advance the accepted line even if the measured score drops slightly. An invalid attempt may have no timings. A missing metric is never a zero.

## History and exceptions

Early Mac commits predate the move into `mac/` at `c8fd45b`. For those commits inspect `src/`, `Makefile` and `experiments/` at the repository root. A ledger parent records the judge's main branch, which can include documentation added after a candidate branched.

The original workflow frequently committed a completed note after judging. In those cases the merged tip differs from the candidate hash even when the engine content agrees. For [Windows #014](../windows/experiments/014-read-ahead.md), the merge also included the opt-in chat changes from `f1665fa` on the incumbent branch. Inspect `git diff 600fc58 4dd2e65 -- windows/src` for the difference. Keep the tested revision distinct from the merge commit.

The [Windows #023](../windows/experiments/023-grouped-attention.md) and [Windows #028](../windows/experiments/028-body-tiles.md) rejections have ledger entries and notes. Their commits `f254e39` and `6e9db24` are among 20 rejected Windows candidates restored to the published branch history through #056. A clone of only `main` can omit rejected candidates. Fetch all published branches and run the [strict history check](../REPRODUCING.md#verify-the-record-without-a-gpu) to verify every recorded candidate and parent.

## Suggested reading

The [31 December Windows review](../windows/experiments/review-20261231.md) explains why #055 was the reference after #056. [CUDA #057](../windows/experiments/057-stream-weights.md) subsequently won five pairs and is the accepted C++/CUDA version. The earlier reserved measurements still describe #055.

| Question | Experiments |
| --- | --- |
| When does skipping exact zeros save time? | [Mac #006](../mac/experiments/006-skip-zeros.md) and [Windows #008](../windows/experiments/008-skip-zeros.md) |
| Why can a faster kernel leave end-to-end speed almost unchanged? | [Mac #025](../mac/experiments/025-one-round-state.md) |
| How does the prompt affect speculation? | [Mac #018](../mac/experiments/018-deeper-guesses.md) and [Windows #025](../windows/experiments/025-conditional-seven.md) |
| Why can allocating less save almost no measured memory? | [Windows #024](../windows/experiments/024-share-scratch.md) |
| How can an apparent memory saving be a measurement artifact? | [Mac #026](../mac/experiments/026-memory-as-needed.md) |

The [Mac progress report](../mac/experiments/REPORT-2026-12-29.md) covers the engine after #018. The [Windows progress report](../windows/experiments/REPORT-2026-12-29.md) covers the engine after #009. Read their agreement claims in the context of the tests and prompts available at those milestones.
