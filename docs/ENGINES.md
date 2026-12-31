# Team guide to main

Use the primary checkout of `main` to build the accepted engines. The [31 December 2026 results](../README.md#inference-results) come from `59d1493`. The table gives the judged source revisions. Later integration and documentation commits can have different hashes.

| Component | Current selection | Where to work | Evidence |
| --- | --- | --- | --- |
| Mac · Metal | [#027](../mac/experiments/027-four-small-gains.md) · `be99e21` | [Objective-C++ and Metal](../mac/src/) · `exp/NNN-slug` | [Ledger](../mac/experiments/ledger.jsonl) · [Chart](../mac/experiments/chart.html) |
| Windows · C++/CUDA | [#061](../windows/experiments/061-last-round.md) · `c0f2645` | [C++ and CUDA](../windows/src/) · `win/NNN-slug` | [Ledger](../windows/experiments/ledger.jsonl) · [Chart](../windows/experiments/chart.html) |
| Windows · ASM | [D029](../windows/asm/derived/experiments/D029-norm-parameters.md) · `8d0bd67` | [Edited PTX](../windows/asm/derived/src/gpu/) · `win-asm/DNNN-slug` | [Ledger](../windows/asm/derived/experiments/ledger.jsonl) · [Chart](../windows/asm/derived/experiments/chart.html) |
| Windows · seven-proposal trainer | [25 decisions](../windows/drafter/coupled/review-025.md) · `third_epoch` · 10,500 steps | [Training and evaluation](../windows/drafter/coupled/) · [Active profile](../windows/drafter/coupled/active.json) | [Status](../windows/drafter/coupled/status.json) · [Ledger](../windows/drafter/coupled/ledger.jsonl) · [Chart](../windows/drafter/coupled/climb.html) |

**Which weights ship?** The C++ engine uses [`more_text`](../windows/src/guesser.bin), a drafter of the same shape that read 36% more text ([#060](../windows/experiments/060-more-text.md)). The assembly engine was accepted with `seven_all`, and its export takes that file from Git. The [trainer](TRAINER.md) estimates costs using [CUDA #055 timings](../windows/drafter/coupled/p055.json). Its winner lost the [#053 inference test](../windows/experiments/053-third-epoch.md). Keep trainer promotions separate from engine promotions. Mac embeds its own [weights](PROVENANCE.md#proposal-networks-distributed-with-the-engines). Source, the deployed weights, profiles and decisions travel with Git. Model shards, development caches, training checkpoints and generated executables stay local.

**Which Windows build is faster?** D029 recorded 311.91 decode and 2,289 prefill tok/s, #061 recorded 310.99 and 2,387, in separate sessions. On 48 varied questions with the same `more_text` weights, they wrote 258.2 against 257.9 and 268.6 against 268.0 tok/s ([#061](../windows/experiments/061-last-round.md)'s kernels, two rounds). The [D030 review](../windows/asm/derived/experiments/review-D030.md) and the [#057 judge](../windows/experiments/057-stream-weights.md) each used #055 as their opponent. Those tests cannot establish a head-to-head margin. D029 qualified as a simplification of D028. D030 and [D031](../windows/asm/derived/experiments/D031-packed-scales.md) were rejected.

## Build the selected engine

Start at the repository root with the [recorded toolchains and inputs](../REPRODUCING.md#prepare-a-measurement-machine). Check `git status -sb`, `git rev-parse HEAD` and `git worktree list` before changing anything. Coordinate with the owner and any other agents. Leave the primary checkout on `main`.

- **Mac** runs `make -C mac` on the Mac and produces `mac/build/dory`. The Mac judge lives in [bench](../bench/).
- **Windows C++/CUDA** runs `.\windows\build.cmd` in PowerShell and produces `windows/build/dory.exe`. Keep the sibling `windows/src/guesser.bin` in place. The CUDA judge lives in [windows/bench](../windows/bench/).
- **Windows ASM** runs `python -B windows/asm/derived/export.py` with NumPy, then `python -B windows/asm/derived/launch.py` for a token JSON stream. The [launcher](../windows/asm/derived/README.md) validates the model and executable. Export writes under `windows/asm/derived/build/accepted/D029/` and leaves the CUDA executable alone. Keep the full Git history for #055 at `1022f21`.

The ASM performance engine uses the compiled #055 x64 host, CUDA runtime and edited PTX. NVIDIA's assembler generates the native GPU instructions. The separate [handwritten x64/PTX study](../windows/asm/README.md#handwritten-implementation-for-study) is at [A001](../windows/asm/experiments/001-dense-format.md) (`84a8219`). Its `windows/asm/build.cmd` produces `windows/asm/build/dory.exe`.

Both Windows engines use two recurrent loops, exact greedy verification and up to 4,096 tokens. The controller drafts three, conditionally adds four and considers copied continuations. Only an exact matching prefix can advance generation. Preserve rollback, replay, long-context checks, memory headroom and the existing token and chat protocols.

## Hand off a change

1. **Choose one line of work.** Read [AGENTS](../AGENTS.md), the applicable [Windows instructions](../windows/AGENTS.md), the relevant specification, recent notes and current ledger. Check the last `merge` verdict in file order. A later rejected attempt or a higher individual speed does not replace it. Agree on one writer for the main checkout and one user of each GPU. No simultaneous judging, profiling, training or serving on that GPU.
2. **Isolate the idea.** Keep Mac and CUDA work in their own numbered branches and worktrees. Commit the prediction first. For D-series work, start from the clean `win-asm/055-best` lab, keep the separate `win-asm-control` checkout at `1022f21` and follow the [D-series rules](../windows/asm/derived/SPEC.md). Main carries the owner-approved export. The lab still owns the evaluator. Keep reporting and holdout data out of tuning.
3. **Use the correct decision.** Mac and CUDA use their own unchanged judges from the primary checkout. The [ASM evaluator](../windows/asm/derived/evaluate.py) runs from the best lab checkout. Trainer changes follow the [coupled procedure](../windows/drafter/coupled/README.md#local-commands). Check the active cost profile before continuing a trainer series. Recalibrate under a new label for a different engine. Submit any proposed deployment of new weights as its own inference experiment.
4. **Integrate only accepted code.** Check the exact tested commit, its parent and the current engine files before merging. If another agent advanced the same engine, resolve the comparison before promotion. Keep rejected branches and preserve their notes and append-only results. Never hand-edit a judge row. For an owner-approved ASM integration, copy the complete D-series record, preserve #055 as the build input and verify the new export against its accepted identities. Keep the three build paths separate.
5. **Refresh the handoff.** Update the relevant notes, ledger-generated chart and backlog. From a separate documentation checkout, pin a commit containing the results, refresh the [three previews](../REPRODUCING.md#regenerate-charts-separately), update this table and the README, and run the checks below. Report the tested hash, opponent, quality, rates, memory, verdict and unresolved issues. Keep the work local unless publishing is separately authorized.

## Check the handoff without running inference

Run these from the primary checkout with a full history. Replace `PREVIOUS_MAIN` with the actual earlier commit. The strict history check requires the rejected branches too.

```sh
python -B scripts/check_benchmark.py --strict-history --base PREVIOUS_MAIN
python -B -m unittest discover -s tests -p "test_benchmark.py"
python -B scripts/prepare_pages.py
```

On the configured Windows machine the following CPU checks use the local NumPy environment. The format test needs the pinned model and the trainer check needs the cached control run. No command here starts training or an inference judge.

```powershell
python -B windows/asm/derived/test_rules.py
python -B windows/asm/derived/test_unpack.py
python -B windows/asm/derived/test_formats.py
python -B windows/drafter/coupled/check.py
```

For a new performance claim use the [measurement protocol](METHODOLOGY.md) and the relevant judge. Historical holdout runs retain their original engine labels.
