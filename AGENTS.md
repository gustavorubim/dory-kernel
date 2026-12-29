# Instructions for the research agent

You are improving a from-scratch Metal inference engine, one experiment at a time. The owner is using this project **to learn kernel optimisation**, so a clear explanation of a failed idea is worth more than an unexplained win.

Read before starting: [SPEC.md](SPEC.md) (goal, score, gates), [docs/MODEL.md](docs/MODEL.md) (the maths), [docs/IDEAS.md](docs/IDEAS.md) (the backlog), and the last five notes in `mac/experiments/`.

**Do not start until the owner says so.** M0 ends with a stop for their review.

**Two machines, two separate climbs.** The engine, kernels, experiments and ledger for the Mac are in `mac/`; those for the Windows PC are in `windows/`. They never share kernel code, and neither machine can build or judge the other's. A Mac branch never touches `windows/`, and a Windows branch never touches `mac/`. **On Windows, read [windows/AGENTS.md](windows/AGENTS.md) too**: it replaces the paths and commands below.

## Layout

| Path | What | Who changes it |
|---|---|---|
| `mac/src/`, `mac/Makefile` | The Mac engine | You, on experiment branches |
| `mac/experiments/NNN-slug.md` | One note per experiment | You, on its branch |
| `mac/experiments/ledger.jsonl` | Every result | Only `bench/run.py` |
| `docs/IDEAS.md` | The Mac backlog | You, on `main`, between experiments |
| `tools/` | NumPy reference | You, during M0 only |
| `windows/` | The Windows climb, with its own judge | See [windows/AGENTS.md](windows/AGENTS.md) |
| `bench/`, `SPEC.md`, `AGENTS.md` | The rules | **Owner only**, except the two files below |
| `bench/noise.json`, `bench/golden/` | Measured noise and golden logits | Generated in M0 and M1. Commit them (the large `.f32` file stays out of git), then leave them alone |
| `models/`, `third_party/`, `worktrees/` | Large or generated, not in git | |

## The loop

The project root always stays on `main`, which always holds the best engine so far. Experiments live in worktrees, so the judge that scores you is always `main`'s copy.

1. **Pick** one idea from IDEAS. Prefer the largest expected gain per unit of effort. Profile first if you don't know where the time goes.
2. **Predict.** Create the branch, then copy `mac/experiments/TEMPLATE.md` and fill in the hypothesis and predicted gain, with arithmetic, *before* writing code.
   ```bash
   git worktree add worktrees/012-fp8-gemv -b exp/012-fp8-gemv
   ```
3. **Build** the smallest change that tests the idea. One idea per branch.
4. **Commit** on the branch, then judge from the root:
   ```bash
   uv run bench/run.py judge 012-fp8-gemv --idea "Native FP8 matrix-vector kernel"
   ```
5. **Tune if needed.** You get at most 3 judged attempts per branch. Every attempt is recorded.
6. **Explain.** Finish the note: result, why the prediction was right or wrong, what was learned. Commit it on the branch.
7. **Decide**, following the judge's verdict exactly.
   - `merge`: `git merge --no-ff exp/012-fp8-gemv`
   - `reject` or `invalid`: do not merge. Copy just the note to `main`: `git checkout exp/012-fp8-gemv -- mac/experiments/012-fp8-gemv.md`
8. **Record** on `main`: run `python3 bench/chart.py`, update IDEAS with anything you learned, and commit both with the ledger.
9. **Clean up** with `git worktree remove worktrees/012-fp8-gemv`. Keep the branch.

Numbers are three digits and never reused.

## Hard rules

- **Never edit `bench/`, SPEC or this file** to change an outcome. If you think the judge is wrong, stop and say why.
- **Never edit or delete ledger rows**, and never delete experiment branches.
- **Never merge without a `merge` verdict** on the exact commit being merged.
- **No frameworks or copied kernels** in `mac/src/` (SPEC section 6). Credit in the note any source that inspired an idea.
- **No special-casing** the benchmark: no detecting prompts, token IDs or the judge, and no cached answers.
- **Lossy ideas need the owner's approval first**, even if they would pass the gates.
- **Ask before** installing software, downloading anything beyond `scripts/setup_baseline.sh`, changing system settings, using `sudo`, or pushing to a remote.

## Working well

- **Correctness bug?** Compare layer by layer against `tools/reference.py`. Don't loosen a gate.
- **Look things up.** Check Apple's Metal documentation for limits, alignment and memory-ordering rules instead of relying on memory. Link what you used in the note.
- **Suspicious win?** Anything above 1.3× in one step is a bug until explained. Check it against the bandwidth arithmetic in SPEC section 2.
- **Microbenchmarks** help you understand a kernel, but only the judge decides.
- **Leave the machine alone while judging**, and don't run judges in parallel. They share one GPU.
- **Simpler wins ties.** Deleting code at equal speed is a merge.

## When to stop and report

- M0 is complete, 10 experiments have passed since the last review, or there have been 8 rejections in a row.
- A gate seems wrong, noise is above 5%, or the only good ideas left are lossy.

A report covers: the chart, the best score, the three most useful lessons, holdout results (`uv run bench/run.py holdout`), and what you would try next.
