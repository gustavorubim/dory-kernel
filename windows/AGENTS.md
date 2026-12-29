# Instructions for the research agent, on Windows

[The main AGENTS.md](../AGENTS.md) applies: the loop, the hard rules, and when to stop. Only the paths and commands differ.

Read first: [windows/SPEC.md](SPEC.md), [windows/IDEAS.md](IDEAS.md), [docs/MODEL.md](../docs/MODEL.md), and the last five notes in `windows/experiments/`. The Mac's notes in `mac/experiments/` are worth reading before trying the same idea here.

| On the Mac | On Windows |
|---|---|
| `mac/src/`, `mac/Makefile` | `windows/src/`, `windows/build.cmd` |
| `mac/experiments/` | `windows/experiments/` |
| `docs/IDEAS.md` | `windows/IDEAS.md` |
| `bench/run.py`, `config.json`, `noise.json`, `golden/` | the same names in `windows/bench/`, owner only |
| branch `exp/012-slug`, worktree `worktrees/012-slug` | branch `win/012-slug`, worktree `worktrees/win-012-slug` |
| `make` | `windows\build.cmd` |
| `uv run bench/run.py judge 012-slug --idea "…"` | `uv run windows/bench/run.py judge 012-slug --idea "…"` |
| `python3 bench/chart.py` | `python bench/chart.py --ledger windows/experiments/ledger.jsonl` |

Set `PYTHONUTF8=1` first. Windows experiments have their own numbers, starting at 001.

- **Never touch `mac/`, `bench/` or `docs/`** from a Windows branch. Kernels are not shared, even when an idea is.
- **Compare layer by layer** with `uv run tools/reference.py trace`, then `uv run tools/compare_trace.py C:\full\path\to\dory.exe`.
- **Leave the owner's programs alone.** Don't close anything to make room for a measurement. If the judge says the GPU is busy, say so.
- **A pass must stay far below 2 seconds.** Windows resets a GPU that doesn't answer for that long.
