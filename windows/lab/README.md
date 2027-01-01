# Lab scripts of 31 December 2026

Small scripts behind experiments 059 to 063, the assembly ports and the drafter study. They are kept as a record: some were used once, and most patch a source file as it was at that moment. The results are in the [notes](../experiments/) and in the [backlog](../IDEAS.md).

They ran in `build/climb-058/` (`kernels/`) and `build/attention/` (`drafter/`, `plots/`), which are not in git, next to copies of the engines. Copy them there to run them. Only the path of the repository was changed in the shell scripts. Other scripts of those folders are on `win/drafter-capacity`, `win/asm-last-round` and `win/063-column-ranges`.

## Kernels

| Script | What |
|---|---|
| `make.py`, `variant.py`, `patchv.py`, `mk.sh` | Copy an engine, change its kernels, build it |
| `quick.py`, `lengths.py`, `lengths_short.py` | Time engines in turns: a minute's check, and prompts of many lengths |
| `prof.py`, `profp.py`, `profp2.py` | Cycles for each kind of operation, when writing and when reading |
| `look.py`, `loop.py` | Compare raw scores; count machine instructions in a loop |
| `pairs.py`, `pairs2.py` | 059: unpack weights two at a time |
| `cuts.py` to `cuts4.py`, `port061.py` | 061: warps share the last jobs of a prompt pass |
| `lines.py`, `lines2.py` | 062: ask for whole lines of weights ahead |
| `evensplit.py` | C12, rejected: prepare the inputs in two steps that all cores share |
| `spread.py`, `overlap.py` | C14, both slower: cores start at different columns; fetch the next step's data early |
| `ahead.py` | Fetch weights ahead at different distances |
| `slot060.sh` to `slot061b.sh`, `two.py`, `three.py`, `both_checks.py` | The order in which the judge and the timings ran |
| `hold.py` | Pauses one of my own processes while something is timed |
| `duel_asm060.json` | Assembly D029 with 060's drafter, measured with the judge's functions |

## Drafter and plots

| File | What |
|---|---|
| `ext.py`, `ext2.py`, `build.json` | Add shared keys (GQA) and more heads to the training pipeline |
| `ladder_a.json`, `ladder_b.json` | The sizes that were compared |
| `chain.sh` to `chain5.sh`, `after.sh` | The order of collecting, training and timing |
| `plots/` | `11_final.png` with its script, and three versions of earlier plots |
