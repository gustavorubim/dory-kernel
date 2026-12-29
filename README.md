# dory-kernel

Learning GPU kernel optimisation by building a from-scratch Metal engine for [Nemotron-Labs-Dory2.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4), then letting an agent hill-climb it: one branch per idea, one fixed judge, merge only on a win.

There are two climbs, one per machine. They share the model, the maths, the prompts and the score, but no kernels:

| | Machine | GPU code | Engine | Results |
|---|---|---|---|---|
| **Mac** | M4 MacBook Air | Metal | [mac/src](mac/src) | [mac/experiments](mac/experiments), judged by `bench/run.py` |
| **Windows** | GeForce RTX 4070 | see [windows/SPEC.md](windows/SPEC.md) | [windows/src](windows/src) | [windows/experiments](windows/experiments), judged by `windows/bench/run.py` |

## Read in this order

1. [SPEC.md](SPEC.md): the goal, the score and the milestones. Look for **[DECIDE]**; those are your calls.
2. [AGENTS.md](AGENTS.md): what the agent may and may not do.
3. [docs/IDEAS.md](docs/IDEAS.md): what it will try, and what each idea teaches.
4. [docs/MODEL.md](docs/MODEL.md): the model's maths and number formats, for when you want the detail.

## See the chart

The charts are `mac/experiments/chart.html` and `windows/experiments/chart.html`. To preview the layout with made-up numbers:

```bash
python3 bench/chart.py --ledger bench/demo_ledger.jsonl && open bench/demo_ledger.html
```

## Start on a Mac

Plug in the charger, open Claude Code here, and say:

> Read AGENTS.md and do milestone M0. Stop for my review when it is done.

M0 downloads a further 4.64 GB and builds NVIDIA's documented llama.cpp fork. After reviewing its results:

> M0 looks good. Do M1, then run the loop until the next review point.

## What's in `bench/`

| File | Purpose |
|---|---|
| `run.py` | The judge: measures, checks answers, gives the verdict, writes the ledger |
| `config.json` | Every threshold and setting |
| `prompts.json` | Frozen test prompts as token IDs (made by `make_prompts.py`) |
| `chart.py` | Turns the ledger into the chart |
