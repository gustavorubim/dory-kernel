# dory-kernel

**From-scratch GPU inference for NVIDIA Dory 2.0, improved one measured experiment at a time.**

This research project implements [Nemotron-Labs-Dory2.0-4B-NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4) directly in C++ with Metal on Apple Silicon and CUDA on the RTX 4070. The two engines share the model, mathematical reference, prompts, and judging protocol, but no GPU kernels. Each optimisation is an isolated branch, evaluated against the current accepted engine and merged only if it passes the judge.

## Results

**Measured snapshot: 29 December 2026**, source commit [`fb5965c89cca`](https://github.com/gustavorubim/dory-kernel/commit/fb5965c89ccad3f342c7f6aa96a190d79c4c8feb). Latest **accepted** experiment on each machine, rather than the largest isolated speed measurement:

| Hardware | Decode, tok/s ↑ | Prefill, tok/s ↑ | Peak measured memory, GB ↓ | Composite score ↑ | Accepted / judged |
| :--- | ---: | ---: | ---: | ---: | ---: |
| RTX 4070 / CUDA | 64.15 → **197.25 (3.07×)** | 1,717.59 → **1,755.82 (+2.2%)** | 5.13 → **3.12 (−39.3%)** | **3.97×** | 11 / 12 |
| M4 MacBook Air / Metal | 15.33 → **51.73 (3.37×)** | 191.38 → **236.85 (+23.8%)** | 5.40 → **2.83 (−47.6%)** | **4.92×** | 14 / 20 |

Arrows compare each engine with its own llama.cpp baseline (not one hardware platform with the other). The latest accepted branches are [Windows #012: store less](windows/experiments/012-store-less.md) and [Mac #018: deeper guesses](mac/experiments/018-deeper-guesses.md). Both final ledger rows report 100% top-1 agreement and mean KL below 8 × 10⁻⁸ against their golden reference, with zero recorded token gap. These are finite regression checks, not a claim of global numerical equivalence.

> **Scope of these measurements:** one request, two recurrent loops (`K=2`), 4,096-token context, four frozen speed prompts and 96 generated tokens per prompt, using greedy decoding. The scores are measurements of these independent research engines, **not** results from an upstream llama.cpp patch. They are not estimates of model quality or general-purpose production throughput.

## Hill climbs

The solid line tracks the current accepted engine in chronological ledger order; a rejected measurement remains visible as a cross and does not advance the line. Each panel is normalized to its machine's own baseline: **1×** is the baseline and **lower is better only for memory**. Orange rings mark Mac battery-powered attempts, which may be affected by power and thermal conditions.

### Windows · RTX 4070

![RTX 4070 hill climb: 12 measured attempts, 11 accepted; composite score 3.97 times baseline, decode 3.07 times, prompt speed 1.02 times and memory 0.61 times.](docs/figures/hill-climb-windows.svg)

### macOS · M4 MacBook Air

![M4 MacBook Air hill climb: 20 measured attempts, 14 accepted; composite score 4.92 times baseline, decode 3.37 times, prompt speed 1.24 times and memory 0.52 times.](docs/figures/hill-climb-mac.svg)

The underlying [Windows ledger](windows/experiments/ledger.jsonl) and [Mac ledger](mac/experiments/ledger.jsonl) retain raw measurements, chronological decisions, candidate commits, paired comparison outcomes, quality checks, and rejected branches. Open the [Windows interactive chart](windows/experiments/chart.html) or [Mac interactive chart](mac/experiments/chart.html) locally for per-attempt detail.

## What the experiments teach

- **Keep the original precision compact.** Native FP8 and NVFP4 layouts reduce weight traffic, which is central to single-token decode on both memory bandwidth-limited devices.
- **Exploit exact activation zeros.** The measured Dory ReLU² down projection had roughly 88% zero inputs in the initial sample. [Mac #006](mac/experiments/006-skip-zeros.md) stores weights by column and skips exact zeros. [Windows #008](windows/experiments/008-skip-zeros.md) improved decode from 157.8 to 175.2 tok/s on the speed prompts, and from 120.0 to 133.7 tok/s on four holdout prompts (+11% in both measurements), with identical benchmark answers. This is an engine-specific result to reproduce separately before porting.
- **Specialise for the hardware.** Windows reduces launch overhead, distributes work evenly across warps, uses tensor cores where suitable, and grows caches instead of reserving all context memory upfront. The Metal implementation targets Apple Silicon SIMD groups and unified memory. See the [Windows experiment backlog](windows/IDEAS.md) and [Mac backlog](docs/IDEAS.md).
- **Treat speculation honestly.** Every guessed token is verified. Acceptance rates vary with the text: the final [Mac #018](mac/experiments/018-deeper-guesses.md) improved the paired benchmark score by 10.6% but was about 3% slower by pass counts on four holdout prompts. The main benchmark and holdout are small and must not be conflated.

## Benchmark protocol

| Component | Method |
| :--- | :--- |
| Baseline | NVIDIA-documented llama.cpp Dory fork, pinned commit [`98738892f869`](https://github.com/shan18/llama.cpp/commit/98738892f86939ae07284cf42bee617f5e3fa748), official NVFP4 GGUF, platform-specific build flags |
| Model and context | Dory 2.0 4B NVFP4 source checkpoint, two loops, per-loop KV cache, context 4,096 |
| Workload | Four fixed speed prompts; four separate holdout prompts; four quality prompts; 96 greedy generated tokens per speed prompt |
| Judge | Five paired rounds, interleaving current accepted engine and candidate; median score ratio, measured noise floor, at least four wins |
| Quality gates | Mean KL ≤ 0.002, top-1 agreement ≥ 98% against golden logits, token gap ≤ 0.1 nats; no metric regression beyond 10% versus the paired current engine; narrow branch scope |
| Memory | External measurement of process footprint and relevant resident model pages on Mac; GPU memory plus process resident pages on Windows (not a pure VRAM reading) |

The composite score is a trade-off, normalized to 1.0 for the baseline:

```text
score = (decode / baseline_decode)
      × (prefill / baseline_prefill)^0.25
      × (baseline_memory / memory)^0.50
```

The **Windows baseline is the second recorded baseline row**: 64.15 decode tok/s, 1,717.59 prefill tok/s and 5.13 GB. The first row's 9.54 GB erroneously counted reclaimable mapped file pages, so it is not used for ratios. It remains in the ledger for provenance. The platforms use the same source checkpoint but different weight storage and runtime implementations; these hardware-specific figures are not equivalent to a controlled upstream kernel A/B benchmark.

## Reproduce or inspect

Start with the specifications and experiment instructions before running anything. The baseline setup requires model downloads and building the pinned fork; follow the owner review points, and do not run concurrent benchmarks on the same GPU.

| Platform | Build / source | Benchmark / results |
| :--- | :--- | :--- |
| Apple Silicon | [Mac source](mac/src) · [Makefile](mac/Makefile) · [baseline setup](scripts/setup_baseline.sh) | [judge](bench/run.py) · [configuration](bench/config.json) · [experiments](mac/experiments) |
| Windows / CUDA 13.0 | [Windows source](windows/src) · [build.cmd](windows/build.cmd) · [Windows specification](windows/SPEC.md) | [judge](windows/bench/run.py) · [configuration](windows/bench/config.json) · [experiments](windows/experiments) |

The research workflow is one branch per idea, with prediction, implementation, judge, result, and a written lesson. Read in this order:

1. [SPEC.md](SPEC.md) — original goal, score, gates, and milestones (the ledgers are the source of actual results).
2. [AGENTS.md](AGENTS.md) and [Windows AGENTS.md](windows/AGENTS.md) — the experiment workflow and owner review points.
3. [docs/IDEAS.md](docs/IDEAS.md) and [Windows IDEAS.md](windows/IDEAS.md) — the separate optimisation backlogs.
4. [docs/MODEL.md](docs/MODEL.md) — architecture, equations, and number formats.

For the GPU engines, `make -C mac` on macOS or `windows\build.cmd` in Windows Command Prompt builds from source using the respective platform toolchain. M0's baseline downloads the pinned 4.64 GB GGUF in addition to the source checkpoint. Follow [the setup script](scripts/setup_baseline.sh) and [Windows specification](windows/SPEC.md) for details.

### Regenerate charts without rerunning inference

The checked-in static charts can be reproduced directly from the pinned ledger history using Python 3's standard library:

```bash
python3 docs/plot_hill_climbs.py --ref fb5965c89ccad3f342c7f6aa96a190d79c4c8feb
# To render a newer committed snapshot, pass a newer Git ref.
```

To regenerate the existing interactive HTML charts from the current local ledgers:

```bash
python3 bench/chart.py
python3 bench/chart.py --ledger windows/experiments/ledger.jsonl
```

On Windows, use `python` instead of `python3` if that is the installed command.

### What's in `bench/`

| File | Purpose |
| :--- | :--- |
| `run.py` | Judge: measures, checks answers, records verdict, writes the ledger |
| `config.json` | Fixed thresholds and benchmark settings |
| `prompts.json` | Frozen tokenized prompts (created by `make_prompts.py`) |
| `chart.py` | Renders the interactive ledger chart |

The two judges and their ledgers remain independent. No measurements are synthesized for the figures.
