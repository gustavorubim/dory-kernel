# dory-kernel

**[Mac hill climb · Metal](mac/experiments/chart.html)** · **[Windows hill climb · CUDA](windows/experiments/chart.html)**

We’re building two GPU inference engines from scratch for [NVIDIA Dory 2.0 4B NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4). Both run the same model and prompts. Each has its own kernels, judge and llama.cpp baseline.

The links above and the previews below point to the interactive HTML charts. If GitHub shows the source, download the HTML file and open it in a browser. Hover over a point or focus it with Tab to see the idea, measurements and verdict.

## Inference results

As of [30 December 2026](https://github.com/gustavorubim/dory-kernel/commit/e8dbe11bbf0a37ea1029d5e0d700dd3380560dfd), each row compares that machine’s llama.cpp baseline with its latest merged engine.

| Engine | Decode (tok/s) ↑ | Prefill (tok/s) ↑ | Peak memory (GB) ↓ | Score ↑ | Merged / attempts |
| :--- | ---: | ---: | ---: | ---: | ---: |
| [M4 MacBook Air · Metal](mac/experiments/chart.html) | 15.33 → **55.21** | 191.38 → **219.30** | 5.40 → **2.71** | **5.27×** | 17 / 27 |
| [RTX 4070 · CUDA](windows/experiments/chart.html) | 64.15 → **286.55** | 1,717.59 → **1,996.42** | 5.13 → **2.87** | **6.20×** | 22 / 27 |

The solid line follows the merged engine. Rejected attempts remain visible so you can see which ideas fell short. In the previews, 1× marks each machine’s baseline and orange rings flag Mac runs on battery.

## Mac · M4 MacBook Air

[Interactive chart](mac/experiments/chart.html) · [Experiment notes](mac/experiments/) · [Ledger](mac/experiments/ledger.jsonl) · [Metal source](mac/src/)

[Mac #027](mac/experiments/027-four-small-gains.md) combined four changes that each fell short of the merge threshold on their own. Together they raised the score **7.2%** over the previous engine and won all five paired rounds. Growing the KV cache as needed and reusing temporary buffers helped cut peak memory from 2.82 to 2.71 GB.

[![Mac inference hill climb. Decode reached 3.60× baseline with 49.9% less peak memory.](docs/figures/hill-climb-mac.svg)](mac/experiments/chart.html)

## Windows · RTX 4070

[Interactive chart](windows/experiments/chart.html) · [Experiment notes](windows/experiments/) · [Ledger](windows/experiments/ledger.jsonl) · [CUDA source](windows/src/)

[Windows #027](windows/experiments/027-lean-head.md) simplified the output kernel and saved **17.1 MB** at essentially unchanged speed. [Windows #028](windows/experiments/028-body-tiles.md) tried smaller tiles in the main model layers. They reduced how often the GPU could reuse weights, and the best candidate won only one of five rounds. The judge kept #027.

[![Windows inference hill climb. Decode reached 4.47× baseline with 44.1% less peak memory.](docs/figures/hill-climb-windows.svg)](windows/experiments/chart.html)

## How the judge scores a climb

The judge measures one request at a time with two recurrent loops, a 4,096-token context and 96 greedy tokens per prompt. Decode measures generation speed and prefill measures prompt processing speed. The four fixed speed prompts can give different results from the four holdout prompts, especially when the engine can predict several tokens at once.

```text
score = (decode / baseline_decode)
      × (prefill / baseline_prefill)^0.25
      × (baseline_memory / memory)^0.50
```

Each candidate must pass the output and regression checks. The judge then compares it with the current engine over five paired rounds. A speed win requires at least four wins and a median gain above the noise threshold. Simpler code can also merge at equal speed. Both latest merges recorded 100% top-1 agreement with their golden references and a zero token gap on the benchmark.

See the [Mac protocol](SPEC.md) and [Windows protocol](windows/SPEC.md) for the gates and memory accounting. Windows uses the corrected second baseline because the first counted reclaimable file pages.

### Refresh the charts

Run these commands from the repository root after updating the ledgers. The HTML charts read the local ledgers. The README previews use the ledgers committed at `HEAD`.

```sh
python bench/chart.py
python bench/chart.py --ledger windows/experiments/ledger.jsonl
python docs/plot_hill_climbs.py --ref HEAD
```

Use `python3` if that is the name of your Python 3 executable.
