# dory-kernel

How much faster can a single GPU generate text if it reads fewer weights per token? We built two inference engines for [NVIDIA Dory 2.0 4B NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4) from scratch. Each experiment records a prediction, a measured result and a lesson, including the ideas that failed.

**[Mac Inference · Metal](mac/experiments/chart.html)** · **[Windows Inference · CUDA](windows/experiments/chart.html)** · [Reproduce the benchmark](REPRODUCING.md) · [Measurement protocol](docs/METHODOLOGY.md)

## Inference results

On four fixed speed prompts, the latest accepted engines in the [31 December 2026 snapshot](https://github.com/gustavorubim/dory-kernel/commit/d51197e44a5b5e49bad6a541af4874bb2b52d0b6) generated **55.21 tok/s on the M4 (3.60×)** and **297.97 tok/s on the RTX 4070 (4.64×)**. Each row compares the pinned llama.cpp baseline with the accepted engine on the same machine.

| Engine | Decode (tok/s) | Prefill (tok/s) | Measured memory (GB) | Composite score | Merged / attempts |
| :--- | ---: | ---: | ---: | ---: | ---: |
| [M4 MacBook Air · Metal #027](mac/experiments/chart.html) | 15.33 → **55.21** (3.60×) | 191.38 → **219.30** (1.15×) | 5.40 → **2.71** | **5.27×** | 17 / 27 |
| [RTX 4070 · CUDA #055](windows/experiments/chart.html) | 64.15 → **297.97** (4.64×) | 1,717.59 → **2,005.88** (1.17×) | 5.13 → **2.87** | **6.46×** | 32 / 55 |

Decode measures generation speed. The [composite score](docs/METHODOLOGY.md) also rewards faster prompt processing and lower measured memory. The two platforms measure memory differently. Multipliers use unrounded measurements.

### How much does the prompt matter?

Both engines verify speculative guesses. How often those guesses match depends on the text. We reran llama.cpp alongside each engine on the speed and reserved prompts. The Mac figures come from one run. Windows shows the median rate for each engine across three runs and the ratio of those medians.

| Engine revision | Speed prompts, baseline → engine | Reserved prompts, baseline → engine |
| :--- | ---: | ---: |
| [Mac #027](docs/WINDOWS_IDEAS_ON_MAC.md) | 15.4 → 56.8 tok/s (3.69×) | 14.9 → 42.2 tok/s (2.83×) |
| [Windows #055](windows/experiments/review-20261231.md#frozen-end-measurement) | 65.50 → 298.37 tok/s (4.56×) | 65.78 → 205.64 tok/s (3.13×) |

The [three Windows runs](windows/experiments/holdout-20261231.json) ranged from 298.17 to 299.23 tok/s on the speed prompts and 204.89 to 205.84 tok/s on the reserved prompts. Each set has four prompts. Both engines use one request at a time, two recurrent loops, a 4,096-token context and 96 greedy output tokens. See [limitations and historical comparisons](docs/METHODOLOGY.md#interpreting-the-results) before extrapolating to other workloads.

## Mac Inference · Metal

[Interactive chart](mac/experiments/chart.html) · [Experiment notes](mac/experiments/) · [Ledger](mac/experiments/ledger.jsonl) · [Metal kernels](mac/src/kernels.metal)

[Mac #027](mac/experiments/027-four-small-gains.md) combined four changes that each fell short of the merge threshold alone. Together they raised the paired score **7.2%** and won all five rounds. Growing the KV cache as needed and reusing temporary buffers helped cut measured memory from 2.82 to 2.71 GB.

[![Mac inference hill climb. Decode reached 3.60× baseline with 49.9% less measured memory.](docs/figures/hill-climb-mac.svg)](mac/experiments/chart.html)

## Windows Inference · CUDA

[Interactive chart](windows/experiments/chart.html) · [Experiment notes](windows/experiments/) · [Ledger](windows/experiments/ledger.jsonl) · [CUDA kernels](windows/src/kernels.cu)

[Windows #055](windows/experiments/055-matrix-barriers.md) removed redundant synchronization in the sparse projection. The [31 December review](windows/experiments/review-20261231.md) measured a **1.66%** median paired score gain across the six accepted simplifications since #037. [#056](windows/experiments/056-host-reciprocal.md) recorded 298.42 tok/s but won only one of five paired rounds, so #055 remains the accepted engine.

[![Windows inference hill climb. Decode reached 4.64× baseline with 44.1% less measured memory.](docs/figures/hill-climb-windows.svg)](windows/experiments/chart.html)

## Explore the evidence

The previews show the snapshot above. The linked HTML charts follow the latest committed ledgers. If GitHub displays source, download the HTML and open it locally. Hover over a point or use Tab to see its measurements and verdict. The solid line follows accepted changes. Orange rings in the Mac preview mark battery runs.

- [Read the experiment history](docs/EXPERIMENTS.md) or [check the recorded results without a GPU](REPRODUCING.md#verify-the-record-without-a-gpu).
- [Understand the model](docs/MODEL.md) and [trace the weights and data sources](docs/PROVENANCE.md).
- [Contribute](CONTRIBUTING.md) · [Report a security issue](SECURITY.md) · [Cite this project](CITATION.cff) · [Software license](LICENSE) · [Attribution and exclusions](NOTICE)
