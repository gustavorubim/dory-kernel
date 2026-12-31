# dory-kernel

How much faster can a single GPU generate text if it reads fewer weights per token? This repository runs [NVIDIA Dory 2.0 4B NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4) with Metal on Mac and two Windows engines, C++/CUDA and a version with hand-edited GPU assembly. Each experiment records a prediction, a measurement and a lesson, including the ideas that failed.

**[Mac Inference · Metal](mac/experiments/chart.html)** · **[Windows Inference · CUDA](windows/experiments/chart.html)** · **[Windows Inference · Assembly](#windows-inference--assembly)**

**[Team guide to the engines and trainer](docs/ENGINES.md)** · [Reproduce the benchmark](REPRODUCING.md) · [Measurement protocol](docs/METHODOLOGY.md)

`main` carries all three accepted engines and the [seven-proposal trainer](docs/TRAINER.md) through decision 025. The trainer selected `third_epoch`. Both Windows engines still use `seven_all` because `third_epoch` lost the [end-to-end comparison](windows/experiments/053-third-epoch.md). The Mac keeps its own drafter.

## Inference results

Benchmark snapshot `59d1493de582a920c9cce3e510ae135ecfbf7339` · 31 December 2026

Each row compares the latest accepted build with the pinned llama.cpp baseline on the same machine and four fixed speed prompts. The Windows rows come from separate sessions. Use the paired reports below for direct comparisons.

| Engine | Decode (tok/s) | Prefill (tok/s) | Measured memory (GB) | Composite score | Merged / attempts |
| :--- | ---: | ---: | ---: | ---: | ---: |
| [M4 MacBook Air · Metal #027](mac/experiments/chart.html) | 15.33 → **55.21** (3.60×) | 191.38 → **219.30** (1.15×) | 5.40 → **2.71** | **5.27×** | 17 / 27 |
| [RTX 4070 · CUDA #057](windows/experiments/chart.html) | 64.15 → **303.64** (4.73×) | 1,717.59 → **2,170.99** (1.26×) | 5.13 → **2.87** | **6.71×** | 33 / 56 |
| [RTX 4070 · Assembly D029](docs/figures/hill-climb-assembly.html) | 64.15 → **311.91** (4.86×) | 1,717.59 → **2,289.46** (1.33×) | 5.13 → **2.87** | **6.99×** | 18 / 39 |

Decode measures generation speed. The [composite score](docs/METHODOLOGY.md) also rewards faster prompt processing and lower measured memory. The two platforms measure memory differently. Multipliers use unrounded measurements.

### How much does the prompt matter?

All three engines verify speculative guesses. The following comparison covers Mac #027 and the earlier CUDA #055. How often those guesses match depends on the text. We reran llama.cpp alongside each engine on the speed and reserved prompts. The Mac figures come from one run. Windows shows the median rate for each engine across three runs and the ratio of those medians.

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

[Windows #057](windows/experiments/057-stream-weights.md) brought two ideas from the assembly experiments into the standard C++/CUDA build. Streaming weights bypass L1 allocation, leaving room for reused inputs. Aligning the prompt inputs lets the GPU read 16 bytes at once. It won **5/5** pairs against [#055](windows/experiments/055-matrix-barriers.md), with a **4.07%** median score gain.

[![Windows inference hill climb. Decode reached 4.73× baseline with 44.1% less measured memory.](docs/figures/hill-climb-windows.svg)](windows/experiments/chart.html)

## Windows Inference · Assembly

[Full chart and attempt table](docs/figures/hill-climb-assembly.html) · [Build and run](windows/asm/derived/README.md) · [Ledger](windows/asm/derived/experiments/ledger.jsonl) · [PTX](windows/asm/derived/src/gpu/) · [CUDA #055 starting point](windows/experiments/055-matrix-barriers.md)

We extracted the GPU assembly (PTX) from CUDA #055, checked that rebuilding it reproduced the original GPU binary, then edited the PTX one change at a time. The C++ host and [`seven_all` drafter](docs/TRAINER.md) stayed fixed.

[![Windows assembly hill climb from CUDA #055. The plot shows the accepted path and rejected attempts through D031 on the RTX 4070.](docs/figures/hill-climb-assembly.svg)](docs/figures/hill-climb-assembly.html)

**D028** skipped parameter loads on blocks with no tokens to normalize. It generated **312.57 tok/s** and won all five paired rounds against its predecessor, then all five with the starting order reversed. **D029** simplified the loads and was accepted at **311.91 tok/s (4.86× llama.cpp)**. Its paired score was within 0.1% of D028.

The [D030 review](windows/asm/derived/experiments/review-D030.md) paired D029 directly with **CUDA #055**. Median decode rose from 298.50 to 311.88 tok/s (+4.48%) and the composite score gained 7.82% over five pairs. All 44,040,192 raw logit comparisons matched bit for bit. D030 and D031 were rejected. A paired D029 versus #057 result is still open.

## Explore the evidence

The three previews use the same Git snapshot. The Mac and CUDA HTML charts follow their ledgers. The assembly table includes every D-series attempt through D031. Open the HTML files locally or [prepare all three pages](REPRODUCING.md#view-the-interactive-charts). The solid line follows accepted changes. Orange rings in the Mac preview mark battery runs.

- [Read the experiment history](docs/EXPERIMENTS.md) or [check the recorded results without a GPU](REPRODUCING.md#verify-the-record-without-a-gpu).
- [Understand the model](docs/MODEL.md) and [trace the weights and data sources](docs/PROVENANCE.md).
- [Contribute](CONTRIBUTING.md) · [Report a security issue](SECURITY.md) · [Cite this project](CITATION.cff) · [Software license](LICENSE) · [Attribution and exclusions](NOTICE)
