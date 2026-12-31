# dory-kernel

How much faster can a single GPU generate text if it reads fewer weights per token? We built two inference engines for [NVIDIA Dory 2.0 4B NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4) from scratch. Each experiment records a prediction, a measured result and a lesson, including the ideas that failed.

**[Mac hill climb · Metal](mac/experiments/chart.html)** · **[Windows hill climb · CUDA](windows/experiments/chart.html)** · [Reproduce the benchmark](REPRODUCING.md) · [Measurement protocol](docs/METHODOLOGY.md)

## Inference results

The [30 December 2026 snapshot](https://github.com/gustavorubim/dory-kernel/commit/e8dbe11bbf0a37ea1029d5e0d700dd3380560dfd) compares each accepted engine with its own pinned llama.cpp baseline. On four fixed speed prompts, decode reached **3.60× on the M4** and **4.47× on the RTX 4070**. Both engines use speculative decoding, so the gain depends on how predictable the text is.

| Engine | Decode (tok/s) | Prefill (tok/s) | Measured memory (GB) | Composite score | Merged / attempts |
| :--- | ---: | ---: | ---: | ---: | ---: |
| [M4 MacBook Air · Metal](mac/experiments/chart.html) | 15.33 → **55.21** | 191.38 → **219.30** | 5.40 → **2.71** | **5.27×** | 17 / 27 |
| [RTX 4070 · CUDA](windows/experiments/chart.html) | 64.15 → **286.55** | 1,717.59 → **1,996.42** | 5.13 → **2.87** | **6.20×** | 22 / 27 |

The composite score rewards faster generation, faster prompt processing and lower memory use. Each platform measures memory differently. The [protocol](docs/METHODOLOGY.md) explains the formula, timing boundaries and correctness checks.

### How much does the prompt matter?

These separate, single-run comparisons used a fresh llama.cpp run on each set. The Windows result is from **#025**, two merges earlier than the Windows snapshot above.

| Engine revision | Speed prompts, baseline → engine | Reserved prompts, baseline → engine |
| :--- | ---: | ---: |
| [Mac #027](docs/WINDOWS_IDEAS_ON_MAC.md) | 15.4 → 56.8 tok/s (3.69×) | 14.9 → 42.2 tok/s (2.83×) |
| [Windows #025](windows/experiments/025-conditional-seven.md) | 65.81 → 277.02 tok/s (4.21×) | 65.78 → 189.74 tok/s (2.88×) |

Each set has four prompts. These results describe one request at a time with two recurrent loops, a 4,096-token context and 96 greedy output tokens. See [limitations and historical comparisons](docs/METHODOLOGY.md#interpreting-the-results) before extrapolating to other workloads.

## Mac · M4 MacBook Air

[Interactive chart](mac/experiments/chart.html) · [Experiment notes](mac/experiments/) · [Ledger](mac/experiments/ledger.jsonl) · [Metal kernels](mac/src/kernels.metal)

[Mac #027](mac/experiments/027-four-small-gains.md) combined four changes that each fell short of the merge threshold alone. Together they raised the paired score **7.2%** and won all five rounds. Growing the KV cache as needed and reusing temporary buffers helped cut measured memory from 2.82 to 2.71 GB.

[![Mac inference hill climb. Decode reached 3.60× baseline with 49.9% less measured memory.](docs/figures/hill-climb-mac.svg)](mac/experiments/chart.html)

## Windows · RTX 4070

[Interactive chart](windows/experiments/chart.html) · [Experiment notes](windows/experiments/) · [Ledger](windows/experiments/ledger.jsonl) · [CUDA kernels](windows/src/kernels.cu)

[Windows #027](windows/experiments/027-lean-head.md) simplified the output kernel and saved **17.1 MB** at essentially unchanged speed. In [#028](windows/experiments/028-body-tiles.md), smaller tiles reduced weight reuse. The candidate won only one of five rounds.

[![Windows inference hill climb. Decode reached 4.47× baseline with 44.1% less measured memory.](docs/figures/hill-climb-windows.svg)](windows/experiments/chart.html)

## Explore the evidence

The previews show the snapshot above. The linked HTML charts follow the latest committed ledgers. If GitHub displays source, download the HTML and open it locally. Hover over a point or use Tab to see its measurements and verdict. The solid line follows accepted changes. Orange rings in the Mac preview mark battery runs.

- [Read the experiment history](docs/EXPERIMENTS.md) or [check the recorded results without a GPU](REPRODUCING.md#verify-the-record-without-a-gpu).
- [Understand the model](docs/MODEL.md) and [trace the weights and data sources](docs/PROVENANCE.md).
- [Contribute](CONTRIBUTING.md) · [Report a security issue](SECURITY.md) · [Cite this project](CITATION.cff) · [Software license](LICENSE) · [Attribution and exclusions](NOTICE)
