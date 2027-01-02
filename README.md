# dory-kernel

This experimental repository uses hill climbing to make [Dory V2](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4) inference as fast as possible on a single GPU.

**[Mac · Metal](#mac-inference--metal)** · **[Windows · CUDA](#windows-inference--cuda)** · **[Windows · ASM](#windows-inference--assembly)**

[Team guide](docs/ENGINES.md) · [Trainer](docs/TRAINER.md) · [Reproduce the benchmark](REPRODUCING.md) · [Measurement protocol](docs/METHODOLOGY.md)

## Inference results

Windows CUDA through [#064](windows/experiments/064-short-verify.md) · Mac #027 · ASM D029

Each row compares the latest accepted build with the pinned llama.cpp baseline on the same machine and four fixed speed prompts. The Windows rows come from separate sessions. Use the paired reports below for direct comparisons.

| Engine | Decode (tok/s) | Prefill (tok/s) | Measured memory (GB) | Composite score | Merged / attempts |
| :--- | ---: | ---: | ---: | ---: | ---: |
| [M4 MacBook Air · Metal #027](mac/experiments/chart.html) | 15.33 → **55.21** (3.60×) | 191.38 → **219.30** (1.15×) | 5.40 → **2.71** | **5.27×** | 17 / 27 |
| [RTX 4070 · CUDA #064](windows/experiments/chart.html) | 64.15 → **317.02** (4.94×) | 1,717.59 → **2,455.58** (1.43×) | 5.13 → **2.87** | **7.23×** | 35 / 64 |
| [RTX 4070 · Assembly D029](docs/figures/hill-climb-assembly.html) | 64.15 → **311.91** (4.86×) | 1,717.59 → **2,289.46** (1.33×) | 5.13 → **2.87** | **6.99×** | 18 / 39 |

Decode measures generation speed. The [composite score](docs/METHODOLOGY.md) also rewards faster prompt processing and lower measured memory. The two platforms measure memory differently. Multipliers use unrounded measurements.

### Windows agent tasks

The [2 January report](windows/experiments/review-20270102.md) compares drafters on the same executable. On four fixed prompts the optional [I4 drafter](windows/drafter/overnight/I4.md) reached **319.02 tokens/s** on CUDA 064 and **319.17** on ASM D029. It beat `again2` in 15 of 15 pairs. These are research measurements. The official results above use the bundled drafters.

[![Four-prompt decode for every I4 and again2 pair on CUDA 064 and ASM D029](windows/drafter/overnight/speed-confirmation.png)](windows/drafter/overnight/README.md)

On 40 new simulated engineering conversations, I4 raised CUDA decode from 238.75 to **267.42 tokens/s**. All 40 got faster, and [three reached 300](windows/drafter/overnight/engineering-spread.png). With I4 fixed, the [prefix cache](windows/agentic-prefix/README.md) cut mean time to the first token on follow-ups from **400 to 142 ms**. It reuses work from earlier turns. The test excludes time spent waiting for external tools.

[![Decode by drafter and follow-up latency with and without the cache](windows/drafter/overnight/engineering.png)](windows/experiments/review-20270102.md)

The [launcher](windows/drafter/agentic/README.md#running-the-optional-tool-drafters) supports the bundled drafters, [D4](windows/drafter/agentic/README.md) and I4. Both tool-trained drafters require local inference files. The [trainer experiments](windows/drafter/capacity/README.md) also cover grouped-query and latent attention. The [correctness checks](windows/drafter/overnight/README.md#one-failed-comparison-on-reasoning) include a close decision where CUDA and ASM produced different tokens even with speculation disabled.

### Decode speed by prompt set

All three engines verify speculative guesses. How often those guesses match depends on the text. We reran llama.cpp alongside each engine on the speed and reserved prompts. The Mac figures come from one run. Windows shows the median rate for each engine across three runs and the ratio of those medians.

| Engine revision | Speed prompts, baseline → engine | Reserved prompts, baseline → engine |
| :--- | ---: | ---: |
| [Mac #027](docs/WINDOWS_IDEAS_ON_MAC.md) | 15.4 → 56.8 tok/s (3.69×) | 14.9 → 42.2 tok/s (2.83×) |
| [Windows #055](windows/experiments/review-20261231.md#frozen-end-measurement) | 65.50 → 298.37 tok/s (4.56×) | 65.78 → 205.64 tok/s (3.13×) |
| [Windows #064](windows/experiments/review-20270102.md#official-holdout) | 65.16 → 316.01 tok/s (4.85×) | 64.52 → 216.27 tok/s (3.35×) |

In the [three #064 runs](windows/experiments/holdout-20270102.json), decode ranged from 315.97 to 316.70 tok/s on the speed prompts and 216.01 to 216.67 tok/s on the reserved prompts. Each set has four prompts. Tests use one request at a time, two recurrent loops, a 4,096-token context and 96 greedy output tokens. See the [earlier #055 runs](windows/experiments/holdout-20261231.json) and [measurement limits](docs/METHODOLOGY.md#interpreting-the-results).

## Mac Inference · Metal

[Interactive chart](mac/experiments/chart.html) · [Experiment notes](mac/experiments/) · [Ledger](mac/experiments/ledger.jsonl) · [Metal kernels](mac/src/kernels.metal)

[Mac #027](mac/experiments/027-four-small-gains.md) combined four changes that each fell short of the merge threshold alone. Together they raised the paired score **7.2%** and won all five rounds. Growing the KV cache as needed and reusing temporary buffers helped cut measured memory from 2.82 to 2.71 GB.

[![Mac inference hill climb. Decode reached 3.60× baseline with 49.9% less measured memory.](docs/figures/hill-climb-mac.svg)](mac/experiments/chart.html)

## Windows Inference · CUDA

[Interactive chart](windows/experiments/chart.html) · [Experiment notes](windows/experiments/) · [Ledger](windows/experiments/ledger.jsonl) · [CUDA kernels](windows/src/kernels.cu)

[Windows #057](windows/experiments/057-stream-weights.md) brought two ideas from the assembly experiments into the standard C++/CUDA build. Streaming weights bypass L1 allocation, leaving room for reused inputs. Aligning the prompt inputs lets the GPU read 16 bytes at once. It won **5/5** pairs against [#055](windows/experiments/055-matrix-barriers.md), with a **4.07%** median score gain.

[Windows #064](windows/experiments/064-short-verify.md) skips unused matrix work when checking two or three tokens. It includes the earlier [#063](windows/experiments/063-column-ranges.md) prompt changes and `again2` drafter. It won all five pairs against [#061](windows/experiments/061-last-round.md), raising the composite score 3.168%. The 317.7 tok/s result on the [archived ASM port](https://github.com/gustavorubim/dory-kernel/blob/6a5d181/windows/asm/derived/experiments/port-063.md) is a separate experiment.

[![Windows inference hill climb through 064. The accepted engine reached 4.94 times baseline decode speed.](windows/reports/hill-climb-windows.svg)](windows/experiments/chart.html)

## Windows Inference · Assembly

[Full chart and attempt table](docs/figures/hill-climb-assembly.html) · [Build and run](windows/asm/derived/README.md) · [Ledger](windows/asm/derived/experiments/ledger.jsonl) · [PTX](windows/asm/derived/src/gpu/) · [CUDA #055 starting point](windows/experiments/055-matrix-barriers.md)

We extracted the GPU assembly (PTX) from CUDA #055, checked that rebuilding it reproduced the original GPU binary, then edited the PTX one change at a time. The C++ host and [`seven_all` drafter](docs/TRAINER.md) stayed fixed.

[![Windows assembly hill climb from CUDA #055. The plot shows the accepted path and rejected attempts through D031 on the RTX 4070.](docs/figures/hill-climb-assembly.svg)](docs/figures/hill-climb-assembly.html)

**D028** skipped parameter loads on blocks with no tokens to normalize. It generated **312.57 tok/s** and won all five paired rounds against its predecessor, then all five with the starting order reversed. **D029** simplified the loads and was accepted at **311.91 tok/s (4.86× llama.cpp)**. Its paired score was within 0.1% of D028.

The [D030 review](windows/asm/derived/experiments/review-D030.md) compared D029 directly with **CUDA #055**. Median decode rose from 298.50 to 311.88 tok/s (+4.48%) and the composite score gained 7.82% over five pairs. All 44,040,192 raw logit comparisons matched bit for bit. D030 and D031 were rejected. [D032](windows/asm/derived/experiments/D032-prompt-rounds.md) changed raw scores and stopped before timing.

## Charts and records

The [Windows preview](windows/reports/windows_preview.py) uses the CUDA ledger at 380cab1. The Mac and assembly previews use 59d1493. The assembly table includes every judged D-series attempt through D031. Open the HTML files locally or [prepare all three pages](REPRODUCING.md#view-the-interactive-charts). The solid line follows accepted changes. Orange rings in the Mac preview mark battery runs.

- [Read the experiment history](docs/EXPERIMENTS.md) or [check the recorded results without a GPU](REPRODUCING.md#verify-the-record-without-a-gpu).
- [Understand the model](docs/MODEL.md) and [trace the weights and data sources](docs/PROVENANCE.md).
- [Contribute](CONTRIBUTING.md) · [Report a security issue](SECURITY.md) · [Cite this project](CITATION.cff) · [Software license](LICENSE) · [Attribution and exclusions](NOTICE)
