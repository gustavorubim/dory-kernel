# Model, weights and data provenance

The inference engines use NVIDIA's source checkpoint plus a smaller trained network that proposes tokens. The baseline loads the GGUF. Reproducing inference uses the checked-in proposal networks directly. Retraining them is a separate study.

## Model inputs

| Input | Source | Pinned revision |
| --- | --- | --- |
| Source weights and tokenizer | [NVIDIA Dory 2.0 4B NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4) | `c742a9b455dc13e157115dbffad89115a73572c4` |
| Baseline weights | [NVIDIA NVFP4 GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4-GGUF) | `dcf982a8d9ff3153f8c3e4c1e6978a66cdda3e2e` |
| Baseline source | [shan18/llama.cpp](https://github.com/shan18/llama.cpp/tree/98738892f86939ae07284cf42bee617f5e3fa748) | `98738892f86939ae07284cf42bee617f5e3fa748` |

The NVIDIA model cards list OpenMDW 1.1. Review the terms for the pinned revisions before redistributing any model materials. The source weights, GGUF and baseline source are fetched separately. [Model equations](MODEL.md) credit the llama.cpp and vLLM ports used to understand the architecture.

## Proposal networks distributed with the engines

| File at the README snapshot | Origin | SHA-256 |
| --- | --- | --- |
| `mac/src/guesser.bin` | [Mac #022](../mac/experiments/022-drafter-with-memory.md), integrated in [#027](../mac/experiments/027-four-small-gains.md) | `ad2f9636a8765757d8531971bd3b3b5f0bd109d3461f4ad06562a91fa90c60a0` |
| `windows/src/guesser.bin` | [Windows #025](../windows/experiments/025-conditional-seven.md), the `seven_all` export used by [CUDA #057](../windows/experiments/057-stream-weights.md) and [ASM D029](../windows/asm/derived/experiments/D029-norm-parameters.md) | `e52f2ad260de0cdae0a2a26d57bf4d5aa15209c4eed95949cd1cf866c881c834` |

Two Windows experiment branches contain different exports at the same path. Both candidates were rejected. The [trainer review](../windows/drafter/coupled/review-025.md) explains the selection process.

| Candidate | Judged commit | SHA-256 of `windows/src/guesser.bin` |
| --- | --- | --- |
| [#044 · longer7](../windows/experiments/044-longer-seven.md) | `3d02932` | `d4b1c639736e8689b7cd8d1b2b450fde1621216d16ddc165f1611337c400a387` |
| [#053 · third_epoch](../windows/experiments/053-third-epoch.md) | `b8768f3` | `087eb2a6da057086874097c31a88914cc92fa9609617700ca24ebc13ee41ec5d` |

Metal embeds its binary at build time. CUDA loads its binary relative to the executable. The preparation code initializes parameters using Dory's embedding and output matrices. See the [earlier trainer](../windows/src/guesser/prepare.py) and the [later trainer](../windows/drafter/prepare.py). The original software license does not grant separate rights to these trained artifacts.

## Prompts and training inputs

The [evaluation file](../bench/prompts.json) contains frozen token IDs. The [original generator](../bench/make_prompts.py) drew on project documents, code and manually written questions. Its input documents have evolved. Keep the checked-in IDs to reproduce v1.

The [earlier three-proposal description](../windows/src/guesser/README.md) predates conditional extension to seven proposals in Windows #025. The earlier trainer used [project prompts](../mac/src/guess_prompts.txt), generated questions and excerpts from local Python and Git documentation. See [prompt preparation](../windows/src/guesser/make_prompts.py). The [later data pipeline](../windows/drafter/data/make_real.py) additionally drew from these sources:

| Dataset | Inputs used |
| --- | --- |
| [OpenAssistant OASST2](https://huggingface.co/datasets/OpenAssistant/oasst2) (Apache-2.0 on the dataset card) | Filtered root user messages |
| [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (CC BY-SA 3.0 on the dataset card) | Instructions and, where present, context |
| [GSM8K](https://github.com/openai/grade-school-math) | Training questions |
| [MBPP](https://github.com/google-research/google-research/tree/master/mbpp) | Programming task descriptions |

Dory generated the answers used for training. The [overlap check](../windows/drafter/clean.py) compares token sequences against the evaluation prompts. It cannot exclude paraphrases or establish independence. The trainer's 440-question evaluation set is separate from the inference holdout.

The training scripts expect local intermediate data and checkpoints. The repository does not establish exact upstream dataset revisions, every intermediate hash or a bit-for-bit training recipe. Before redistributing derived artifacts, verify those inputs, applicable terms and required notices. Consult the [training study](../windows/drafter/README.md) for the recorded experiments and the [reproduction guide](../REPRODUCING.md) for inference.
