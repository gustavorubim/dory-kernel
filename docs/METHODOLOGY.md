# Inference benchmark v1

This describes the measurements recorded by the [Mac judge](../bench/run.py) and [Windows judge](../windows/bench/run.py). The [original design](../SPEC.md) includes planning notes and provisional decisions from before the first implementation. The executable settings are in the [Mac configuration](../bench/config.json) and [Windows configuration](../windows/bench/config.json).

## Workload

The three engines run Dory 2.0 4B NVFP4 with two recurrent loops, separate KV caches per loop, a 4,096-token context and one request at a time. The baseline is the [pinned llama.cpp fork](https://github.com/shan18/llama.cpp/commit/98738892f86939ae07284cf42bee617f5e3fa748) with NVIDIA's GGUF. The custom engines load the source checkpoint directly. Weight storage, kernels and serving interfaces all differ.

The [frozen token IDs](../bench/prompts.json) define the workload. The source documents used by the original prompt generator have since changed.

| Set | Prompt lengths in tokens | Purpose |
| --- | --- | --- |
| Speed | 25, 96, 36, 1,024 | Development and merge decisions |
| Holdout | 24, 29, 34, 1,024 | Separate reporting on reserved prompts |
| Quality | 512 each, four sequences | Comparison with reference logits |

Both generation sets cover chat, code, mathematics and a long document. Each request asks for 96 greedy tokens and ignores early end-of-sequence. The separate terminal chat client can stop early.

## Timing and memory

Each timed run starts a fresh process and warms it up. The judge timestamps tokens as it receives them. The custom engine uses JSON lines over pipes. The baseline uses a streaming HTTP request to a local server with prompt caching disabled. The reported rates include interface overhead.

- **Prefill** divides total input tokens by total time from request to first output token. This includes the first token's generation. The 1,024-token request contributes about 87% of the speed set's input tokens.
- **Decode** divides 380 tokens by the sum of first-to-last token intervals across four requests. Each contributes 95 intervals. The judge pools elapsed time before dividing.
- **Mac memory** adds the process's lifetime peak physical footprint to resident pages measured at the end of the run for files over 1 MiB under `models/`. The judge requests eviction before starting. Keep unrelated model files out of that directory.
- **Windows memory** sums dedicated and shared GPU memory with the process working set. The judge trims the working set after warm-up, warms up again and takes the largest of four post-request samples. Transient peaks between samples can be missed. The second Windows baseline corrects the first reading, which included reclaimable mapped pages.

Memory uses decimal GB. Compare each engine with its own baseline. The two platforms account for memory differently.

## Correctness checks

The [NumPy reference](../tools/reference.py) produces next-token logits. The judge compares one position in eight on each quality sequence, for 256 positions in total. Mean KL divergence must be at most 0.002 nats and top-1 agreement at least 98%.

The judge also re-scores generated tokens on the **first two speed prompts**, chat and code. For each generated token it subtracts that token's log probability from the engine's highest log probability at that position. The maximum allowed gap is 0.1 nats. Mac #027, CUDA #057 and the [D029 review](../windows/asm/derived/experiments/review-D030.md) recorded 100% top-1 agreement and a zero gap on these checks. Untested positions, sampling settings and other texts can behave differently.

## Scoring and decisions

The standard rules below apply to the Mac and CUDA judges. The [D-series](../windows/asm/derived/SPEC.md) reuses the Windows metrics and correctness gates. It has a separate decision rule and [ledger](../windows/asm/derived/experiments/ledger.jsonl). Since D003, a smaller speed gain above measured noise requires confirmation with reversed starting order. A qualifying simplification may advance the series at effectively equal speed. The [D030 review](../windows/asm/derived/experiments/review-D030.md) compares the accepted D029 with the frozen #055 control. The standard Windows judge later accepted [CUDA #057](../windows/experiments/057-stream-weights.md).

Each platform's stored baseline scores 1. The absolute score uses the medians of the individual metrics.

```text
score = (decode / baseline_decode)
      × (prefill / baseline_prefill)^0.25
      × (baseline_memory / memory)^0.50
```

After the first engine passes the correctness checks, subsequent candidates face the incumbent in five paired rounds, alternating which runs first. The judge computes a score ratio within each pair and takes the median of the five ratios. Comparing the absolute scores of two ledger rows can give a different answer because the machine's speed changes between sessions.

| Check | Implemented rule |
| --- | --- |
| Regression | Candidate/incumbent decode and prefill, and incumbent/candidate memory, must each be at least 0.90 using metric medians. |
| Performance merge | Win at least four rounds and reach a median ratio of 1 plus the larger of 2% or the measured noise. |
| Simplification | After the regression check, remove more engine lines than added and reach a median ratio of at least 0.995. |
| Other outcomes | A valid candidate below both thresholds is rejected. A failed gate, build or execution can produce an invalid attempt. |

The first passing implementation on each machine had no incumbent to challenge. The two noise files record the largest absolute deviation from 1 in five paired runs of identical engines, [5.31% on Mac](../bench/noise.json) and [3.16% on Windows](../windows/bench/noise.json). The judge uses this statistic as a decision threshold. It provides no confidence interval.

### Differences from the original plan

- The [review rule](../AGENTS.md) calls for a pause above 5% noise. The Mac history continues with the measured 5.31% threshold. The recorded data alone cannot establish what review took place.
- The inverse memory ratio permits up to 11.11% growth. The [design](../SPEC.md) describes a 10% cap. Through the December snapshot, no paired candidate exceeded even 2% growth.
- The design describes a check of every generated token. The implementation limits re-scoring to two prompts as described above.

Future changes to gates or workload should receive a new protocol version. Preserve the original verdicts and report new measurements separately.

## Interpreting the results

The speed prompts are part of development. The holdout does not determine judge verdicts, but developers have examined it repeatedly, including in [Mac #016](../mac/experiments/016-learned-guesses.md). It provides a useful comparison with a different prompt mix. An independent evaluation needs fresh material.

Speculation lets one pass verify several proposed tokens. More predictable prompts can yield more accepted tokens per pass. [Mac #018](../mac/experiments/018-deeper-guesses.md) attributed much of its gain to one summary task. [Windows #025](../windows/experiments/025-conditional-seven.md) improved the paired speed score by 4.29%, yet its single-run decode on 24 varied prompts was essentially unchanged.

The Mac and CUDA ledgers preserve summary metrics, verdicts and paired win counts. They generally lack individual round timings and per-prompt outputs. The historical data therefore support recalculating absolute scores but cannot independently reproduce each paired decision or an uncertainty interval. For new evaluations, archive raw per-prompt and per-round measurements, environment details, revision IDs, power state and decoding settings alongside the summary.
