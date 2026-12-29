# SPEC: hill-climbing Dory2.0-4B on an M4 MacBook Air

Status: **draft for review. No engine code exists yet.** Items marked **[DECIDE]** are my defaults; change them before the loop starts.

## 1. Goal

Write an inference engine for `NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4` from scratch, with no ML framework, and improve it one kernel idea at a time until it beats the setup NVIDIA documents for Macs on both **tokens per second** and **memory**. The second goal is learning: every experiment leaves a short note explaining what happened and why.

An experiment is a branch. A fixed judge measures it against the current best. It merges only if it wins. Every attempt, including failures, goes in a ledger, and the ledger draws the hill-climb chart.

## 2. What we are up against

| | |
|---|---|
| Machine | MacBook Air 15" (Mac16,13), M4, 10-core GPU, 32 GB, macOS 27.2, **no fan** |
| Toolchain | Apple clang 21 from Command Line Tools. Xcode is not installed, so there is no offline `metal` compiler. Compiling shaders at runtime works (tested). |
| Baseline | llama.cpp fork from the model card (commit `98738892`) with NVIDIA's official NVFP4 GGUF and their documented Apple Silicon flags |
| Why not vLLM | NVIDIA lists only its own Blackwell and Hopper GPUs on Linux as supported, so it can't be measured fairly here |

The baseline really does run NVFP4 on the GPU: the fork has Metal kernels for it. NVIDIA publishes no tokens-per-second figure for Macs, so we measure it ourselves in M0.

### The bandwidth wall

To generate one token, the GPU has to read almost every weight, and the looped block once per loop. So the speed limit is roughly *memory bandwidth ÷ bytes read per token*. I measured **98 GB/s** peak GPU read speed on this machine (Apple's nominal figure is 120).

| Loops (K) | Baseline reads | Baseline limit | Our weights as shipped | Our limit |
|---|---|---|---|---|
| 1 | 3.82 GB | 26 tok/s | 2.59 GB | 38 tok/s |
| **2** | **5.50 GB** | **18 tok/s** | **3.69 GB** | **27 tok/s** |
| 4 | 8.85 GB | 11 tok/s | 5.88 GB | 17 tok/s |

These are calculated upper limits, not measurements. The gap exists because the official GGUF stores the FP8 matrices as BF16, doubling them. "Our" column excludes the embedding table (a lookup) and the loop-conditioning heads (precomputed, see [IDEAS](docs/IDEAS.md)).

What this means:
- Good kernels get us *towards* 27 tok/s at K=2. They cannot get past it.
- Getting past it means reading fewer bytes per token: skipping zeros, or checking several drafted tokens in one pass.

## 3. The score

One number, relative to the llama.cpp baseline, which is 1.0 by definition. Higher is better.

```
score = (decode / decode₀) × (prefill / prefill₀)^0.25 × (memory₀ / memory)^0.5
```

- **decode**: generated tokens per second, one request, greedy.
- **prefill**: prompt tokens per second.
- **memory**: peak memory, as defined below.

Doubling decode speed doubles the score. Halving memory multiplies it by 1.41. **[DECIDE]** the 0.25 and 0.5 weights express how much you care about each.

**Fixed workload:** K=2 loops (NVIDIA's recommended default), per-loop KV cache, 4,096-token context, the token IDs in `bench/prompts.json`. K is fixed because lowering it is a quality cut, not an optimisation. **[DECIDE]** K=2.

### Memory is measured from outside

macOS's usual "memory footprint" ignores memory-mapped files. In my test, a process whose GPU had just read 2.5 GB of weights reported a 48 MB footprint. A loop optimising that number would "win" by cheating. So the judge evicts the model files from the cache before each run, then counts:

```
memory = peak process footprint + pages of any file under models/ that are in RAM
```

Paging in only the embedding rows we use is a real saving and counts as one. Hiding weights in a mapped file does not.

## 4. Gates: a candidate must pass all of these before speed counts

| Gate | Rule | Why |
|---|---|---|
| Same model | mean KL ≤ 0.002 and top-1 agreement ≥ 98% against golden logits | Faster but wrong is not faster. For scale, NVIDIA's own NVFP4 quantisation cost a KL of 0.0205 against BF16. |
| Honest output | every generated token is within 0.1 nats of the engine's own top choice when re-scored without shortcuts | Catches speculative decoding that accepts wrong drafts |
| No collapse | none of decode, prefill or memory gets more than 10% worse | Stops one-sided trades |
| Scope | the branch only touches `mac/src/`, `mac/Makefile` and its own note | Nobody edits the judge to win |

**KL divergence** measures how far apart two sets of next-token probabilities are; 0 means identical. **Top-1 agreement** is how often both pick the same next token. **Golden logits** are the raw next-token scores from a slow, simple reference version of the model (built in M0). A **nat** is the unit of log-probability: 0.1 nats means about 10% less likely.

KL is always measured against the golden reference, never against the previous best, so small errors can't pile up across merges. The thresholds are provisional until M0 shows how much noise half precision adds.

**Lossless only by default.** Ideas that change the model's answers (requantising weights, last-loop KV) are parked in the "lossy" section of IDEAS and need your approval. **[DECIDE]**

## 5. The merge rule

This Mac has no fan, so it slows down as it heats up. Comparing today's run with yesterday's would mostly measure temperature. Instead the judge runs the current best and the candidate back to back, five rounds, swapping who goes first, each in a fresh process.

**Merge** if every gate passes, the median score ratio is ≥ 1.02 (or the noise level measured in M0, if larger), and the candidate wins at least 4 of 5 rounds.

**Merge as a simplification** if the ratio is ≥ 0.995 and the branch removes more code than it adds.

**Reject** otherwise. The branch is kept, never deleted, and still appears on the chart.

The judge refuses to run in Low Power Mode or when the machine is already hot. On battery it needs `--battery`, and the ledger row is marked (owner's decision, 2026-12-28).

## 6. Language: C++ with Metal

The hot code runs on the GPU, and Metal kernels can only be written in Metal Shading Language, which is a C++ dialect. The question is only about the host code around it.

| | For | Against |
|---|---|---|
| **C++20 + one small Objective-C++ file** ✅ | Same language family as the kernels, so structs and constants live in one shared header. Zero downloads: builds with what is already on this Mac (tested). | Manual care with memory safety |
| C | Smallest and simplest | Metal has no C API, so it needs hand-written calls into the Objective-C runtime |
| Rust | Safest host code | Needs third-party Metal bindings or a hand-written layer, kernels are still C++, and structs must be kept in sync by hand |

Rust's safety helps least here: the host code is small, and the difficult parts are on the GPU. **[DECIDE]** C++.

**"From scratch" means:** allowed are the Metal and Foundation system libraries, the C/C++ standard libraries, and CPU intrinsics. Not allowed in the engine are MLX, ggml/llama.cpp, PyTorch, Core ML, Accelerate/BLAS, Metal Performance Shaders and Metal Performance Primitives, because those are other people's kernels. Reading their source to learn is fine; pasting it is not. Python is used only for the judge, chart and reference, never in the engine.

## 7. How the engine talks to the judge

`make` in `mac/` produces `mac/build/dory`. The judge starts it and speaks JSON, one object per line:

```
$ mac/build/dory --model models/Dory2.0-4B-NVFP4 --loops 2 --ctx 4096
→ {"ready": true}
← {"op": "generate", "prompt": [1, 42, ...], "n": 96}
→ {"token": 1234}          one line per token, flushed immediately, ignoring end-of-text
→ {"done": true}
← {"op": "logits", "prompt": [...], "positions": [0, 8, ...], "out": "/path/file.f32"}
→ {"done": true}           raw little-endian float32, shape [positions, 131072]
```

The judge does its own timing, on both engines, so nobody grades their own homework. The engine may write repacked weights, but only under `models/`, where they are counted.

## 8. Milestones

**M0: trust the ruler** (setup, in order)
1. Run `scripts/setup_baseline.sh`: builds the fork and downloads the 4.64 GB GGUF.
2. Write `tools/reference.py`, a slow, plain NumPy version of the model following [docs/MODEL.md](docs/MODEL.md), and generate golden logits.
3. Cross-check it against llama.cpp: the same greedy tokens, and close top-20 probabilities. Two independent implementations agreeing is our evidence that the maths is right.
4. Measure the baseline, and commit its row.

*Done when:* the baseline is on the chart and golden logits are frozen. **Stop here for your review.**

**M1: correct before fast.** The simplest Metal engine that passes the gates. It will probably be slower than the baseline; that is the first point on the chart. Then run the judge on two identical copies to measure noise.
*Done when:* it passes the gates and the noise level is recorded.

**M2 onwards: the loop.** Take the most promising idea from IDEAS, branch, measure, decide, write it up, repeat. Rules are in [AGENTS.md](AGENTS.md).

**Targets** (to confirm after M0): first, score above 1.0. Then decode ≥ 1.5× and memory ≤ 60% of baseline. Stretch: decode ≥ 2×, which needs ideas that break the bandwidth wall.

**Budget [DECIDE]:** pause for review after every 10 experiments, or after 8 rejections in a row.

## 9. Risks

- **Heat noise looks like progress.** Mitigated by back-to-back rounds and the noise test. If noise exceeds 5%, fix that before optimising.
- **Overfitting to four prompts.** `bench/prompts.json` has a holdout set, run at each review. A gap of more than 5% between the two sets is a finding, not a detail.
- **The model is six days old.** Both the llama.cpp and vLLM ports are unmerged pull requests, so either could contain bugs. That is why M0 cross-checks. All versions are pinned.
- **Greedy decoding isn't how it is normally used** (NVIDIA recommends temperature 1.0). Greedy makes runs repeatable, but flatters speculative decoding, so report sampled speed too if that idea wins.
