# Ideas backlog

Ranked within each group by expected gain. "Expected" is arithmetic from [MODEL.md](MODEL.md), not measurement: predict, then find out. Update this file on `main` after every experiment.

Status: ⬜ open · 🟢 merged · 🔴 rejected · ⏸ blocked

## A. Read fewer bytes per token (breaks the bandwidth wall)

| | Idea | Expected at K=2 | You will learn |
|---|---|---|---|
| 🟢 A1 | **Native FP8 kernel.** Decode MXFP8 on the fly rather than expanding to BF16 as the baseline does. **In since 001.** | 5.50 → 3.85 GB per token | Bit tricks for number formats |
| 🟢 A2 | **Skip the zeros.** ReLU² gives exact zeros, so those columns of `down_proj` need not be read. Store it by column. Measure sparsity first. **006: +13.0%, 88% of the inputs are zero. For prompts too: measured x1.15 prefill, about +3.5% score, parked as too small to judge alone.** | `down_proj` is ~0.7 GB per token; the saving is proportional to the zeros | Sparsity, data layout |
| 🟢 A3 | **Precompute loop conditioning** at load and drop its matrices. **In since 001.** | −164 MB per token (4%), −101 MB RAM | Constant folding |
| 🟢 A4 | **Drafts from the prompt.** Guess the next tokens by matching repeated text, then check several in one pass. Costs almost nothing when wrong. **010: +32.0%, about +10% on ordinary text. Smarter guessing policies gain at most 3% (simulated).** | Large for code and editing, none for new prose | Speculative decoding |
| 🔴 A5 | **Self-drafting.** Draft at K=1, check at K=2, reusing the input block's result. Needs GDP state rollback. **Ruled out by measurement: stopping after loop 1 of K=2 gives the final word only 7.6% of the time. Drafting with a true K=1 pass was not tried; by arithmetic it gains little, since such a pass still reads 74% of the bytes.** | At most ~1.35× with 3 perfect drafts. NVIDIA's 1.78× is for K=4. | Verification, state snapshots |
| 🔴 A6 | **Exact lm_head shortcut.** Find the top token without scoring all 131,072, with a proven bound. **009: +0.1%. The bound works (3 words left, typically), but the exact rows it checks are scattered and come back into memory.** | up to −415 MB (11%) | Bounds, two-stage search |

## B. Use the bandwidth we have (towards the wall)

| | Idea | Expected | You will learn |
|---|---|---|---|
| 🟢 B1 | **NVFP4 matrix-vector kernel**: compare table lookup with bit manipulation for decoding, and half with float accumulation. **002: +42.8%. Table lookup, float.** | Most of M2's gain | The core of LLM inference |
| ⬜ B2 | **Weight layout**: interleave scales with values, and tile rows to fit a 32-wide SIMD group. | Fewer cache misses | Locality, tiling |
| ⬜ B3 | **Let the GPU run ahead**: pick the token on the GPU and queue the next step before the CPU has seen it. | Removes the CPU-GPU round trip on every token | Command buffers, latency |
| 🔴 B4 | **Fewer, fused dispatches**: merge norm + conditioning + activation into neighbouring kernels, and run independent ones concurrently. **003: +2.0%. Retried after 010: decode x1.022, still too small to judge alone.** | Depends on the profile | Barriers, scheduling |
| ⬜ B5 | **GDP state kernel**: keep each 64-wide row in registers through decay and all three updates. | The state is only ~1.5% of traffic, so the gain is in compute | Register use, SIMD reductions |
| ⬜ B6 | **Threadgroup size sweep** per kernel. | A few percent | How the GPU schedules work |

## C. Use less memory

| | Idea | Expected | You will learn |
|---|---|---|---|
| 🟢 C1 | **Leave the embedding table on disk**: map it and touch only the rows used. **007: +10.8% together with C2.** | −805 MB | Virtual memory, paging |
| 🟢 C2 | **Zero-copy weights**: one packed, page-aligned file mapped straight into GPU buffers. **007.** | Avoids holding weights twice | Unified memory |
| ⬜ C3 | **Reuse scratch buffers** whose lifetimes don't overlap. | Tens of MB | Lifetime analysis |

## D. Faster prompt reading

Prefill processes many tokens per weight read, so it is limited by compute, not bandwidth.

| | Idea | Expected | You will learn |
|---|---|---|---|
| 🟢 D1 | **Real matrix-matrix kernel** using `simdgroup_matrix` (compiles on this M4). **005: +14.1%.** | Many times faster than token by token | Blocking, GEMM |
| 🟢 D2 | **Skip lm_head** except for the last prompt token. **In since 001.** | Large and easy | Dead-work elimination |
| ⬜ D3 | **Chunked GDP prefill**: parallel across 96 heads, sequential in time. | Depends on the profile | Parallelising recurrences |
| 🔴 D4 | **Share work with the CPU's matrix unit** (this M4 has SME2). **011, stopped before judging: prefill x1.05. The two slow each other down.** | Unknown: they share power and memory | Heterogeneous compute |

## E. Lossy: needs the owner's approval

These change the model's answers.

| | Idea | Expected |
|---|---|---|
| ⏸ E1 | Requantise `lm_head` from 8 to 4 bits | −190 MB per token and in RAM |
| ⏸ E2 | Last-loop KV cache | −50 MB at 4,096 tokens, more at longer contexts |
| ⏸ E3 | Half-precision GDP state | −13 MB, but errors can build up over long texts |
| ⏸ E4 | Requantise from BF16 with a better recipe | Community MLX builds report lower error at a similar size. Needs an 8.25 GB download. |
