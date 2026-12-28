# Ideas backlog

Ranked within each group by expected gain. "Expected" is arithmetic from [MODEL.md](MODEL.md), not measurement: predict, then find out. Update this file on `main` after every experiment.

Status: ⬜ open · 🟢 merged · 🔴 rejected · ⏸ blocked

## A. Read fewer bytes per token (breaks the bandwidth wall)

| | Idea | Expected at K=2 | You will learn |
|---|---|---|---|
| ⬜ A1 | **Native FP8 kernel.** Decode MXFP8 on the fly rather than expanding to BF16 as the baseline does. | 5.50 → 3.85 GB per token | Bit tricks for number formats |
| ⬜ A2 | **Skip the zeros.** ReLU² gives exact zeros, so those columns of `down_proj` need not be read. Store it by column. Measure sparsity first. | `down_proj` is ~0.7 GB per token; the saving is proportional to the zeros | Sparsity, data layout |
| ⬜ A3 | **Precompute loop conditioning** at load and drop its matrices. | −164 MB per token (4%), −101 MB RAM | Constant folding |
| ⬜ A4 | **Drafts from the prompt.** Guess the next tokens by matching repeated text, then check several in one pass. Costs almost nothing when wrong. | Large for code and editing, none for new prose | Speculative decoding |
| ⬜ A5 | **Self-drafting.** Draft at K=1, check at K=2, reusing the input block's result. Needs GDP state rollback. | At most ~1.35× with 3 perfect drafts. NVIDIA's 1.78× is for K=4. | Verification, state snapshots |
| ⬜ A6 | **Exact lm_head shortcut.** Find the top token without scoring all 131,072, with a proven bound. | up to −415 MB (11%) | Bounds, two-stage search |

## B. Use the bandwidth we have (towards the wall)

| | Idea | Expected | You will learn |
|---|---|---|---|
| ⬜ B1 | **NVFP4 matrix-vector kernel**: compare table lookup with bit manipulation for decoding, and half with float accumulation. | Most of M2's gain | The core of LLM inference |
| ⬜ B2 | **Weight layout**: interleave scales with values, and tile rows to fit a 32-wide SIMD group. | Fewer cache misses | Locality, tiling |
| ⬜ B3 | **Let the GPU run ahead**: pick the token on the GPU and queue the next step before the CPU has seen it. | Removes the CPU-GPU round trip on every token | Command buffers, latency |
| ⬜ B4 | **Fewer, fused dispatches**: merge norm + conditioning + activation into neighbouring kernels, and run independent ones concurrently. | Depends on the profile | Barriers, scheduling |
| ⬜ B5 | **GDP state kernel**: keep each 64-wide row in registers through decay and all three updates. | The state is only ~1.5% of traffic, so the gain is in compute | Register use, SIMD reductions |
| ⬜ B6 | **Threadgroup size sweep** per kernel. | A few percent | How the GPU schedules work |

## C. Use less memory

| | Idea | Expected | You will learn |
|---|---|---|---|
| ⬜ C1 | **Leave the embedding table on disk**: map it and touch only the rows used. | −805 MB | Virtual memory, paging |
| ⬜ C2 | **Zero-copy weights**: one packed, page-aligned file mapped straight into GPU buffers. | Avoids holding weights twice | Unified memory |
| ⬜ C3 | **Reuse scratch buffers** whose lifetimes don't overlap. | Tens of MB | Lifetime analysis |

## D. Faster prompt reading

Prefill processes many tokens per weight read, so it is limited by compute, not bandwidth.

| | Idea | Expected | You will learn |
|---|---|---|---|
| ⬜ D1 | **Real matrix-matrix kernel** using `simdgroup_matrix` (compiles on this M4). | Many times faster than token by token | Blocking, GEMM |
| ⬜ D2 | **Skip lm_head** except for the last prompt token. | Large and easy | Dead-work elimination |
| ⬜ D3 | **Chunked GDP prefill**: parallel across 96 heads, sequential in time. | Depends on the profile | Parallelising recurrences |
| ⬜ D4 | **Share work with the CPU's matrix unit** (this M4 has SME2). | Unknown: they share power and memory | Heterogeneous compute |

## E. Lossy: needs the owner's approval

These change the model's answers.

| | Idea | Expected |
|---|---|---|
| ⏸ E1 | Requantise `lm_head` from 8 to 4 bits | −190 MB per token and in RAM |
| ⏸ E2 | Last-loop KV cache | −50 MB at 4,096 tokens, more at longer contexts |
| ⏸ E3 | Half-precision GDP state | −13 MB, but errors can build up over long texts |
| ⏸ E4 | Requantise from BF16 with a better recipe | Community MLX builds report lower error at a similar size. Needs an 8.25 GB download. |
