# Ideas backlog

Ranked within each group by expected gain. "Expected" is arithmetic from [MODEL.md](MODEL.md), not measurement: predict, then find out. Update this file on `main` after every experiment.

Status: ⬜ open · 🟢 merged · 🔴 rejected · ⏸ blocked

## A. Read fewer bytes per token (breaks the bandwidth wall)

| | Idea | Expected at K=2 | You will learn |
|---|---|---|---|
| 🟢 A1 | **Native FP8 kernel.** Decode MXFP8 on the fly rather than expanding to BF16 as the baseline does. **In since 001.** | 5.50 → 3.85 GB per token | Bit tricks for number formats |
| 🟢 A2 | **Skip the zeros.** ReLU² gives exact zeros, so those columns of `down_proj` need not be read. Store it by column. Measure sparsity first. **006: +13.0%, 88% of the inputs are zero. For prompts too (012, rejected): +3.4%, prefill x1.15. Would be worth less now that 013 made the plain kernel faster.** **024: the columns that any of the words needs are listed once and divided into 20 equal shares, instead of 12 pieces for 10 cores: decode x1.03. Merged with 027.** | `down_proj` is ~0.7 GB per token; the saving is proportional to the zeros | Sparsity, data layout |
| 🟢 A3 | **Precompute loop conditioning** at load and drop its matrices. **In since 001.** | −164 MB per token (4%), −101 MB RAM | Constant folding |
| 🟢 A4 | **Drafts from the prompt.** Guess the next tokens by matching repeated text, then check several in one pass. Costs almost nothing when wrong. **010: +32.0%, about +10% on ordinary text. Smarter guessing policies gain at most 3% (simulated).** | Large for code and editing, none for new prose | Speculative decoding |
| 🟢 A7 | **Learn to guess the next words**, used together with copying. Every guess is still checked. **014: a table of likely next words, +12.1%. 016: a tiny network that reads the model's last hidden state, +6.9% on top (x1.10 on longer answers, x1.06 on the holdout).** It is right 37% of the time where the table managed 21%. 47% more training text and a network twice as wide gained 1% at most in simulation. **018: also reading the states after loop 2 and layer 44: +4.1% (rejected), then +10.6% once it had learned from varied text (messages, documents, code) instead of one-line questions. About 3% slower on the four holdout prompts, and two thirds of the gain comes from the benchmark's one summary task.** 020: a quarter more text of the same kinds gave nothing on clean test answers (stopped before judging). Next would be other kinds of text (math, short questions), tested on answers that share no phrases with the training. Passes longer than 4 tokens would give 3 to 4% at best (simulated). Boosting the current word's runners-up, or words from the recent text, adds nothing. Open: make checking 3 or 4 words cheaper. Holding 8 NVFP4 weights at a time instead of 16 saves about 1 ms of 43; sharing one zero-skipping kernel between tokens is slower. **021: trained on the PC with more text and twice as wide, +8.8%. 022: attention over earlier words, +2.7%, merged with 027. Windows compared DFlash, DFlash 2 and DSpark with it: all guess fewer words right (see [WINDOWS_IDEAS_ON_MAC.md](WINDOWS_IDEAS_ON_MAC.md)).** | Limited by how often the guesses are right | N-gram models, Medusa, EAGLE |
| 🔴 A8 | **Lossless packing of FP8 weights.** Their exponents are predictable: 6.6 of 8 bits carry information (NVFP4: 3.97 of 4, so nothing to gain). **Prototype: 7.2 bits, identical text, -100 MB, decode x1.00, prefill x0.99: about +1.5%. Too small to judge alone. 019: the scales can be packed too, exactly, for -68 MB, but passes get no faster (stopped before judging). Even without any scales, a two-token pass would only be about 1 ms faster.** | -100 MB in RAM and per token | Entropy, unpacking cost |
| 🔴 A5 | **Self-drafting.** Draft at K=1, check at K=2, reusing the input block's result. Needs GDP state rollback. **Ruled out by measurement: stopping after loop 1 of K=2 gives the final word only 7.6% of the time. Drafting with a true K=1 pass was not tried; by arithmetic it gains little, since such a pass still reads 74% of the bytes.** | At most ~1.35× with 3 perfect drafts. NVIDIA's 1.78× is for K=4. | Verification, state snapshots |
| 🟢 A6 | **Exact lm_head shortcut.** Find the top token without scoring all 131,072, with a proven bound. **009: +0.1%. The bound works (3 words left, typically), but the exact rows it checks are scattered and come back into memory. 017: +5.9% with a finer copy, 5 bits instead of 3 to 4: one word left, typically. The exact rows are read while the GPU runs the next pass.** Two further ideas are ruled out: scoring with only the upper 4 bits leaves thousands of words for the CPU, and limits per group of columns save only 20% of the exact rows. | up to −415 MB (11%) | Bounds, two-stage search |

## B. Use the bandwidth we have (towards the wall)

| | Idea | Expected | You will learn |
|---|---|---|---|
| 🟢 B1 | **NVFP4 matrix-vector kernel**: compare table lookup with bit manipulation for decoding, and half with float accumulation. **002: +42.8%. Table lookup, float.** **023: shifts and masks instead of the table, +2.3% with less code. Summing all rows in one go across the lanes (Windows 017) is not faster here: Apple's `simd_sum` is cheap.** | Most of M2's gain | The core of LLM inference |
| ⬜ B2 | **Weight layout**: interleave scales with values, and tile rows to fit a 32-wide SIMD group. | Fewer cache misses | Locality, tiling |
| 🟢 B3 | **Let the GPU run ahead.** **Partly in 015: the output head shares a batch with the layers, and the first layer starts while the CPU queues the rest.** Picking the token on the GPU would save about 0.4 ms more per pass (1%). | Removes the CPU-GPU round trip on every token | Command buffers, latency |
| 🟢 B4 | **Run independent kernels together**, and don't make the GPU wait for the CPU. **003: +2.0%, rejected. 015: +7.4%, after guessing had added many small independent kernels.** Fusing kernels (norm into its neighbours, conv into GDP) is still open: about 1% each. | Depends on the profile | Barriers, scheduling |
| 🟢 B5 | **GDP state kernel**: keep each 64-wide row in registers through decay and all three updates. **025: all answers of a token in one round, 8 rows per SIMD group. The step alone is 2.1x faster in prompts, whole prompts at most 1.5%, because it already ran beside another matrix. Merged with 027.** | The state is only ~1.5% of traffic, so the gain is in compute | Register use, SIMD reductions |
| ⬜ B7 | **Trim the spread-out overhead.** One token takes 36.8 ms in 661 kernels; memory speed alone would allow 29.5. The largest excesses: zero-skipping 1.9 ms (several rearrangements tried after 014, none faster: for sparse inputs the scales cost as many bytes as the weights), GDP state 1.1 ms, large FP8 matrices 0.7 ms. **After 024 and 025 those two are done. Small matrices wait about 4 µs each for their reads; sharing the columns among four SIMD groups wins back 0.8 µs, 0.25% of a pass (lab only). With four words, the sums across lanes cost at most 6% of the large matrices.** | 3% each at most | Finding a floor before optimising |
| ⬜ B6 | **Threadgroup size sweep** per kernel. | A few percent | How the GPU schedules work |

## C. Use less memory

| | Idea | Expected | You will learn |
|---|---|---|---|
| 🟢 C1 | **Leave the embedding table on disk**: map it and touch only the rows used. **007: +10.8% together with C2.** | −805 MB | Virtual memory, paging |
| 🟢 C2 | **Zero-copy weights**: one packed, page-aligned file mapped straight into GPU buffers. **007.** | Avoids holding weights twice | Unified memory |
| 🟢 C4 | **Reserve the KV cache as it grows** instead of for all 4,096 tokens. **026: +3.8%, of which 2.2% is memory (-104 MB) and the rest luck. The GPU gets a longer view of reserved addresses, nothing is copied. Merged with 027.** | About -108 MB in the benchmark, +1.9% score | Allocation |
| 🟢 C3 | **Reuse scratch buffers** whose lifetimes don't overlap. **026: 15 MB. What is left are 40 MB of working space and 45 MB of recurrent state, all in use.** | Tens of MB | Lifetime analysis |

## D. Faster prompt reading

Prefill processes many tokens per weight read, so it is limited by compute, not bandwidth.

| | Idea | Expected | You will learn |
|---|---|---|---|
| 🟢 D1 | **Real matrix-matrix kernel** using `simdgroup_matrix` (compiles on this M4). **005: +14.1%. 013: +7.5% by taking 32 tokens x 32 rows per SIMD group and forcing the compiler to unroll.** | Many times faster than token by token | Blocking, GEMM |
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
