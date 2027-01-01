# Recovered assembly experiments

1. Resolve generic packed-weight and activation loads in dense verifier loops to global space. The source of each address is a global allocation. Check the emitted LDG and any scheduling change.
2. Try an explicit streaming cache policy on one-use weights while preserving activation reuse.
3. Inspect the 264-byte stack in the eight-row body versus eight bytes for four. Shorten live ranges where the assembler spills hot data.
4. Revisit the weight-scale address quotient with known nonnegative 32-bit indices.
5. Audit the tensor-core prefill loop for redundant unpacking. It consumes much of prompt time.

D000's 256+128 development request exercised 10 two-row, 12 three-row, 46 four-row and 3 eight-row passes. The three largest dense groups cost 32.6% of a four-row pass. Keep exact summation order, and use the unchanged judge for decisions.

- [D001](experiments/D001-global-loads.md) reject · -0.229%, 1/5. Resolving the address space did not reduce instruction count, spills or bytes requested. The change fell well short of the predicted 3.1%. Test how the cache treats the data next.

- [D002](experiments/D002-stream-weights.md) reject · 2.748%, 5/5. Bypassing allocation on dense weights consistently helped, with 15/15 paired wins across the three variants. Scales added no clear benefit over attempt 2. All three are below 3.158%. Keep the rejected branches for the owner and investigate integer address costs separately.

- [D003](experiments/D003-confirm-streaming.md) merge · 2.773%, 5/5. The fixed streaming policy won all five fresh pairs. Including its original comparison, this exact code won 10 of 10 at gains of 2.80% and 2.77%. Keeping the activation working set reusable is a better direction than generic address conversion alone.

- [D004](experiments/D004-scale-index.md) merge · 0.290%, 4/5. A simpler scale address survived, but the speed effect did not repeat. The reverse-order median was +0.032% with 3/5 wins. This is a simplification only.

- [D005](experiments/D005-load-halves.md) merge · 1.996%, 5/5. The tensor helpers now issue half as many input loads. This improved prefill by 8.18% and paired score by 2.00% with five wins. Prefill improved more than the predicted 3.1%, even though the same bytes crossed the memory interface. The instruction count alone understates the effect of the load issue rate and register scheduling.

- [D006](experiments/D006-tile-cache.md) reject · -5.357%, 0/5. The cache hint that helps decode is harmful during prefill. The tile helpers issue narrow reads that share cache sectors across lanes and nearby work. The observed regression argues for keeping these lines cacheable. No cache-hit counter was measured.

- [D007](experiments/D007-wide-nvfp4.md) merge · -0.339%, 1/5. Two adjacent NVFP4 weights fit in a single aligned read. The shorter source meets the tie rule. Prefill was effectively flat and the score moved down 0.34%, so this is a simplification only. Input loads were a better target in D005.

- [D008](experiments/D008-reciprocal.md) reject · -0.338%, 2/5. Both ways to share the quotient reduced instructions but won only two pairs apiece. General division has low leverage here. Keeping a multiplier live also increased local memory traffic on the wide path. Retain the original division.

- [D009](experiments/D009-wide-scales.md) reject · 0.308%, 4/5. Prefill rose 0.39% and 0.43% in the two orders, a fraction of the predicted 1.8%. The score crossed below parity on reversal, so there is insufficient evidence for a promotion. Test the arithmetic inside every packed weight next.

- [D010](experiments/D010-paired-unpack.md) merge · 0.356%, 5/5. The compact unpacking gives a repeatable prefill gain of 2.38% and 2.30% across the two orders. Its decode kernel was unchanged. The two score gains differ because decode moved with session conditions. Both batches won five of five. Use a same-session comparison against 055 for the cumulative result.

- [D011](experiments/D011-dual-layout.md) reject · -2.933%, 0/5. The second layout preserved exact outputs but added 172 MB and failed to improve throughput. The row kernel also has to traverse a wider input on these matrices. Keeping both layouts for more layers would multiply the memory cost without evidence of a saving. Keep the original column storage.

- The owner approved a one-time local main integration of the judged D010 commit. Main 1f10c5e adds the optional engine and 733ab82 carries its records and export support. Rebuilding on main reproduced D010's x64 code, PTX and native GPU hashes. The main build matched 240 + 128 tokens, mean KL 8.247e-8, top-1 1, gap 0, and 2,876,313,600 dedicated bytes at full context. The default 055 build stays unchanged.

- [D012](experiments/D012-activation-cache.md) reject · 0.135%, 3/5. Higher retention priority for dense activations produced no reliable gain. D003 already avoids pollution by the largest competing stream. Further work should address the unpack or issue cost of the reads.

- [D013](experiments/D013-native-fp8.md) merge · 0.401%, 5/5. The paired E4M3 decoder gave a small repeatable gain with 10 wins out of 10 and 183 fewer lines. This fell below the 1.01× forecast. The large projections still stream the same bytes. Next check the same conversion in the sparse MXFP8 path and look for a similarly exact way to process NVFP4 pairs.

- [D014](experiments/D014-fp8-tiles.md) merge · 0.172%, 4/5. The shorter implementation passed the tie rule. Its paired gain was below measured noise and prefill barely changed. Do not count it as a speedup. Replacing bit manipulation with a conversion and packed multiply merely changes which instructions the tensor tiles wait for.

- [D015](experiments/D015-nvfp4-halves.md) merge · 0.379%, 5/5. This shorter unpacker won all ten pairs. The reversed median was only +0.213%, below the 0.275% noise estimate. Keep it as a simplification. It is a good way to arrange the bits without changing a product. Check the eight-token case separately because registers live across four-input chunks there.

- [D016](experiments/D016-wide-halves.md) merge · 0.229%, 5/5. The wider loop can share the two words without growing its stack. All five pairs favored this version, but the +0.229% median remained below the measured noise floor. Record the simplification only.

- [D017](experiments/D017-sparse-pairs.md) merge · 0.589%, 5/5. The exact paired products broke 310 decode tokens/s in all ten trial processes. This was a genuine gain, +0.589% in the first order and +0.425% reversed. The 0.64% prediction was close. Use the same preservation of exact products to screen other arithmetic changes.

- [D018](experiments/D018-sparse-fp8.md) merge · -0.006%, 2/5. The new sparse FP8 path is 378 lines shorter. This small fraction of decode provided no measurable speed improvement. Retain the simplification for the pinned model only. Other weights require repeating the scale checks before use.

- [D019](experiments/D019-hoist-descriptors.md) reject · -2.181%, 0/5. Keeping every matrix pointer live made decode slower in all five pairs. The backend could overlap repeated descriptor reads with integer division in the incumbent. The larger register lifetime and different schedule cost more than those reads. Skip narrower variations until the instruction schedule changes substantially.

- [D020](experiments/D020-readonly-stream.md) reject · -0.070%, 1/5. Marking the fixed streaming weights read-only gave no reliable improvement. One pair had a slower trial, but even the other four were near a tie. D003's no-allocation policy stays in place.

- [D021](experiments/D021-fold-tile-scale.md) merge · 0.078%, 5/5. All pairs were marginally positive, but the median lay below noise. Reuse the exponent adjustment as a simplification. This reduces repeated operations while retaining the same scale range.

- [D022](experiments/D022-dense-scale.md) merge · -0.003%, 2/5. Merging the two scale multipliers gave an essentially flat paired score. It shortens the live calculation without discarding any subnormal scales. Do not claim a decode gain.

- [D023](experiments/D023-tile-spacing.md) merge · 0.115%, 5/5. Aligning the warps at row strip entry restored the prefill performance lost by deleting all waits. The simpler version won five pairs but did not clear the speed noise threshold. It demonstrates that the first wait matters much more than checking frequently inside the strip.

- [D024](experiments/D024-down-strides.md) merge · 0.146%, 4/5. The more direct addressing recovered some prefill throughput, but the score change was below the speed threshold. Keep the shorter shape-specific implementation. Other shapes require the original path.

- [D025](experiments/D025-dense-widths.md) merge · 0.170%, 4/5. The fixed widths removed enough code to qualify as a simplification, but the aggregate speed effect is below noise. The wide kernel now spills significantly more. The next target is reducing that pressure without giving up the fixed divisors.

- [D026](experiments/D026-shared-spills.md) reject · -0.080%, 2/5. Shared spills trade space with cached inputs. The eight-row variant cost throughput and the four-row head variant did not show a gain. Leave the default allocation in both.

- [Packing study](experiments/packing.md) · 82.89 MB of lossless dense-scale reduction per K=2 sweep. Measure the real decoder before building a loader path. The independent CUDA transfer in win-asm/port-055 reached +4.58% against 055.
- Revisit small operations by measuring the cost of the shared grid wait path. Keep one final acquire on successful handoff. Separate repeated polling from dependent computation. Verify register budgets.
- Direct tensor-core replacement of the wide verifier changes the summation order. A useful design must preserve 055's outputs. Repricing speculation and training or copying new drafters require separate host work. Use development inputs only.

- [D027](experiments/D027-poll-handoff.md) reject · -0.683%, 0/5. Both ways of delaying the cache invalidation lost all five pairs. The last arriving blocks need a short path even if others could spin more cheaply. Keep the original acquire load.

- [D028](experiments/D028-active-norm.md) merge · 0.285%, 5/5. Move the work check before loading per-token parameters. The predicted gain was close to the two medians, and all ten pairs favored the new placement. The active blocks still normalize identically and every inactive block participates in the same grid wait.

- [D029](experiments/D029-norm-parameters.md) merge · -0.060%, 2/5. The shorter parameter-selection code won two pairs and lost three at effectively equal speed. Keep it only as a simplification. Loading the same parameters through fewer branch paths did not repeat D028's benefit from eliminating unused traffic.

- [D030](experiments/D030-vector-replay.md) reject · -0.096%, 2/5. Reducing the number of copy jobs did not save measurable time across the whole pass. The 34 retention operations share their intervals with gating, and both versions move the same bytes. Keep the simpler original scalar copies.

- [D031](experiments/D031-packed-scales.md) reject · 0.084%, 4/5. The 3.90% NVFP4 microbenchmark gain did not transfer to the whole engine. Permuting bytes reduced the prompt loss from 1.93% to 1.07%, but the combined gain stayed below D000 noise. At 589 extra PTX lines there is no simplification case. Keep D029 and preserve both attempts for review.

- [D032](experiments/D032-prompt-rounds.md) stopped before timing. The prompt work split changed 34,413,988 of 44,040,192 raw vocabulary scores. All 336 top choices agreed, but the release check requires the raw scores to match. Keep the same reduction order in further prompt experiments.
