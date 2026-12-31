# D031 · Pack dense NVFP4 scales in their existing allocations

## Prediction before coding

Parent 84a09db. The D029 scale-reader study won 18/18 NVFP4 rounds at +3.902% on 17 large up projections. MXFP8 was flat. A second persistent scale buffer costs more in score than a gain on those projections alone. Store four rows of packed six-bit deltas in place with four base bytes per group of 32 columns of scale codes. This covers the three rows with overall range 64–66 in a query projection. Leave the separate sparse down format untouched.

Each 4 × 192-byte group has 384 bytes of low words, 192 bytes of upper bytes and 24 bytes of base codes, using 19 sectors versus 24. Each 4 × 16-byte adapter group has 32 + 16 + 4 bytes. One warp reads all input codes of a group before overwriting any. Pack once before the first embedding handoff and recognize a repeated address by a sentinel beyond the used data. The original host records the whole array of operations before inference, including when the first request is a trace. Update all decode widths and the prompt tile reader. Preserve the exact summation and all code bits. Add no host code or allocations.

At 12.5% of four-row cycles, up projections alone could save 0.125 × (1 - 1/1.039) = 0.47% of decode. Extending to roughly 30% of cycles with more conservative +2% for other dense NVFP4 projections gives 1 / (1 - .0047 - .175 × .0196) = 1.0082×. Expect flat memory. Extra prefill unpacking could cost 2% in prefill, for a net score of 1.0082 × .98^0.25 = 1.0031×. Check raw output before promotion. Sources are 055's Engine::record, Op and launch, the local CPU scan, the D029 scale microbenchmark and Gustavo's lossless packing suggestion.

## Attempt 1 and prediction for attempt 2

**Reject** at d819c5a65. Paired score -0.413%, 0/5 wins. Decode 312.292, prefill 2249.490, 2.868068 GB. Score 6.965268. KL 8.2470e-8, top-1 1, gap 0. Matched 240+128 tokens. Dedicated 2876313600, shared 81788928 bytes, 8000 MiB free. All pairs remain in [the ledger](ledger.jsonl).

The first implementation reconstructed all 105,136,128 dense NVFP4 scale bytes at each of four launch widths, including repeated references. A full inference comparison matched 44,040,192 raw values. In the development profile the large four-row NVFP4 projection dropped from 139k to 135k cycles, but in the timed duel total decode was flat and prefill lost 1.93%. The first version assembles each 24-bit packet from two bit extracts and a multiply-add in the inner tensor loop. Keep its exact preparation, representation and decode paths. Hoist fixed row addresses out of the prompt loop and assemble each low word and high byte with one PRMT. Saving two instructions on eight scales per four-tile step would remove 16 instructions. At 40% affected prompt work and roughly 350 instructions per step the optimistic gain is 1/(1 - .4 × 16/350) = 1.0186× prefill versus the first attempt. Expect a near tie against D029 unless moving the address arithmetic out also helps. This is the final attempt before the owner's requested handoff.

## Result

**REJECT** at d1a2295e7, attempt 2. The paired score changed by 0.084% with 4/5 wins. The one-batch speed threshold was 1.000%. Decision basis was insufficient evidence. The weighted score was 6.990425.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 312.035 | 312.837 |
| Prefill tokens/s | 2290.819 | 2266.230 |
| Counted GB | 2.868044 | 2.868019 |

Paired ratios 1.002769, 0.996893, 1.000499, 1.008711, 1.000836. The change from the frozen D000 control score was 7.659%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 12 samples the process reached 2876313600 dedicated bytes and 81788928 shared bytes, with at least 8000 MiB free. See [the ledger](ledger.jsonl).

All 44,040,192 raw FP32 values matched 055 in each version. The final medians were +0.257% decode and -1.073% prefill. Four paired wins only justify a second batch when the median exceeds the measured 0.2747% noise. The original preparation path round-tripped all 105,136,128 codes at all four widths, including repeated matrix references and re-entry. The final edit affected only the prompt reader. See [the kernel study](scale-reader.md) and [D029 against 055](review-D030.md).

## Lesson

The 3.90% NVFP4 microbenchmark gain did not transfer to the whole engine. Permuting bytes reduced the prompt loss from 1.93% to 1.07%, but the combined gain stayed below D000 noise. At 589 extra PTX lines there is no simplification case. Keep D029 and preserve both attempts for review.
