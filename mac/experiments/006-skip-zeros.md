# 006: skip the zeros

**Idea:** A2 · **Branch:** `exp/006-skip-zeros` (built on 005) · **Date:** 2026-12-28

## Before coding

**Hypothesis:** the MLP's activation is relu², which outputs exact zeros. A zero input makes a whole column of `down_proj` irrelevant, so there is no need to read it.

**Measured first** (4 prompts, 23 tokens each): on average only **12%** of the 12,288 values are non-zero. It ranges from 2% in the first MLP layer to 20% in the looped ones. After 005, the small kernels cost under 1 ms of a 43 ms token, so reading fewer bytes is what's left.

**Change:** store `down_proj` by column, so a skipped column is a contiguous strip of memory. The scales are shared by 16 columns (32 for FP8), so they can only be skipped when all of those are zero (21% of the time). The rearranged matrices go to `models/repack/`, written once. The prompt kernel reads the same layout, so the original copy is never loaded.

**Microbenchmark** (µs per 3072×12288 FP4 matrix, on battery or shared machine):

| Non-zero | Dense, by row | Skipping, 128 rows × 16 SIMD groups | 256 × 16 | 256 × 32 |
|---|---|---|---|---|
| 4% | 226 | 58 | 38 | 42 |
| 12% | 226 | 111 | 105 | 76 |
| 20% | 218 | 151 | 156 | 105 |

**Prediction:** `down_proj` runs 33 times per token at about 250 µs (400 for the four FP8 runs). At about 80 µs each that saves 5.6 ms of 43: +15% decode. Prefill unchanged. Memory unchanged.

## Result

**Verdict:** merge · +13.0% score, won 5 of 5 rounds (on battery) · decode 22.1 → 25.1 tok/s, prefill 139 → 136, memory unchanged. The score passes 2.0.

**Was the prediction right?** Yes: predicted +15% decode, got +14%.

**Learned:**
- Look at the data, not only at the code. Nothing in the kernels hinted that 88% of these inputs are exact zeros.
- The matrix had to be stored differently before zeros could be skipped. By row, the unwanted weights sit between the wanted ones and get loaded anyway.
- Zeros need whole blocks to be useful. Only 12% of the values are non-zero, but 79% of the 16-wide blocks contain one, so almost all of the scales are still read.
