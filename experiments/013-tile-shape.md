# 013: a better tile shape for the prompt kernel

**Idea:** D1, tuning · **Branch:** `exp/013-tile-shape` · **Date:** 2026-12-28

## Before coding

**Hypothesis:** the prompt kernel does about 1,100 GMAC/s, while the GPU's arithmetic limit is near 1,900. In 005 each SIMD group multiplied 16 tokens by 32 rows, a shape picked early and never tuned. Another shape may use the hardware better.

**Explored in a scratch copy first**, so these are measurements, not a blind prediction. Milliseconds for the 12288 x 3072 4-bit matrix and 256 tokens:

| Tokens x rows per SIMD group | Tile columns | Time |
|---|---|---|
| 16 x 32 (`main`) | 64 | 8.56 |
| 16 x 32 | 128 | 8.38 |
| 24 x 16 | 128 | 7.56 |
| **32 x 16** | **128** | **7.05** |
| 32 x 16 | 64 / 256 | 7.16 / 7.00 |
| 32 x 8 | 256 | 9.00 |
| 64 x 8 | 256 | 10.52 |
| 32 x 32 | 64 | 23.46 |
| 64 x 16 | 128 | 43.29 |

**Tried on top, not used:** weights decoded already transposed (7.09), several SIMD groups sharing one tile (7.33 or worse), fetching two steps ahead (6.98), and inputs rearranged into solid blocks (6.75, but only 2% faster overall once the rearranging is counted).

**The change:** three constants. The output head now scores at most 4 tokens at a time, because the wider kernel would write past the end of a 16-token buffer. That also frees 6 MB.

**Prediction:** on the judge's prompts my test gives prefill x1.195. By the score formula that is +4.6%, or about +4.7% with the memory. That is just under the 5.3% needed, so it could go either way.

