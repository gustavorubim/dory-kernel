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

## Attempt 1

**Verdict:** reject · +5.2% score, won 5 of 5 rounds, needed +5.3% (on mains power) · prefill 174 → 208 tok/s, memory 3.02 → 2.95 GB, answers identical

Memory fell by more than the 6 MB I can explain. I don't know why yet.

## Attempt 2

Running the same code again and hoping for a luckier number would prove nothing, so I looked for a real improvement first.

**The question:** why was 32 x 32 three times *slower* than 32 x 16? I had assumed it ran out of registers. But its totals need only 32 numbers per lane, which should fit.

**The answer:** the compiler. When a kernel holds many matrices it stops unrolling the loops over them, and the arrays then have to live in memory. Asking for unrolling explicitly fixes it:

| Tokens x rows, columns | Compiler's choice | Forced unrolling |
|---|---|---|
| 16 x 32, 128 | 8.38 | 6.73 |
| 32 x 16, 128 (attempt 1) | 7.04 | 7.02 |
| **32 x 32, 64** | 23.46 | **6.42** |
| 32 x 32, 128 | 28.21 | 6.40 |
| 64 x 16, 128 | 43.29 | 7.01 |
| 64 x 32, 128 | not run | 6.94 |

So most of the first table above measured the compiler, not the hardware. The tile goes back to 32 rows x 64 columns, as on `main`; each SIMD group now takes 32 tokens instead of 16, and the loops are unrolled.

**Why it is faster:** the main cost left is reading the inputs. Taking them away from attempt 1's shape makes it 21% faster, close to the GPU's peak rate. With 32 rows per step instead of 16, each input is read half as often.

**Prediction:** my test on the judge's prompts gives prefill x1.28. With a little memory saved, about +6.5% to +7.5%, so a merge.

## Result

**Attempt 2 verdict:** merge · +7.5% score, won 5 of 5 rounds (on mains power) · prefill 174 → 223 tok/s, memory 3.03 → 2.95 GB, decode unchanged, answers identical

**Was the prediction right?** Yes: +6.5% to +7.5% predicted, +7.5% measured. Prefill gave x1.28, as in my own test. The rest is memory, which fell by about 75 MB. Only 6 MB of that is explained.

**Learned:**
- A surprising slowdown can come from the compiler. A shape that runs three times slower than its neighbours is a reason to look at how the code was compiled before blaming the hardware.
- Ask for unrolling explicitly when a kernel keeps its totals in arrays. Registers can't be indexed by a loop variable, so a loop that isn't unrolled pushes the array out to memory.
- Re-tune old choices. The shape from 005 was picked early and cost 28% of the prompt speed for eight experiments.
