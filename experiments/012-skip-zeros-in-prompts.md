# 012: skip the zeros while reading prompts too

**Idea:** A2, extended · **Branch:** `exp/012-skip-zeros-in-prompts` · **Date:** 2026-12-28

## Before coding

**Hypothesis:** 006 skips the zero inputs of `down_proj` when generating. The prompt kernel still multiplies all of them, and a profile shows `down_proj` is its slowest matrix: 10.9 ms per 256 tokens, against 8.8 ms for `up_proj`, which has exactly as many weights. That is about a quarter of the time.

**This was explored in a scratch copy before the branch existed**, so the numbers below are measurements, not a blind prediction.

**The path there** (milliseconds per 4-bit `down_proj`, 256 tokens):

| Version | Time | What it showed |
|---|---|---|
| `main`, multiplies everything | 10.9 | |
| Look for non-zeros, then add their columns | 10.6 | Skipping most of the arithmetic saved nothing |
| Pack the non-zeros to the front first | 8.9 | |
| Fetch four values and indices at a time | 5.2 | The lanes had been waiting for memory, one value after another |
| Tile of 32 rows x 256 columns | 4.4 | |

Plus 0.19 ms to pack the values. Four more variants did not help: values of 32 tokens side by side (6.4, because padding to the longest token doubled the data), lanes splitting the rows (4.3), eight values at a time (4.5) and uneven spacing between tokens (4.4).

**Prediction:** on the judge's prompts my test gives prefill x1.14. By the score formula that is +3.2%, so I expect a rejection. I am judging it to have an official number.

