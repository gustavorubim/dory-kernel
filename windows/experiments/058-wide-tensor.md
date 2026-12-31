# 058: check five to eight tokens on the tensor cores

**Idea:** F2/A28, the 3 ms jump from four tokens to five · **Branch:** `win/058-wide-tensor` · **Date:** 2026-12-31

## Before coding

**Hypothesis:** a pass over four tokens takes about 9.15 ms and one over eight 12.6 ms, though both read the same weights. With four tokens, the large matrices already run at 85 to 95% of what this memory delivers. With eight they don't: every weight takes part in 8 ordinary multiplications instead of 4, and while a warp computes it doesn't ask for more weights. In the profile, the matrices that aren't sparse take 2.8 of the 6.7 million extra cycles.

One tensor core instruction (`mma.m16n8k16`) multiplies 16 rows x 16 columns by 16 columns x 8 tokens. That is exactly the shape of this work. By count, for 16 rows x 64 columns and 8 tokens:

| Instructions of a warp | Now | Tensor cores |
|---|---:|---:|
| Multiply and add | 256 | 16 (two halves of the input) |
| Prepare the weights | about 100 | about 80 |
| Prepare the inputs | 0 | about 68 |
| Together | about 360 | about 165 |

Prompts already work this way, with inputs split in two 16-bit halves so that almost nothing is lost. But they split all inputs in an operation of their own, and that would cost a rendezvous for each of 100 matrices. Here each warp splits the inputs as it reads them, and each core first finds the largest value of a token.

The weights keep their order in memory. Four lanes read 32 neighbouring bytes of a row, so every read still takes whole sectors, once.

**Prediction.** The dense matrices take as long with eight tokens as with four: 2.8 million cycles less, of 31.2 (-9%, about 1.1 ms). Wide passes are 17 to 19% of all passes, so that alone gives decode x1.02. A simulation on the drafter's recorded guesses says that 1 ms less, with new prices for wide passes, gives x1.021, and 1.5 ms less x1.033. Together with the prices in the same branch: **decode x1.02 to x1.03, prefill and memory x1.00**. That is below the bar of x1.0316 on its own. The sparse matrices (1.0 of the 6.7) and the output head (1.1) can move to the tensor cores in the same way.

**If I'm wrong:** the time goes to waiting for memory with too few warps rather than to arithmetic, or the shared memory for partial sums pushes the inputs out of the L1 cache.
