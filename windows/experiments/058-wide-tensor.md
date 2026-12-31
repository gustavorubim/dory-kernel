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

## After

**Result: stopped before the judge.** Three versions, all correct (132 positions: mean KL 3e-9, no best word differs), none faster over a whole pass. Every pass was forced to check seven guesses. The columns are thousands of cycles, summed over 4 texts.

| | 4 tokens, today | 8 tokens, today | Version 1 | Version 2 | Version 3 |
|---|---:|---:|---:|---:|---:|
| Whole pass | 24,768 | **32,332** | 45,517 | 32,792 | not faster |
| Grouped matrices | 29,812 | 35,519 | 64,120 | 35,251 | 38,190 |
| NVFP4, 12,288 x 3,072 | 12,127 | 15,640 | 30,107 | 15,557 | **13,682** |
| MXFP8, 12,288 x 3,072 | 10,261 | 10,591 | 16,567 | 10,951 | 10,697 |
| MXFP8, 3,072 x 3,072 | 8,406 | 9,787 | 11,677 | 10,005 | 9,734 |

- **Version 1** gave each lane the 16 columns that the tensor core wants, so the 4 lanes of a row asked for only 32 bytes together. Memory delivers at least 64, and half of each delivery was lost: twice the time.
- **Version 2** first asks for whole lines with a prefetch into the L2 cache. That alone repaired it (45,517 to 33,183). Cheaper unpacking brought the loop from 1,439 to 994 instructions, and that gave another 500.
- **Version 3** reads long rows like the ordinary kernel and then swaps the weights between the lanes. It wins 12.5% on the large NVFP4 matrices that run alone, and loses 7.5% where several matrices share the cores.

**Why the prediction was wrong.** I took the extra cycles of the wide pass for arithmetic. To check that, I removed all arithmetic from version 2 and only read the weights, scales and nothing else: 33,404 for the grouped matrices and 13,397 for the large NVFP4 ones. So **reading alone takes 94% and 86% of today's time**, and a perfect kernel would save at most about 1.1 million cycles of 32.3 per wide pass, 0.4 ms. That is worth less than 1% in tokens per second. I should have measured this floor before writing the kernel. It would have taken ten minutes.

**Lessons**
1. Measure the floor first: the same loop with the arithmetic removed. If it is close to today's time, no arithmetic can help.
2. The unit of a read is what all lanes of an instruction ask for together. It has to fill whole lines, or the bandwidth is halved. The four rows by eight groups of a tensor core are the wrong shape for that.
3. An instruction count is only a prediction of time if the instructions are what the warps wait for.

**What is left of the 7.6 million extra cycles of a wide pass:** matrices with sparse inputs and the output head with the first guess are about 1.0 million each, the recurrent layers 0.7. Each is small. Better guesses are worth more now.

**Sources:** [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/) for `mma`, `prefetch` and `ld.global`.
