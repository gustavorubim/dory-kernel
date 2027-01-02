# 064 · Short verification passes

**Idea A43, applied to widths two and three** · Branch `win/064-short-verify` · 1 January 2027

## Before coding

[063](063-column-ranges.md) won 5/5 but its 2.3% score increase was below the Windows promotion threshold. [IDEAS](../IDEAS.md) suggests continuing from that code. Carry the same three engine files from cc193ed into a new branch based on main. Retain the existing `again2` drafter, whole-line prompt reads and short prompt column splits. The only new idea is to remove unused per-token matrix work in passes containing two or three tokens. The judge still compares the entire candidate against accepted 061.

Why try these widths first? On 40 tool development tasks, R used 1,289 two-token and 1,573 three-token proposals including the starting token, out of 12,919 passes. Only 80 used five to seven tokens. For direct answers the two short counts were 485 and 670 out of 3,199. The current body rounds up to four. Keep the four-token lane layout, coverage of weights, reduction grouping and output predicates. Compile separate bodies with just the required input reads and products in the dense and sparse matrix loops. Preserve the rest of the launch, all prompt and eight-token behavior, the scoring code and the one-token pass.

### Prediction

On tool tasks, 1,289 × 2 + 1,573 = 4,151 of the 51,676 nominal four-slot positions are unused in short passes alone. A large fraction of the time is memory traffic and unpacking shared by all positions. If 10–15% of pass time scales with token-specific accumulation and input loads, the gross saving is 0.8–1.2%. Allow 0.2% for extra code and launch overhead. Expect +0.6 to +1.0% decode versus 063 with flat prefill and nearly unchanged memory. At the midpoint the combined score ratio is about 1.023 × 1.008 = 1.031, near the 1.03158 threshold. Fewer registers may help, while a new instruction schedule or extra executable pages could erase the gain.

Before the judge, check the actual register, shared and local memory use and compare unrounded vocabulary scores with the original 063 on development inputs up to 4,096 tokens. Check greedy continuations across the boundary lengths. Never change a gate. Keep every attempt. A cost reduction on long conversations alone does not decide this benchmark.

## Result

**Merge, attempt 1** at d43c6dd against e8b7bd1. The unmodified Windows judge measured a paired score ratio of 1.031681536 and required 1.031579519. The margin above the threshold was only 0.0102 percentage points. All five pairs favored 064. The score was 7.22747.

| Metric | 061 | 064 |
|---|---:|---:|
| Median decode, tokens/s | 308.63 | 317.02 |
| Median prefill, tokens/s | 2,386.31 | 2,455.58 |
| Measured memory, GB | 2.86792 | 2.86806 |

Round decode rates for 064 were 317.54, 316.15, 317.02, 317.08 and 316.91 tokens/s. The corresponding 061 rates were 309.67, 308.63, 309.60, 308.55 and 308.08. KL was 7.96 × 10⁻⁸, top-1 agreement 100% and token gap zero. These are the official four speed prompts. The peak stayed below 318.

## Why and lesson

The [development check](https://github.com/gustavorubim/dory-kernel/tree/win/drafter-overnight/windows/drafter/overnight) compared 064 with 063 on 40 lengths through 4,096. All 51,118,080 underlying scores at 390 positions and all 865 generated IDs matched. Each new body used 128 registers per thread, a 16-byte stack and 8,320 bytes of shared memory for 512 threads. The two new variants leave the scoring kernel and conditional extension intact.

At input lengths 48, 512, 2,048 and 3,880, two-token passes improved 1.46–1.78% and three-token passes 0.97–1.16% in GPU cycles. Across all measured decode widths, the changes ranged from −0.01% to +0.43% versus 063. Most passes still need four or eight tokens, and the shorter passes still read the same weights. My prediction overstated the incremental benefit. The official gain against 061 includes earlier work on prompt scheduling and the `again2` drafter.

The important distinction for kernel tuning is between a local saving and the amount of work to which it applies. Keep the width-specific bodies because the exact combined change cleared the judge. Preserve the individual results for 062 and 063.

**Sources** · [063](063-column-ranges.md), [058](058-wide-tensor.md), the [development profiles](https://github.com/gustavorubim/dory-kernel/blob/a5a0433/windows/drafter/overnight/aggregate-C063.json) and the original 063 matrix and sparse accumulation code.
