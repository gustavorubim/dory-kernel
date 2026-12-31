# D004 · Drop signed rounding from MXFP8 scale indexing

## Prediction before coding

Parent 63cb2c6. The grouped matrix loop computes one scale index per eight-byte weight read as i / 4. The compiler corrects negative values before shifting. Dense i is row × (columns / 8) + min(read, reads − 1), with real rows, positive matrix dimensions and nonnegative lane indices. Even the full 131072 × 3072 projection has 50,331,648 eight-byte reads, below signed 32-bit range. Replace the four-instruction signed sequence with a logical shift at 4 + 4 + 8 sites.

D003's four-row profile gave 10.6% to the largest MXFP8 projections and around 30% in all. If saving 12 instructions in a roughly 350-instruction inner block saves 1% after memory overlap, predict 0.30% decode and score, flat prefill and memory. A 48-line removal could qualify as simplification even with no speed signal. Check each removed temporary has no other uses. Keep all weights, scale bytes, multiply and summation order intact.

Sources include D003's 256+128 development profile and Mxfp8 in the 055 kernels.

## Result

**MERGE** at cce70f747, attempt 1. The paired score changed by 0.290% with 4/5 wins. The one-batch speed threshold was 1.000%. Decision basis was simplification. The weighted score was 6.671848.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 306.813 | 307.297 |
| Prefill tokens/s | 2018.517 | 2019.798 |
| Counted GB | 2.867843 | 2.868011 |

Paired ratios 1.003035, 1.002845, 0.996926, 1.003239, 1.002901. The absolute score is 2.753% relative to the frozen D000 control. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 13 samples the process reached 2876313600 dedicated bytes and 81788928 shared bytes, with at least 7978 MiB free. See [the ledger](ledger.jsonl).

Reversed starting order also tested. Trial/parent ratios 1.000399, 0.998155, 1.002588, 0.998518, 1.000317. Median 0.032%, 3/5 wins.

Each of 16 signed rounding sequences had three intermediate registers with one consumer per temporary. Replacing the four instructions with one logical shift removed 48 PTX lines. The disassembled body shrank by 8, 8 and 16 instruction slots at widths one, four and eight. The static local load/store and floating-point counts did not change.

## Lesson

A simpler scale address survived, but the speed effect did not repeat. The reverse-order median was +0.032% with 3/5 wins. This is a simplification only.
