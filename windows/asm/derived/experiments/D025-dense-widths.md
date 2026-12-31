# D025 · Resolve the two supported dense widths before the decode loop

## Prediction before coding

Parent a2c2093. All scanned dense matrices in the supported model have 3,072 or 256 columns. Only the dedicated sparse path receives 12,288. A group of 32 lanes therefore takes 12 or one pieces for MXFP8 and BF16 and six or one for NVFP4. Use one comparison to select the widths and replace quotient by either identity or unsigned division by the constant. The MXFP8 and BF16 lengths are multiples of 32 reads, while the narrow NVFP4 adapter has 16. Retain its partial-warp guards and leave the summation order unchanged.

Windows 047 gained 0.76% on an older engine. D008 increased register pressure with a general reciprocal. Avoid the lookup and the general division. Saving 100 cycles over nine iterations for 180 calls is 162k / 24.3M or +0.67% decode and score. Expect unchanged prefill and memory. Sources include Windows 047, D008 and the D024 shape check. Check all alignment and quotient cases against the original.

## Result

**MERGE** at 2983313c0, attempt 1. The paired score changed by 0.170% with 4/5 wins. The one-batch speed threshold was 1.000%. Decision basis was simplification. The weighted score was 6.971194.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 310.377 | 310.988 |
| Prefill tokens/s | 2290.340 | 2295.008 |
| Counted GB | 2.865844 | 2.867917 |

Paired ratios 0.990307, 1.002221, 1.001702, 1.000716, 1.004593. The change from the frozen D000 control score was 7.363%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 12 samples the process reached 2876313600 dedicated bytes and 81788928 shared bytes, with at least 8000 MiB free. See [the ledger](ledger.jsonl).

The width scan covered all dense MXFP8, NVFP4 and BF16 tensors. Quotient checks covered every n through 32768 × d including the end sentinel, for each width and format. Native code shrank by 112, 96 and 128 slots on the one-, four- and eight-row paths. Eight-row local reads rose from 101 to 129 and stores from 71 to 86. Its stack rose from 256 to 272 bytes and total counted memory by roughly 2 MB.

## Lesson

The fixed widths removed enough code to qualify as a simplification, but the aggregate speed effect is below noise. The wide kernel now spills significantly more. The next target is reducing that pressure without giving up the fixed divisors.
