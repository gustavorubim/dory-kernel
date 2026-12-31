# 036. Share the attention loop across decode and prefill

**Branch** `win/036-shared-attention`

## Before coding

**Idea A24.** [035](035-decode-read-ahead.md) improved long contexts by loading four keys and values in advance. [014](014-read-ahead.md) already uses this pattern in attention_many. Generalize that routine to one, two or four queries in decode and eight in prefill. Retain the online softmax normalization for decode, prompt normalization for prefill, and the reduction order. The existing sums_of_lanes handles a power of two of queries. Guard every read at page boundaries since twelve warps on the eight-token verifier do not divide 256.

**Prediction.** Removing the second attention loop should save roughly 35 source lines. The single-query version should deliver much of 035's measured +5.4% near 4k and +0.49% on the judge. Reusing each read for two queries may help when 48 blocks can stay busy, but fewer jobs can hurt. At a 10 ms pass, saving 0.05 ms from overlapped loads and spending 0.02 ms in extra shuffles predicts decode ×1.003, prefill ×1.000, memory ×1.000 and **score +0.3%**. Confirm on mixed contexts, then judge the simplest competitive case.

**Sources.** The existing local attention functions, sums_of_lanes from [017](017-lean-kernels.md), [023](023-grouped-attention.md) and [035](035-decode-read-ahead.md).

## Result

**MERGE** on aa592f8, attempt 1. Median paired score change +0.33%, 5 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.267. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 288.17 | 289.07 |
| Prefill tok/s | 2005.24 | 2010.54 |
| Memory GB | 2.86996 | 2.86992 |

## Why

Same six slices and two alternating orders as [035](035-decode-read-ahead.md). All 42 generations and pass counts agreed. Change in decode from the rebuilt baseline, in percent. The first two columns are the number of tokens per query group in the four- and eight-token kernels. One-token decode always takes one query, prefill eight.

| Four | Eight | Ahead | 64 | 256 | 512 | 1024 | 2048 | 3072 | 3936 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 4 | +0.01 | +0.24 | +0.37 | +0.94 | +2.06 | +3.15 | +3.83 |
| 1 | 2 | 4 | −0.03 | +0.15 | +0.56 | +1.20 | +2.93 | +4.03 | +5.02 |
| 2 | 2 | 4 | −0.46 | +0.06 | +0.67 | +1.61 | +4.10 | +6.01 | +8.02 |
| 1 | 4 | 4 | −0.21 | +0.09 | +0.38 | +1.09 | +2.92 | +4.25 | +5.72 |
| 2 | 4 | 4 | −0.57 | −0.10 | +0.39 | +1.48 | +4.09 | +6.15 | +8.36 |
| 2 | 4 | 2 | −0.19 | +0.15 | +0.57 | +1.46 | +3.47 | +5.28 | +6.98 |

Two queries in both verifier kernels raised 3936-token throughput from 180.15 to 194.60 tok/s. The eight-token body used 296 stack bytes per thread versus 312 with four queries. The same group size makes dispatch simpler. The shared loop bounds every read within its partial page and retains each path's normalization rule.

## Lesson

A second implementation had concealed that the two paths can share the reduction, memory traversal and most of the softmax. Removing 33 net lines delivered both a maintenance benefit and faster long histories. At very short histories there is less to share and the extra coordination can cost speed.
