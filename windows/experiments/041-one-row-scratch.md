# 041. Specialize resumed drafting and its scratch for one row

**Branch** `win/041-one-row-scratch`

## Before coding

**Idea A7.** [040](040-resume-drafter.md) gained 0.85% by running the resumed steps in their own kernel. All draft steps after the first query handle exactly one accepted row. They still carry loops and memory strides for eight. Use a single 512-thread row throughout those steps. Keep the head's eight input rows and initial notes. Compact the partial sums, attention summaries, output and probability buffers to one row per core.

**Prediction.** On [037 timings](../drafter/coupled/p037.json) three guesses plus occasional extension cost .222 + .168 × .242 = .263 ms. Saving 25% recovers .066 ms per 10.06 ms pass, or +0.66%. Seven unused copies of 46 × (512 + 66) floats alone occupy .74 MB. Expect decode ×1.0066, unchanged prefill and about 0.7 MB less memory, score +0.68%. Check exact generated outputs and full context. Keep the synchronization and vocabulary reduction from 040.

**Sources.** Windows [026](026-draft-one-row.md), 040 and the 037 timing sweep.

## Result

**MERGE** on dd8f3f9, attempt 1. Median paired score change +0.87%, 5 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.417. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 293.60 | 295.72 |
| Prefill tok/s | 2004.39 | 2015.02 |
| Memory GB | 2.86799 | 2.86797 |

## Why

The dedicated launch from [040](040-resume-drafter.md) uses one thread per feature. The head still computes all candidate rows. Once verification selects one, every attention head, partial sum and vocabulary reduction now works on that row alone. This removes the token loops and unused scratch strides. The inter-block rendezvous already begins with a block barrier, so the resumed steps can rely on it. The final write completes before the host reads the output.

Compared on 18 fresh and 18 real1 prompts with 160 generated tokens each. Decode in the two orders moved from 230.19 to 231.30 and 229.52 to 231.36 tok/s. The same 2523 passes produced identical outputs. The first long-context harness lacked enough tokens. With the same input pool as the 037 profile, all three full 3968 + 128 sequences matched. Decode went from 177.08, 189.10 and 202.53 to 178.51, 190.42 and 203.77 tok/s. Prefill went from 2116.7, 2118.5 and 2115.7 to 2118.7, 2120.3 and 2116.7 tok/s. Peak sampled dedicated memory decreased from 2876.31 to 2874.22 MB, shared was 81.79 MB in both cases, and minimum board free memory was 7773 and 7775 MiB. Allocator granularity and sampling affect the observed difference. The judge's median difference was only −0.03 MB.

## Lesson

040 showed a repeatable gain, but introduced an extra dispatch path. Using the single-row invariant across the entire resumed computation also removed more old code than the dedicated kernel added. The judge accepted this simplification with the original thresholds.
