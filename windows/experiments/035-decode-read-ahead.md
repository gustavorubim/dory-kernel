# 035. Read several keys ahead during decode

**Branch** `win/035-decode-read-ahead`

## Before coding

**Idea A23.** Recheck [023](023-grouped-attention.md) on the current verifier. Test whether overlapping independent KV reads, as in [014](014-read-ahead.md), can save the same latency without keeping three online softmax states. Keep the existing order of accumulation and reduction within every warp. Limit reads to valid elements of each KV page, including the partial last group with twelve warps. Test grouped and ungrouped configurations with a single lookahead rule independent of the prompt.

**Prediction.** The old grouped path recovered about 0.66 ms from 11.41 ms near 4000 tokens. At eight tokens the ungrouped path needs five rounds of work for 192 jobs on 46 cores. Allow 0.8 ms of recoverable latency near 4000 and 0.08 ms around 400. Halving that latency alone gives +3.6% at 4000 or +0.4% at 400. Decode ×1.004, prefill ×1.000, memory ×1.000, **score +0.4%**. Prefer the simpler path unless the grouped version also helps shorter histories.

**Sources.** The Windows engine and experiments 014, 023 and 033.

## Result

**REJECT** on 6376902, attempt 1. Median paired score change +0.49%, 4 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.262. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 287.61 | 289.40 |
| Prefill tok/s | 2000.14 | 1994.65 |
| Memory GB | 2.87004 | 2.86988 |

## Why

Six real0 slices (offsets 0, 21000, 47000, 82000, 110000, 153000), 128 generated tokens each, forward then reverse order. All 42 generations and estimated pass counts agreed. Changes in pooled decode relative to rebuilt main, in percent.

| Heads per job | Lookahead | 64 | 256 | 512 | 1024 | 2048 | 3072 | 3936 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 as in 023 | 1 | −0.65 | −0.31 | +0.28 | +1.00 | +3.42 | +4.75 | +7.15 |
| 1 | 2 | −0.06 | +0.13 | +0.40 | +0.81 | +2.00 | +2.89 | +3.73 |
| 1 | 4 | +0.15 | +0.28 | +0.65 | +1.44 | +2.96 | +4.21 | +5.40 |
| 1 | 8 | −0.24 | −0.14 | +0.16 | +0.86 | +2.46 | +3.82 | +5.14 |
| 3 | 2 | −0.74 | −0.34 | +0.41 | +1.38 | +4.54 | +6.47 | +9.57 |
| 3 | 4 | −0.82 | −0.38 | +0.44 | +1.53 | +4.91 | +7.23 | +10.49 |

Grouping still uses one head on single-token passes. Four reads on an individual head raised 3936-token decode from 180.29 to 190.03 tok/s. Grouping as well gave 199.20 tok/s but needed more reductions and lost on short texts. The submitted path kept one head and added 11 net lines.

## Lesson

Overlapping loads reduces latency without changing the softmax order. The benefit grows with history, while grouping also introduces fixed cost. Look for a simple way to overlap the reads as part of the existing attention loop.
