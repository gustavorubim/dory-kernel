# 047. Specialize dense indexing to model and adapter widths

**Branch** `win/047-dense-widths`

## Before coding

**Idea A31.** A dense projection reads 3072 columns, or 256 on the adapter up projection. The 12288-column down matrices already have a separate path. At 256 columns each warp has one piece. At 3072 it has six or twelve pieces determined by the weight format. Use constant divisors, with a host check on supported matrix shapes. Retain the partial warp for 4-bit adapter weights and all lane ordering.

**Prediction.** The exact reciprocal in [046](046-piece-quotient.md) gained +0.57% but still computed a reciprocal on every matrix. Saving an additional 150 cycles over 180 matrices is another 0.10%. Expect decode ×1.0067, prefill ×1.000, memory ×1.000, score +0.67%. Verify the model shapes, logits and full-context generations.

**Sources.** [037](037-decode-index.md), 046 and the local per-operation profiles.

## Result

**REJECT** on 0f2f9b2, attempt 1. Median paired score change +0.76%, 5 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.450. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 295.61 | 297.39 |
| Prefill tok/s | 2011.86 | 2010.78 |
| Memory GB | 2.86798 | 2.86795 |

## Why

A model-width projection uses six or twelve 32-lane pieces. An adapter up projection uses one. The host rejects unsupported dense shapes. The first version raised the eight-token stack from 280 to 296 bytes per thread. It gained 0.54% and 0.79% in two orders but added 2.1 MB at peak. Keeping the partial-warp bounds checks only for NVFP4 reduced the stack to 272 bytes. For both versions 16,777,216 logits across 26 lengths from 1 to 4096 matched exactly.

The submitted version went from 220.70 to 221.86 and 220.16 to 222.16 tok/s on 24 varied prompts. All outputs and the 1780 estimated passes matched. For the three 3968 + 128 sequences, decode went from 177.93, 190.32 and 203.56 to 178.99, 191.07 and 204.13. Prefill went from 2108.1, 2113.7 and 2111.3 to 2111.3, 2116.3 and 2112.9. Both peaked at 2874.22 MB dedicated and 81.79 MB shared with 7774 MiB free.

## Lesson

Constant divisors gave a larger paired gain than the bounded reciprocal on 046. They are alternatives for the same arithmetic. The host validation matters because a future third width could otherwise change the indexing silently. Retain the branch for review.
