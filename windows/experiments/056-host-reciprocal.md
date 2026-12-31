# 056. Prepare the dense job reciprocal once on the host

**Branch** `win/056-host-reciprocal`

## Before coding

**Idea A39.** In [046](046-piece-quotient.md) every block computed its own reciprocal to recover the job number from a piece. Supply that integer in the operation descriptor when loading the matrix. This should fit alignment padding and handle varying widths without the two fixed cases in [047](047-dense-widths.md). Use the same bounded arithmetic on decode only. Leave the prompt path unchanged.

**Prediction.** 046 gained +0.57% paired score and 047 gained +0.76%. Removing 150 cycles of reciprocal setup × 180 projections over 25 million cycles suggests another 0.11% over 046. Expect decode ×1.0068, prefill ×1.000, memory ×1.000 and score +0.68%. If the new field increases traffic it could erase that benefit. Check the descriptor size, quotient bounds, actual logits, generations and 4096-token memory. Preserve rejected results separately. If time permits, measure the frozen candidate in additional paired batches to distinguish timing noise from an opportunity below the official gate.

**Sources.** [039](039-job-bounds.md), 046, 047 and the current matrix operation descriptor.

## Result

**REJECT** on b04c417, attempt 1. Median paired score change -0.23%, 1 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.470. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 298.58 | 298.42 |
| Prefill tok/s | 2012.82 | 2007.53 |
| Memory GB | 2.86798 | 2.86787 |

## Why

The host computes UINT32_MAX / d for the d pieces per dense job. The proof is in [046](046-piece-quotient.md). Host checks agreed with division on 38,535,216 possible indices for d = 1 to 48, including the end sentinel. Both layouts kept sizeof(Op) at 176 and the weight and KV offsets at 40 and 160. With only the reciprocal the wide stack rose from 264 to 288 bytes per thread. Adding the piece count as well raised it to 296 bytes and increased measured dedicated peak by 2.10 MB for −0.10% and +0.29% decode in the two orders. Keep the smaller version for judging.

The reciprocal alone gave 238.62 → 238.01 and 237.54 → 238.08 tok/s on 48 prompts, with the same 3281 estimated passes. At 3968 + 128, decode changed from 179.52, 191.52 and 204.77 to 179.30, 191.71 and 204.48. Prefill changed from 2107.9, 2108.8 and 2108.6 to 2104.8, 2112.6 and 2106.8. Both peaked at 2874.22 MB dedicated and 81.79 MB shared, with at least 7722 MiB free. Both variants matched the baseline generations and 16,777,216 logits across 26 lengths.

After the official rejection, three separate five-pair batches with the same frozen binaries scored +0.095%, +0.031% and +0.016%. The pooled median +0.031% is comparable to +0.022% for 055 against itself. These are diagnostic measurements only.

## Lesson

The extra field was free in bytes but its load introduced a dependency and the compiled kernel needed a larger stack. The gain of 046 did not carry over to this implementation. Don't use a candidate's absolute score in isolation. This candidate scored 6.470 against an even faster control.
