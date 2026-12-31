# 051. Use the contiguous output-head indices directly

**Branch** `win/051-head-indices`

## Before coding

**Idea A35.** The head accounts for about 7% of a four-token verification. A token's 96 groups of 32 values are contiguous. Read the linear index directly, use bounded element indices for rough weights and scores, and remove redundant token-index arithmetic. Preserve the five-bit approximation and exact fallback, token order and bar.

**Prediction.** A 3% improvement in the head would give .07 × .03 = .21% decode. Expect unchanged prefill and memory, score +0.2%. The compiler may already fold the contiguous input expression. Check outputs, logit equality and full-context memory.

**Sources.** [027](027-lean-head.md), [050](050-weight-offsets.md) and local group indexing.

## Result

**MERGE** on ad1a110, attempt 1. Median paired score change -0.02%, 1 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.439. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 297.37 | 297.02 |
| Prefill tok/s | 2011.85 | 2007.54 |
| Memory GB | 2.86799 | 2.86789 |

## Why

Each token has WIDTH / 32 blocks, so the old quotient and remainder times their strides equal one linear index. The packed arrays have at most VOCAB × 96 elements and the shortlist at most 8 × VOCAB. The wide head stack fell from 112 to 80 bytes per thread. Body stack remained higher at 272 bytes.

The two orders on 24 prompts gave 222.67 → 222.13 and 221.71 → 222.06 tok/s. At 3968 + 128 the rates changed from 179.12, 191.64 and 204.23 to 178.76, 191.35 and 204.15. Prefill changed from 2108.1, 2117.6 and 2114.0 to 2103.5, 2119.3 and 2115.8. The 16,777,216 checked logits and all generations matched. Both peaked at 2874.22 MB dedicated and 81.79 MB shared with 7722 MiB free.

## Lesson

Treat this as a cleanup. Fewer stack bytes in the head do not lower the process peak while the body sets the maximum. Three fewer lines and a paired score within the tie margin qualified for the simplification verdict.
