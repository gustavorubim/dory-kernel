# 052. Skip cross-warp reductions for single-piece projections

**Branch** `win/052-whole-jobs`

## Before coding

**Idea A36.** The 256-column adapter up projection is a single piece at all three weight formats. Every warp owns complete jobs, so its sums are final. Avoid the two shared-memory barriers and the reduction path after the loop. The operation still uses the grid-wide rendezvous before its output is consumed. The path never touches shared memory in this case.

**Prediction.** About 32 adapter up projections cost 16–18 thousand cycles each on four tokens. Saving 5% on 32 × 17000 cycles would recover 27k / 25.8M = 0.10%. Expect decode ×1.001, prefill ×1.000, unchanged memory and +0.1% score. Check the branch condition, exact outputs and full context before judging.

**Sources.** [047](047-dense-widths.md), [048](048-partial-sums.md), the existing per-operation profile and the dense matrix function.

## Result

**REJECT** on a7d3cbc, attempt 1. Median paired score change +0.13%, 5 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.455. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 297.15 | 297.42 |
| Prefill tok/s | 2014.29 | 2017.20 |
| Memory GB | 2.86795 | 2.86788 |

## Why

The adapter's single piece guarantees every active warp finishes its own output. Skipping the shared reduction there left the stack unchanged. A second prototype also skipped it for a whole number of jobs per warp. The latter raised the wide stack from 272 to 280 bytes and lost 0.35% and 0.05% on 24 varied inputs. Both prototypes matched all generated tokens and all 16,777,216 checked logits.

The first variant went to the judge. Its two timing orders gave 222.59 → 222.11 and 221.98 → 222.05 tok/s. The 3968 + 128 sequences went from 179.15, 191.26 and 204.35 to 179.17, 191.39 and 204.34 tok/s. Prefill changed from 2111.7, 2114.9 and 2114.4 to 2111.5, 2116.1 and 2113.8. Both engines peaked at 2874.22 MB dedicated, 81.79 MB shared with 7722 MiB free.

## Lesson

Skipping the local barriers did not remove the grid rendezvous. The official gain was close to the forecast but the broader test was flat. No reason to add the condition to main.
