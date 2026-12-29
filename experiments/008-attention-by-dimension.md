# 008: split attention by dimension, not by position

**Idea:** D1 and B4 · **Branch:** `exp/008-attention-by-dimension` · **Date:** 2026-12-28

## Before coding

**Hypothesis:** attention repeats the mistake that 002 fixed in the matrix kernel. Each of the 32 lanes takes a different past token, so a SIMD group reads 32 scattered places at once. Measured inside the real stream, it costs 19 ms per layer for a 256-token chunk, 172 ms of the chunk's 1,838 ms (9%), at about 256 past tokens. The cost grows with the length of the prompt.

**Change:** all 32 lanes work on the same past token, each holding 4 of the 128 dimensions, so they read 256 neighbouring bytes. While generating there are only 24 heads to keep the GPU busy, so 8 SIMD groups share the past tokens of each head.

**Prediction:** at least 5x faster attention. That is worth 8% at 512 tokens and 12-15% on the 1,024-token prompt, so prefill +10%, and about +2.5% on the score, because prefill only counts to the power 0.25. Generation: no visible change. **It will probably not clear the 5.3% bar on its own.**

**Before judging, after merging 010:** passes of up to 4 tokens now also use 8 SIMD groups per head. All layers match, and the text is the same as `main`'s on seven prompts. My own test gives prefill x1.11 and decode x1.00 to x1.02. By the score formula that is about +3.5%, so I expect a rejection.

## Result

**Verdict:** merge · +6.3% score, won 5 of 5 rounds (on mains power) · decode 34.1 → 34.7 tok/s, prefill 142 → 169 tok/s, memory unchanged, answers identical

**Was the prediction right?** The kernel did what I expected, but I underrated the gain and expected a rejection. My own test used shorter prompts (x1.11 prefill). The judge pools all prompt tokens, so its 1,024-token prompt dominates (x1.19), and attention's share of the time grows with length because every token looks at all earlier ones.

**Learned:**
- Same lesson as 002, in a different kernel: lanes should read neighbouring bytes. Splitting the 128 dimensions over 32 lanes makes each key one 256-byte read. Before, each lane fetched its own key.
- Measure on the lengths the judge uses. A cost that grows with length hides in short tests.
- When a loop has a running maximum (softmax), partial results can be kept per SIMD group and merged at the end, so one long loop can be split over 8 groups.
