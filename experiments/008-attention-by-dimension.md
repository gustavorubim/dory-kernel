# 008: split attention by dimension, not by position

**Idea:** D1 and B4 · **Branch:** `exp/008-attention-by-dimension` · **Date:** 2026-12-28

## Before coding

**Hypothesis:** attention repeats the mistake that 002 fixed in the matrix kernel. Each of the 32 lanes takes a different past token, so a SIMD group reads 32 scattered places at once. Measured inside the real stream, it costs 19 ms per layer for a 256-token chunk, 172 ms of the chunk's 1,838 ms (9%), at about 256 past tokens. The cost grows with the length of the prompt.

**Change:** all 32 lanes work on the same past token, each holding 4 of the 128 dimensions, so they read 256 neighbouring bytes. While generating there are only 24 heads to keep the GPU busy, so 8 SIMD groups share the past tokens of each head.

**Prediction:** at least 5x faster attention. That is worth 8% at 512 tokens and 12-15% on the 1,024-token prompt, so prefill +10%, and about +2.5% on the score, because prefill only counts to the power 0.25. Generation: no visible change. **It will probably not clear the 5.3% bar on its own.**

**Before judging, after merging 010:** passes of up to 4 tokens now also use 8 SIMD groups per head. All layers match, and the text is the same as `main`'s on seven prompts. My own test gives prefill x1.11 and decode x1.00 to x1.02. By the score formula that is about +3.5%, so I expect a rejection.

