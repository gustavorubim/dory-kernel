# 014: the small kernels in a prompt

**Idea:** C7 (new), with C3 · **Branch:** `win/014-read-ahead` · **Date:** 2026-12-29

## Before coding

**Where the time goes:** after 011, a pass over 256 tokens of prompt takes 354 million cycles. The matrices take 262. Four small kernels take 90, although they do little arithmetic:

| Kernel | Cycles each | Total | What it does |
|---|---|---|---|
| Recurrent state (GDP) | 1.10 M | 37 M | Loads a token's keys, waits, computes, loads the next |
| Attention | 3.33 M | 30 M | For each token and head, reads all past keys and values |
| Splitting the inputs | 0.05 M | 13 M | Finds the largest value of a token with 48 loads, one after the other |
| Convolution | 0.23 M | 8 M | Walks through 256 tokens, one load at a time |

**Hypothesis:** none of these is limited by arithmetic.

- **Attention** reads 512 bytes per token, head and past token. For 256 tokens, 24 heads and 512 past tokens on average, that's 1.6 GB per layer. The L2 cache delivers about 500 bytes per cycle to all cores together, so that alone takes 3.2 million cycles: the time we measure. If a core works on 8 tokens at once, each read serves 8, and the traffic drops to an eighth.
- **The others** wait. A load takes about 1,000 cycles, and 48 or 256 of them in a row take what we measure. A thread can have many loads on their way, so they should ask for 16 at a time.

**Prediction:** attention 30 → 6 million cycles, GDP 37 → 20, splitting 13 → 4, convolution 8 → 2. Together 88 → 32, so the pass takes 298 instead of 354 million cycles: prefill x1.19, score +4.4%. Decode doesn't change, because these versions are only for prompts.
