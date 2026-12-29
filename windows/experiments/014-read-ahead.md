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

## Result

**Verdict:** merge · **Score:** 4.218, +5.0%, won 4 of 5 rounds · prefill 1,727 → 2,012 tok/s (x1.165), decode and memory unchanged within the noise, answers identical (KL 8e-8, all 8 texts the same)

The judge's ratio of 1.050 is higher than x1.165 in prefill can explain, which is x1.039. The rest is noise in decode, whose code did not change.

## Why

**Was the prediction right?** For prefill, nearly: x1.165 instead of x1.19. The parts, in million cycles for 256 tokens:

| | Before | Predicted | Now |
|---|---|---|---|
| Attention | 30 | 6 | 7.8 |
| GDP | 37 | 20 | 13 |
| Splitting | 13 | 4 | 8.5 |
| Convolution | 8 | 2 | 3.3 |

**Attention** went as planned: a block takes one head and 8 tokens, and each key and value it reads serves all 8. Two things keep the arithmetic small. The 8 scores are added up over the lanes together, with every step halving what a lane holds, in 9 exchanges instead of 40. And the exponential is only taken by the 4 lanes that own a token.

**GDP was not waiting for memory**, so reading ahead gained only 9%. It took three other changes:

| | Cycles |
|---|---|
| Before | 1.10 M |
| Reads the next token while it works on this one | 1.00 M |
| Neighbouring lanes read neighbouring numbers, 4 at a time | 0.80 M |
| Works out the products of the keys once for all rows | 0.57 M |
| A warp takes 8 rows, so that one round is enough | 0.38 to 0.43 M |

The third one is algebra. For each token, the state S answers to three keys in turn, and changes after each: S' = S + s k0. The kernel had to add up S' k1 over 8 lanes, wait, change S, and start again, four times per token. But S' k1 = S k1 + s (k0 k1). So all four products with S can be taken at once, before anything changes, and the rest is a few multiplications. The products of the keys with each other are the same for all 384 rows that share a key, so a new small step works them out once.

The fourth: there were 768 pieces of work for 736 warps, so 32 warps did a second round while the rest waited.

**What didn't work:** 8 rows per warp *and* reading ahead needs more than 128 registers. The compiler then keeps some numbers in memory, and GDP took 2.3 to 2.8 million cycles, more than twice as long as before.

## Lesson

"It waits for memory" can mean three things: it asks too late, it asks for the same thing too often, or it asks for scattered pieces. Each has its own cure, and here each kernel had a different one. And a chain of dependent steps can sometimes be broken with a line of algebra, when you know how each step will change the next.
