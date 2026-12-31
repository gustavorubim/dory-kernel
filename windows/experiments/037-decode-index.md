# 037. Eliminate redundant group divisions in decode matrices

**Branch** `win/037-decode-index`

## Before coding

**Idea A25.** The live profile after 036 recorded 932 four-token verifier passes and 197 eight-token passes over 24 varied questions. For four tokens the two 12288 × 3072 formats alone took 5.82 of 25.79 million cycles. Many smaller matrices reuse the same job loop. It divides each job by the row group count to locate a batch of tokens. Decode always has a single such batch because launch selects an upper bound on the actual number of tokens. Let the compiler know that. Keep all pieces of each job assigned to the same lanes and in the same order.

**Prediction.** If 180 matrix calls per pass remove 300 cycles of address work at entry and another 400 during the loop, 126,000 / 25.79 million = 0.49%. Removing register pressure from the eight-token path may help too. Decode ×1.005, prefill ×1.000, memory ×1.000, **score +0.5%**. Compare code generation and timings including one-token decode and prefill. Consider simplifying the old full-precision fallback as part of sharing the index.

**Sources.** The 036 live profile, [029](029-tile-offsets.md) and the local matrix job loop.

## Result

**MERGE** on 1e1728e, attempt 1. Median paired score change +1.56%, 5 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.365. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 289.16 | 293.63 |
| Prefill tok/s | 2010.18 | 2006.20 |
| Memory GB | 2.87003 | 2.86783 |

## Why

When a pass fits one token group, its first token is zero and its first row is the job number times rows per job. Derive the residual column from the existing quotient. The same load loop also covers all pass widths by stepping four values at a time on eight-token passes.

Two alternating orders with 160 generated tokens on 24 fresh and 48 real1 questions. All outputs matched. With just token-group specialization, decode improved 1.07% and 1.10%. Reusing the quotient for the remainder raised these to 1.53% and 1.53%. Unifying the loads gave 1.44% and 1.62%, within the run variation of keeping two loops. Static counts in the four-token body fell from 10536 to 10304. The eight-token body grew from 15624 to 15664 but stack usage fell from 296 to 280 bytes per thread.

The submitted version names the first row and first token separately. Against rebuilt main, comparing 128 positions across 26 lengths from 1 through 4096 gave zero differences across 16,777,216 logits. A separate 96-token check on 24 questions gave 247.06 → 250.78 tok/s with the same outputs.

## Lesson

The gain exceeded the forecast by about a factor of three. The label of a job encodes both a row and a token group only in prefill. Expressing that invariant to the compiler helped the matrix loop, which runs hundreds of times per pass.
