# 026. Draft from the accepted row only

**Branch** `win/026-draft-one-row`

## Before coding

**Idea F13.** The GPU prepares guesses for every possible accepted prefix even though the CPU will use only one. Keep the projection from the teacher, query and note creation for all rows. After the CPU knows which row survived, finish the three guesses for just that row and extend it under the same threshold as 025. Preserve the starting position of the attention window and all per-layer notes. Use a one-row view of the existing arrays. The 8-row kernel can lose its deep drafting code.

**Prediction.** Short passes spend around 0.77 million cycles on guesses versus 0.50 for one row. In a ten-question profile eight-row passes spent over 2 million. If 20% are long and 65% medium, the saving is 0.2 × 1.5 + 0.65 × 0.27 = 0.48 million cycles per pass out of about 26 million. Subtract 0.5% for an extra launch. Decode ×1.014, prefill ×1.000. If the largest stack falls from 576 bytes to the body's 312, the saving on 94,208 resident threads is about 25 MB. Memory ×0.991. **Score +1.9%**. Additional savings from the four extra guesses could lift it higher.

**Sources.** [025](025-conditional-seven.md), the 025 compiler resource report and ten-prompt profile. The original pass counter includes resumed draft launches, so the timing estimate is approximate.

## Result

**MERGE** on fc8a17c, attempt 1. Median paired score change +3.36%, 5 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.191. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 277.46 | 286.81 |
| Prefill tok/s | 1995.54 | 1999.18 |
| Memory GB | 2.89007 | 2.88697 |

## Why

The speed gain (+3.37%) outweighed the cost of one extra launch. A 40-case check including rollback, ring wrap and context boundaries generated identical text to 024 and 025. On 24 varied prompts, estimated pass count stayed at 895. Time per pass fell from 10.59 to 10.35 ms, 240.49 to 246.19 tok/s in single runs. A different choice of guesses would have made this harder to interpret.

The compiler's resource report shows a drop from 576 to 544 stack bytes for the eight-token choice kernel. 32 × 94,208 is 3.01 MB, very close to the observed saving of 3.10 MB. The 312-byte body is still cheaper. A warp processing eight hidden vectors loads 8 × 16 inputs per lane before even starting the dot products.

## Lesson

Sending a larger batch through a shared weight matrix is usually efficient, but only one of these rows survives. Here waiting for the answer first saved time in every paired round. The compiled stack size is a separate problem.
