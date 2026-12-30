# 026. Draft from the accepted row only

**Branch** `win/026-draft-one-row`

## Before coding

**Idea F13.** The GPU prepares guesses for every possible accepted prefix even though the CPU will use only one. Keep the projection from the teacher, query and note creation for all rows. After the CPU knows which row survived, finish the three guesses for just that row and extend it under the same threshold as 025. Preserve the starting position of the attention window and all per-layer notes. Use a one-row view of the existing arrays. The 8-row kernel can lose its deep drafting code.

**Prediction.** Short passes spend around 0.77 million cycles on guesses versus 0.50 for one row. In a ten-question profile eight-row passes spent over 2 million. If 20% are long and 65% medium, the saving is 0.2 × 1.5 + 0.65 × 0.27 = 0.48 million cycles per pass out of about 26 million. Subtract 0.5% for an extra launch. Decode ×1.014, prefill ×1.000. If the largest stack falls from 576 bytes to the body's 312, the saving on 94,208 resident threads is about 25 MB. Memory ×0.991. **Score +1.9%**. Additional savings from the four extra guesses could lift it higher.

**Sources.** [025](025-conditional-seven.md), the 025 compiler resource report and ten-prompt profile. The original pass counter includes resumed draft launches, so the timing estimate is approximate.
