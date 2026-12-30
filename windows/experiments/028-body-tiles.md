# 028. Tune register use in the eight-token body

**Branch** `win/028-body-tiles`

## Before coding

**Idea A21.** Eight-token verification keeps eight rows of eight sums at once in dense projections and reads four sparse columns ahead. It has 168 registers and 312 stack bytes per thread. Reducing weight reuse may lower the live set enough to win time. Measure dense row groups of four and eight with sparse lookahead two and four, then try a smaller input tile where it reduces stack pressure. Keep shorter pass widths unchanged. Check the compiled stack, whole generations and real eight-token passes before choosing.

**Prediction.** In 025 the 8-token NVFP4 down projections were around 2.4 million cycles per reported pass, up from 1.6 for four. Assume 20% of passes run long, 25% of their cycles are affected and those speed up by 10%. That gives about 0.5% faster decode. If the stack falls by 160 bytes, memory shrinks by 15 MB, another 0.26%. Prefill unchanged. **Score +0.8%**, below the bar unless the change also simplifies the code. Compare full answers because splitting a row across warps can change summation order.

**Sources.** [020](020-inputs-within-reach.md) on sparse input traffic and [027](027-lean-head.md) on the stack.
