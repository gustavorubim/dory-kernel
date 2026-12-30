# 027. Smaller tiles in the eight-token choice kernel

**Branch** `win/027-lean-head`

## Before coding

**Idea A22.** The eight-token choice kernel still requires 544 bytes of stack per thread after 026, versus 312 in the body. Separate the causes by compiling smaller output-head tiles and smaller drafter projection tiles. Both operations run in the same kernel. Keep the first improvement that reduces stack without making the full pass slower. Only the eight-token path changes. Preserve the proven bounds and exact CPU check.

**Prediction.** Two output rows instead of four halve 32 accumulators and the live packed weights. Four drafter vectors at a time instead of eight save 64 inputs per lane. Getting the stack down to the 312-byte body saves 232 × 94,208 = 21.9 MB, or 0.38% score. If the roughly 2 million cycles spent on the head of a long pass shrink by a quarter in 20% of passes, the gain is 0.5 × 0.2 / 26 = 0.38%. Decode ×1.004, prefill ×1.000, memory ×0.992. **Score +0.8%**. If it only helps memory, record that finding for later.

**Sources.** [025](025-conditional-seven.md), [026](026-draft-one-row.md), local CUDA compiler output.
