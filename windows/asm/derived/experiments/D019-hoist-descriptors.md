# D019 · Read dense matrix pointers once per operation

## Prediction before coding

Parent f78da5c. The four-row SASS branches at c6c0, f0c0 and 12e30 jump to aac0, d780 and 10140. They reload the weight and input pointers, input stride and block-scale pointer when present for every piece. These fields belong to the immutable operation list uploaded before the pass. Move the PTX reads to the fall-through path after the empty-warp test and before the loop header. Keep all per-piece reads unchanged.

Estimate roughly 180 matrix calls, ten pieces per warp and 110 exposed cycles of dependent reads eliminated for nine iterations. 180 × 9 × 110 / 24,670,000 = 0.72% of a pass. Expect +0.73% decode and score, unchanged prefill and memory. Longer live ranges can change spills, especially on eight rows. Sources include the local D018 disassembly and the 055 operation recording code.
