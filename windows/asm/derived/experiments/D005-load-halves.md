# D005 · Read each split tensor input with one 128-bit load

## Prediction before coding

Parent 8e06f81. All four tile helpers read a Halves record using two adjacent 64-bit loads. It is exactly 16 bytes, starts in the 256-byte aligned arena, and every address is the base plus 16 times an integer. Replace just these paired operations with one aligned vector load. Leave the stored high/residual representation and the accumulation order unchanged. Confirm the generated kernel still fits its register budget.

The 055 profile attributes around 70% of prefill cycles to matrix groups. If each of the 16 paired loads per helper becomes a single load, saving 16 of roughly 370 instructions in a typical inner loop, predict 1 / (1 − .70 × 16 / 370) = 1.031× prefill and 1.0077× weighted score. Decode and memory unchanged. A wider vector may tie up registers longer. The same addresses and fewer instructions could simplify the source even at equal speed.

Sources are Windows 003, 029, the Halves type and indexing in kernels.cu, the Arena in dory.cpp and the four extracted PTX tile functions.
