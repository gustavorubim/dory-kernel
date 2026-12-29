# 017: a leaner kernel for writing

**Idea:** A11, A13 and A14, all about what happens around the reading of weights · **Branch:** `win/017-lean-kernels` · **Date:** 2026-12-29

## Before coding

**Hypothesis:** a pass over four words takes 24.3 million cycles, and about 5 million of them are not explained by the speed of memory. I looked for the reasons in small lab versions, and found three things that cost time in every operation:

1. **The program is too large.** The kernel for four words is 158 KB of machine code. When I made it 41 KB longer with code that never runs, writing got 1.3% slower. So the cores wait for their own instructions. One operation after the other pushes the code of the others out of the cache.
2. **Adding up is slow.** A row's sum is spread over the 32 lanes of a warp. Adding it up takes 5 exchanges between lanes. For 4 rows of 4 words that's 80 exchanges, and the compiler turned each into a function call, because it can't prove that all lanes arrive together.
3. **Every operation starts with a wait.** Its description comes from memory, about 500 times per pass.

**The changes:**

1. The list of columns that are not zero is made by the same code for both number formats, instead of a copy for each.
2. All 16 sums are added up at once. In each exchange, a lane passes on the half of its sums that it won't get in the end: 8 + 4 + 2 + 1 + 1 = 16 exchanges. The numbers are added in the same order as before, so the results are the same to the last bit.
3. While a core works on an operation, one warp already asks for the description of the next one.
4. The CPU prints words after it has started the next pass, not before.

**Prediction:** the third gave +1.9% in the lab, and the fourth +0.3%. The first two make the kernel 27 KB smaller, which should be worth +0.9%. The faster sums save about 64 calls each time that a warp finishes a group of rows. I expect another 2% from that. Decode x1.05, prefill x1, memory x1. **Score +5%.**
