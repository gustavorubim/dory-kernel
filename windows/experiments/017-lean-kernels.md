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

## While building

**A fifth change:** the profile showed that the step for the recurrent state (GDP) took 28,700 cycles with four words, much more than its data explains. Its work is cut into 768 pieces, but with four words per pass there are only 46 x 16 = 736 warps. So 32 warps got a second piece, and because the steps inside a piece depend on each other, a second turn takes as long as the first, while all other warps wait. Now a warp takes two pieces of the same head at once. They share their keys, so that costs little: 20,000 cycles.

**Tried and dropped:**

| Idea | Result |
|---|---|
| Ask for the GDP inputs of all four words at once | 0.6% slower |
| 24 warps per core instead of 16, so that all small matrices divide evenly | Every operation got slower, the matrices of 3072 x 3072 by 6 to 17%. Total -5%. More warps have fewer registers each, and memory was already asked for more than it can deliver |
| Exact scores on the CPU with vector instructions | No difference. The time goes to fetching the rows, not to arithmetic |

In the lab, writing is 3.7% faster than main, and the text is the same. That is less than the 5% that I predicted.
