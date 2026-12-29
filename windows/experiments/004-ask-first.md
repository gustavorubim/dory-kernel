# 004: ask for everything before waiting

**Idea:** A4 · **Branch:** `win/004-ask-first` · **Date:** 2026-12-29

## Before coding

**Hypothesis:** a read from GPU memory takes around 1,000 cycles, however little is read. A thread can have many reads on their way at once, but only if it asks for them all before it uses the first. The small operations don't: they read, compute, and read again. For one token that is most of their time:

| Operation | Per token | Cycles each | Of which its bytes and the wait between cores need | Why it is slow |
|---|---|---|---|---|
| 256 x 3072 matrices | 62 times | 18k to 31k | 6k to 12k | 64 warps each read 12 pieces, one after another |
| Gate | 34 | 17k | 4k | 12 reads, with a computation between each |
| GDP | 34 | 19k | 4k | 5 or 6 rounds of reads per token |
| Norm | 78 | 9k | 4k | The scales are read after the sum is done |
| Pick the best word | 1 | 224k | 4k | One thread reads 1,472 numbers one after another |

**The change:**
- Matrices with few rows: the warps of a core split the columns instead of the rows, so each reads one piece. Their sums meet in shared memory.
- Gate, GDP and norm: load everything into registers first.
- Best word: each core finds its own best. The CPU picks the highest of the 46, so an operation disappears.

**Prediction:** about 2.3 of 32.6 million cycles per token: decode x1.075. In prompts, GDP does its reads for every token in turn and takes 12% of the time. It should become three times faster: prefill x1.09. Together the score gains 9 to 10%.
