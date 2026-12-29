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

## Result

**Verdict:** merge · **Score:** 1.676, +8.5%, won 5 of 5 rounds · decode 85.7 → 95.1 tok/s, prefill 1,318 → 1,211, memory unchanged, answers identical

**Was the prediction right?** For decode it was too low: x1.11 instead of x1.075. For prompts it was wrong: 8% slower instead of 9% faster.

**Per token**, in thousands of cycles for each operation:

| Operation | Before | After | Hoped for |
|---|---|---|---|
| FP8 matrix, 256 x 3072 | 30.0 | 12.8 | 8 |
| NVFP4 matrix, 256 x 3072 | 25.1 | 11.3 | 6 |
| Gate | 16.8 | 8.7 | 4 |
| GDP | 18.7 | 16.6 | 4 |
| Norm | 8.7 | 8.7 | 4 |
| Best word | 231 | 8.9 | 4 |

Norm and GDP hardly moved, so reading late was not what held them back. I don't know yet what does. The wait between cores is about 3.5 of those thousands.

**Prompts:** GDP did become twice as fast there, as hoped. But the largest matrices, those of 12,288 rows or columns, became up to 45% slower, although their code is the same. Smaller matrices with the same code kept their speed. My guess is that in long operations the warps of a core drift apart, and then no longer share one read of the inputs. That is the next experiment.

**A bug that looked like a win:** splitting *all* matrices by column seemed 2 to 4% faster still, and changed the words. Where the words changed, their scores were up to 0.7 apart, far too much for rounding. In matrices with 256 columns, the number of pieces was rounded down to zero, so they were skipped. Without the bug, splitting the large ones gains nothing.

**Learned:**
- When the answers change, measure how far apart the scores are. A tie means rounding, a gap means a bug.
- The layer trace only runs a prompt, so it can't see mistakes in the kernels for one token. Comparing generated words can.
- Faster by doing less work is the first thing to suspect.
