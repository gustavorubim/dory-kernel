# 063: column ranges for brief prompts, and a drafter with still more text

**Idea:** C11, give each core a range of columns, on top of [062](062-whole-lines.md) · **Branch:** `win/063-column-ranges` · **Date:** 2026-12-31

## Before the judge

**What I saw.** With up to 32 tokens, a matrix of 3,072 rows is 192 strips of 16 rows, and a core has 16 warps. 46 cores get 4 or 5 strips each. Since [061](061-last-round.md), several warps share a strip: with 4 strips it's 4 warps each, but with 5 only 2, because it has to be a power of two. So a core with 5 strips leaves 6 of its 16 warps idle and takes twice as long, and all others wait for it. Every core also reads all the inputs, 1.6 MB for a matrix of 12,288 columns.

**The change:**

1. **Column ranges.** For prompts of up to 64 tokens, a job is 256 rows, which keep all 16 warps busy, and a range of columns. Every core gets as many columns as the others, and only reads those inputs.
2. **A second step adds up** the pieces of the cores that shared the same rows, always in the same order. It needs one more meeting of all cores. So these prompts get their own list of steps, and longer prompts and writing don't pay for it. The pieces lie in memory that only longer prompts use.
3. **From 062**, which the judge rejected at +0.5%: whole lines of weights ahead.
4. **The drafter** read another 8% more text (808,000 tokens of answers to questions by real people) and trained once more for 10,000 steps.

**A bug on the way.** The first version gave clearly wrong scores for up to 32 tokens. The small matrices with 256 columns have fewer pieces than there are cores, so some cores wrote nothing and the second step added old numbers. Comparing ten texts showed only one difference; comparing the scores of all words showed it at once (KL 0.05 instead of 1e-8). The method is now only used for matrices with at least 3,072 rows and columns.

**In the lab**, milliseconds to read a prompt, median of five:

| Tokens | 12 | 24 | 32 | 40 | 48 | 64 | 96 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 062 | 22.8 | 22.1 | 23.1 | 30.3 | 31.3 | 32.4 | 42.7 |
| **063** | **21.1** | **20.8** | **21.5** | **28.9** | **29.9** | **30.8** | 42.5 |
| Assembly with 062's kernels | 24.0 | 23.4 | 23.9 | 31.2 | 31.9 | 33.0 | 43.1 |
| **Assembly with 063's** | **22.5** | **22.5** | **22.5** | **30.2** | **30.6** | **31.6** | 42.9 |

I had expected 9% for up to 64 tokens. It is 3 to 7%. For 65 to 96 tokens the same method was up to 3% slower, so the limit is 64.

**Writing**, 48 questions that the judge doesn't use, 128 words each, two rounds, all texts the same:

| Tokens per second | Invented questions | Real people's questions |
|---|---:|---:|
| C++ 061 | 258.2 | 268.2 |
| **C++ 063** | **262.5 (+1.7%)** | **274.6 (+2.4%)** |
| **Assembly with 063's kernels and drafter** | **262.7 (+1.8%)** | **274.7 (+2.4%)** |

**Prediction** against 061: prefill ×1.02, memory ×1, decode ×1.02 on varied questions, which on the judge's four can be anything from about −2 to +6%. Score **+2.5%**, just below the bar of +3.16%, so more likely a reject than a merge. I haven't looked at the judge's own questions with this drafter.

## Result

**Reject** at cc193ed: score +2.3%, 5 of 5 rounds, needed +3.2%.

| Median | 061 | 063 |
|---|---:|---:|
| Decode tokens/s | 311.0 | **316.8 (+1.8%)** |
| Prefill tokens/s | 2,391 | **2,450 (+2.5%)** |
| Memory GB | 2.868 | 2.868 |
| Score | | **7.217** |

Mean KL 8.0e-8, top-1 100%, token gap 0. These are the highest decode, prefill and score measured so far.

**Was the prediction right?** Nearly: +2.5% expected, +2.3% measured. This time the judge's four questions did show the better drafter: +1.8%, about what the 48 questions show (+1.7 to +2.4%). With 060 and 062 they showed nothing. That is luck, not a better test.

## What I learned

- **Count the busy warps before counting bytes.** I started from the input reads, but the larger cost was the rounding: 5 strips for 16 warps. A job size that always fills a core, and a second dimension to cut by, solve both.
- **Cutting by columns isn't free.** The pieces must be added up, and that costs one more meeting of all cores. From 65 tokens on, whole rows are good enough and the extra step doesn't pay.
- **Compare scores, not only texts.** Ten texts hid a bug that changed every score for brief prompts.
- **More text still helps:** 8% more brought another +0.9% in simulation, more than the 9% before it (+0.6%). The drafter hasn't had enough yet.

**What to do with it:** everything since 061 is in this branch. Another 1% on top of it would clear the bar.
