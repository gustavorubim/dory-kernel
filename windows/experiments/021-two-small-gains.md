# 021: two small gains together

**Ideas:** B5, A19 (new), F5 · **Branch:** `win/021-two-small-gains` · **Date:** 2026-12-29

## Before coding

**Hypothesis:** a merge needs +3.2%, so that noise can't pass for progress. Two of my changes are real but smaller than that:

| | Measured alone | What it is |
|---|---|---|
| 018 | +2.1% at the judge, better in 5 of 5 rounds | the drafter gets an attention layer over the last words, so it guesses more words right |
| 020 | decode +2.7% in my own test | inputs within reach when skipping zeros, and groups of matrices divided as one list |

They don't touch the same thing. 018 makes more words per pass, 020 makes a pass cheaper. So the gains should multiply. Nothing else is new here: the branch is 020 with 018 merged into it.

**Prediction:** 1.021 x 1.027 = **score +4.9%**. Decode x1.054 from 227.8 to 240 tokens per second. Prefill x0.98, as in 018, because the drafter's attention also has to read the prompt. Memory unchanged.

## Result

**Merge:** score 5.011 to 5.260, x1.050, better in 5 of 5 rounds.

| | llama.cpp | Before (019) | 021 |
|---|---|---|---|
| Decode, tokens per second | 64.2 | 229.0 | **241.5** |
| Prefill, tokens per second | 1,718 | 2,051 | 1,999 |
| Memory, GB | 5.131 | 2.838 | 2.836 |

**The prediction was right:** x1.049 expected, x1.050 measured. Two gains that have nothing to do with each other do multiply. Decode came out at x1.055, against x1.054 expected.

In my own test it was more, x1.089, because the new drafter does better on my prompts than on the judge's. The notes on 018 and 020 say how each part works.

**Lesson:** a change below the bar isn't worthless. If it wins every round, it's real, and two of those together can be shown to work.
