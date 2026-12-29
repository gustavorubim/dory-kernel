# 021: two small gains together

**Ideas:** B5, A19 (new), F3 · **Branch:** `win/021-two-small-gains` · **Date:** 2026-12-29

## Before coding

**Hypothesis:** a merge needs +3.2%, so that noise can't pass for progress. Two of my changes are real but smaller than that:

| | Measured alone | What it is |
|---|---|---|
| 018 | +2.1% at the judge, better in 5 of 5 rounds | the drafter gets an attention layer over the last words, so it guesses more words right |
| 020 | decode +2.7% in my own test | inputs within reach when skipping zeros, and groups of matrices divided as one list |

They don't touch the same thing. 018 makes more words per pass, 020 makes a pass cheaper. So the gains should multiply. Nothing else is new here: the branch is 020 with 018 merged into it.

**Prediction:** 1.021 x 1.027 = **score +4.9%**. Decode x1.054 from 227.8 to 240 tokens per second. Prefill x0.98, as in 018, because the drafter's attention also has to read the prompt. Memory unchanged.
