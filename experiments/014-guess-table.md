# 014: a table of likely next words

**Idea:** A7 · **Branch:** `exp/014-guess-table` · **Date:** 2026-12-29

## Before judging

**Hypothesis:** since 010 the engine guesses the next tokens by copying from earlier in the text, then checks all guesses in one pass. When nothing has been repeated, it doesn't guess. An extra token costs about 3.7 ms in a pass of about 38 ms, so a guess that is right more than one time in ten already pays. A fixed table of "what usually follows these two tokens" should do better than that.

**The change:** if there is nothing to copy, look up the last two tokens (or the last one) in a sorted table. A guess is stored only if it was right at least 40% of the time. The table has 5,636 entries, 45 kB, and is embedded in the program. Every guess is still checked, so the output cannot change.

**Where the table comes from:** the model's own answers (92,480 tokens) to 277 prompts I wrote, listed in `src/guess_prompts.txt`. None is in the benchmark, the holdout set or the quality set. The settings (two tokens of context, 40%) were chosen on answers left out of the table, not on the benchmark.

**Simulated gain in decode speed, by amount of text:**

| Answers in the table | My prompts, left out of the table | Benchmark | Holdout |
|---|---|---|---|
| 48 | x1.09 | x1.08 | x1.05 |
| 178 | x1.13 | x1.10 | x1.05 |
| 277 | x1.15 | x1.12 | x1.08 |

**Measured on the engine:** identical text on 7 prompts. Benchmark chat x1.08, code x1.09, maths x1.04, long x1.18; holdout x1.08, x1.08, x1.06.

**Prediction:** decode about x1.10, prefill and memory unchanged, so about +10% score.

**A limit to keep in mind:** my prompts share the benchmark's style (chat, with the model thinking first), and all answers are in English. The gain will be smaller on other languages and formats. A wrong guess costs about 10% of a pass.

## Result

**Verdict:** merge · +12.1% score, won 5 of 5 rounds (on mains power) · decode 35.4 → 39.6 tok/s, prefill and memory unchanged, answers identical

**Was the prediction right?** Slightly low: x1.10 predicted, x1.12 measured. The simulation had said x1.12. My quick test on the engine was lower, probably because its first prompt always favours the engine that runs first.

**Learned:**
- Know what a pass costs before looking for a faster kernel. One extra token adds about 10% to a pass and saves a whole pass when the guess is right, so even mediocre guesses pay.
- The model's own habits are predictable. A 45 kB table learned from its answers predicts well enough to be worth 12%.
- A simulator pays for itself. Twenty table designs were compared in seconds, and the best was built once.
- A learned table can fit the test too well. Leaving answers out of it, and checking the holdout prompts, is what makes the number believable: they gain x1.06 to x1.08, less than the benchmark.
