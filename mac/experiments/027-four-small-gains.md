# 027: four small gains

**Idea:** 022, 024, 025 and 026 together, as Windows did in 012 and 021 · **Branch:** `exp/027-four-small-gains` · **Date:** 2026-12-29

## Before coding

The judge asks for 5.3%, so that luck can't pass for progress. Four ideas from Windows were each measured on their own branch, and each was too small:

| Branch | Idea | Decode | Memory | Score |
|---|---|---|---|---|
| 022 | The guesser looks back at up to 508 earlier words | x1.032 | +9 MB | x1.027 |
| 024 | Equal shares when skipping zeros | x1.030 | +2 MB | x1.018 |
| 025 | The recurrent state in one round | x1.00 to 1.015 | 0 | x1.014, uncertain |
| 026 | A cache that grows, arrays that share a place | x1 | -119 MB | x1.022 predicted |

**Is it fair to join them?** The rule is one idea per branch, so that each result teaches something. That part is done: each has its own branch, prediction and verdict. What is left to decide is whether their sum is real, and for that the judge's bar stays the same. Joining many ideas until one lucky run passes would not be fair. So this branch holds exactly these four, chosen before the first judged attempt.

**Do they get in each other's way?** 022 makes the engine guess better, so more passes have four words. Those are the passes that 024 and 025 make faster, so if anything they help each other. 026 only changes memory.

One number has to be measured again: how long a pass takes with 1, 2, 3 or 4 words. The engine weighs a guess against that, and 023, 024 and 025 changed it.

**Prediction:** decode 1.032 x 1.030 x 1.01 = x1.07, prefill x1.01, memory 2.82 → 2.71 GB (x1.02 in the score). **Score +9%**, or +8% if I multiply the four measured scores.

## While building

**The passes**, in ms, timed in turns with main (on a warm Mac, so all are about 4% slower than usual):

| Words in the pass | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Main | 36.9 | 39.3 | 46.4 | 48.3 |
| This branch | 36.4 | 38.4 | 44.8 | 46.1 |
| | x0.989 | x0.978 | x0.962 | x0.953 |

Compared with a pass of one word, those of 2, 3 and 4 take 1.05, 1.23 and 1.27 times as long. The numbers in the code say 1.05, 1.23 and 1.26, so they stay as they are.

The text is the same as main's for all 8 prompts of the benchmark and the holdout.

## Result

**Verdict:** merge, attempt 1 · **Score ratio x1.072**, won 5 of 5 rounds, needed x1.053 · decode 52.89 → 55.21 tok/s (x1.044), prefill 218.0 → 219.3, memory 2.822 → 2.707 GB, answers identical (KL 8e-8, all 8 texts the same)

## Why

**Was the prediction right?** It was a little too high: +7.2% instead of +8 to 9%.

| | Predicted | Measured |
|---|---|---|
| Decode | x1.07 | x1.044 |
| Prefill | x1.01 | x1.006 |
| Memory | 2.71 GB | 2.707 GB |

Memory is right to the last digit, as it was for Windows. Decode gained less than its parts promised. Two of the parts had been measured with some luck: 022 with x1.032 for a guesser that saves 1.6% of the passes in the benchmark by my own count, and 025, which gave between nothing and 1.5%. Counting passes and timing them gives 1.016 for the guesser, times about 1.03 for the faster passes: x1.046. That is what the judge found. I should have predicted from those numbers instead of from single judged runs.

**On other text the new guesser does better:** 2.8% fewer passes on 20 varied prompts, 0.5% more on the holdout.

## Lessons

- **Small gains are real if you can explain them.** Each of the four was below the bar, and their sum passed with 5 of 5 rounds. Windows found the same in its 012 and 021.
- **A single judged run is not a good source for the next prediction.** Its error is as large as the gains that are left. Counting what the engine does, and timing that, was closer.
