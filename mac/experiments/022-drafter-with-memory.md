# 022: a drafter that remembers

**Idea:** Windows 018, brought over · **Branch:** `exp/022-drafter-with-memory` · **Date:** 2026-12-29

## Before coding

**On Windows** the drafter got a layer of attention. For each of the last 508 words it keeps a note: a key and a value of 512 numbers each. Before each guess it asks a question and gets the values of the keys that fit best. So it can look up a name or a variable that was mentioned before. It was chosen by training seven kinds of drafter for equally long, among them DFlash, DFlash 2 and DSpark. On unseen texts it writes 2.62 words per pass, where the one of 021 writes 2.42. The judge there gave it only x1.021, so it was rejected alone, and merged later together with another small gain.

**What changes here:** the weights come from Windows again. The drafter now needs its input for every word of the prompt, not only for the latest one: a = V h + E[next word], where h are three hidden states of 3,072 numbers. The CPU can't do that cheaply for a long prompt, but the GPU has these states at hand. So V h moves to the GPU, with the kernels that multiply all the other matrices, plus a new number format for its 8-bit weights. The notes, the attention and the rest stay on the CPU.

**Prediction:**
- *Words per pass:* on the judge's four prompts Windows went from 1.49, 2.89, 2.23 and 2.31 to 1.53, 2.65, 2.44 and 2.31. That is +2% on average.
- *Time per pass:* the GPU reads 4.7 MB more, 0.05 ms, and the CPU as much less. For each guess the CPU searches 508 notes, 2 MB, about 0.05 ms, and reads 0.5 MB of new matrices. Together about 0.2 ms of 40, -0.5%.
- *Prompts:* V is 4.7 of about 3,000 MB of matrices, and the notes take the CPU about 5 ms per 508 words. -0.3%.
- *Memory:* 2 MB for notes and 5 MB for V, -0.1% in the score.

**Decode x1.015, score +1.5%.** That can't pass the bar of +5.3% alone. I build it anyway, because the point is to measure each step of the Windows climb here, and because small gains can be judged together later, as they were there.

## Measured before judging

**Is it the same network?** A NumPy version, written from the formulas alone, agrees: V h from the GPU to 7 digits, 67 of 69 guesses on a real text, and 96% of 2,247 guesses on a text of nonsense longer than 508 words. The rest are near ties, which rounding the input to 8 bits can turn around.

**Passes**, times what each kind costs. The words are identical.

| Prompts | 021 | 022 | |
|---|---|---|---|
| Chat | 1.53 words per pass | 1.58 | x1.013 |
| Code | 3.52 | 3.39 | x0.970 |
| Maths | 2.26 | 2.38 | x1.038 |
| Long | 2.57 | 2.64 | x1.032 |
| **Benchmark (4)** | 2.26 | 2.32 | **x1.016** |
| Holdout (4) | 1.71 | 1.73 | x0.995 |
| Varied (20) | 2.13 | 2.23 | x1.028 |

The same pattern as on Windows, down to the code prompt that gets slower.

## Result

**Verdict:** reject, attempt 1 · **Score ratio x1.027**, won 4 of 5 rounds, needed x1.053 · decode 51.56 → 53.21 tok/s (x1.032), prefill 221.9 → 220.4, memory 2.821 → 2.830 GB, answers identical (KL 8e-8)

## Why

Predicted x1.015 for decoding, counted x1.016, measured x1.032. The rest is probably noise: one of five rounds went to the engine without notes. Windows measured x1.021 for the same step.

Both machines agree on what this drafter does. It finds words that the text mentioned before, which helps in maths and in long texts, and it hurts a little in code.

## Lesson

A real gain can be too small to prove with four prompts. The bar is there so that noise doesn't get merged, and it can't tell a true 2% from a lucky one. The Windows climb solved that by judging two small gains together. The same can be done here when a second one is ready, so the branch stays.

**Sources:** [Windows 018](../../windows/experiments/018-drafter-with-memory.md), which compares it with [DFlash](https://arxiv.org/abs/2602.06036), [DFlash 2](https://inco.ai/blog/dflash2/) and [DSpark](https://arxiv.org/abs/2607.05147).
