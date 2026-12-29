# 006: guess the next words from text that repeats

**Idea:** B2, credit to 010 on the Mac · **Branch:** `win/006-copy-guesses` · **Date:** 2026-12-29

## Before coding

**Hypothesis:** a pass for one token takes 10 ms, mostly to read 3.7 GB. A pass for four tokens reads the same bytes. Text often repeats itself, so look for the last 2 or 3 tokens earlier in the text, and guess that the same words follow. The model checks the guesses, and only words it would have chosen anyway are kept. The answer can't change.

**Taking back a wrong guess:**
- The keys and values, and the past inputs of the convolution, are stored by position. Going back is just moving the position.
- The recurrent state can't be undone. A checking pass stores it after its first token, which is always right, and keeps the inputs of the others. The next pass first replays the tokens that turned out to be right. On the Mac this was a step of its own. Here it goes inside the state's own operation, so there is no extra wait.

**Prediction:** the text is the same as on the Mac, so the number of passes is too: 27% fewer on the benchmark. If a pass for four tokens costs 1.25 times a normal one, and one in six passes checks something: decode x1.31. Score x1.31.

**That flatters it.** One benchmark prompt asks for code to be rewritten, which is the best case. On the holdout prompts the Mac gained 9 to 18%. I will report both.

## Result

**Verdict:** merge · **Score:** 2.313, +28.2%, won 5 of 5 rounds · decode 98.0 → 124.9 tok/s, prefill and memory unchanged, answers identical

**Was the prediction right?** Yes: x1.27 for decode, x1.31 predicted. A pass that checks three guesses takes 37.2 million cycles against 28.2 for a normal one, x1.32 where I assumed x1.25.

**Is a step this large a bug?** No. The bytes per pass did not change, there are fewer passes, and the text is the same on all eight prompts.

**Read this number with care.** Tokens per second, my own quick test:

| | Chat | Code | Maths | Long | All |
|---|---|---|---|---|---|
| Benchmark | 95 → 104 | 98 → 192 | 95 → 126 | 96 → 106 | x1.30 |
| Holdout | 99 → 106 | 99 → 113 | 97 → 112 | 91 → 105 | **x1.13** |

Most of the gain comes from one prompt that asks for code to be rewritten. For ordinary text, expect the holdout's 13%.

**Learned:**
- An idea can move to another machine even when no line of code does. The bottleneck is the same, so the numbers were too.
- Replaying the recurrent state inside its own operation costs next to nothing, since the state is already loaded there.
- Splitting the columns of small matrices, from 004, needed only an extra loop to work for four tokens.
