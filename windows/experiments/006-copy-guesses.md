# 006: guess the next words from text that repeats

**Idea:** B2, credit to 010 on the Mac · **Branch:** `win/006-copy-guesses` · **Date:** 2026-12-29

## Before coding

**Hypothesis:** a pass for one token takes 10 ms, mostly to read 3.7 GB. A pass for four tokens reads the same bytes. Text often repeats itself, so look for the last 2 or 3 tokens earlier in the text, and guess that the same words follow. The model checks the guesses, and only words it would have chosen anyway are kept. The answer can't change.

**Taking back a wrong guess:**
- The keys and values, and the past inputs of the convolution, are stored by position. Going back is just moving the position.
- The recurrent state can't be undone. A checking pass stores it after its first token, which is always right, and keeps the inputs of the others. The next pass first replays the tokens that turned out to be right. On the Mac this was a step of its own. Here it goes inside the state's own operation, so there is no extra wait.

**Prediction:** the text is the same as on the Mac, so the number of passes is too: 27% fewer on the benchmark. If a pass for four tokens costs 1.25 times a normal one, and one in six passes checks something: decode x1.31. Score x1.31.

**That flatters it.** One benchmark prompt asks for code to be rewritten, which is the best case. On the holdout prompts the Mac gained 9 to 18%. I will report both.
