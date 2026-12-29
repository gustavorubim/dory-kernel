# 015: a much better guesser, trained on this PC

**Idea:** F1 (a better drafter) · **Branch:** `win/015-trained-here` · **Date:** 2026-12-29

## Before coding

**Hypothesis:** a pass over 4 tokens takes only 1.14 times as long as a pass over one, because the time goes into reading the weights, and those are read once either way. So the cheapest speed left is in the guesses that fill the other 3 places. The current guesser came from the Mac. It is tiny (a hidden size of 256 and a single bend per number), and learned from about 600,000 words.

On prompts from outside the benchmark it gets the first word right 38% of the time, the second 35% and the third 34%, if the ones before it were right. That gives 1.56 words per pass if it always guesses.

Three things should help, and all of them are cheap in the engine:

1. **More to learn from.** The engine writes about 160 words a second when it answers normal questions. A changed copy that answers 64 prompts at once writes about 800, so half an hour gives 1.5 to 2 million words.
2. **A larger network:** twice the width, and a real hidden layer: z = b + D relu(C norm(b))^2 with b = V h + E[word].
3. **A real training run:** the trainer is written from scratch in CUDA, with the matrix product on the tensor cores, instead of NumPy on a CPU.

A first test on 150,000 words, after one minute of training: 43%, 48% and 54%, so 1.74 words per pass instead of 1.56.

**Prediction:** with all the data, about 55%, 55% and 57%, so about 2.05 words per pass on those texts, x1.3. The benchmark gets 1.8 words per pass now, partly by copying from the text, which doesn't get better. So I expect x1.15 there. Cost: 8 MB more to read per pass (0.3% of the time) and about 25 MB more memory (-0.4%). **Decode x1.15, prefill x1, memory x1.01, score +14%.**
