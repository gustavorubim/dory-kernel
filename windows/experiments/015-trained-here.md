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

## Result

**Verdict:** merge (attempt 2 of 3) · **Score:** 4.547, +7.9%, won 5 of 5 rounds · decode 194.2 → 209.6 tok/s (x1.079), prefill unchanged, memory +0.4%, answers identical (KL 8e-8, the same texts)

Attempt 1 was not measured. It was invalid because I had put the training tools in a new folder, and a branch may only change the engine's source. They are now in `windows/src/guesser/`, like the Mac's trainer in `mac/src/`.

NVIDIA's driver was updated to 621.47 between 014 and this experiment. The judge measured the old best again in the same session, and it was as fast as before.

## Why

**The guesser got much better.** These are texts that it never saw, not even to decide when to stop:

| Right, if the ones before were | First word | Second | Third | Words per pass |
|---|---|---|---|---|
| Old guesser, from the Mac | 39.4% | 34.0% | 33.6% | 1.57 |
| Predicted | 55% | 55% | 57% | 2.05 |
| New guesser | 66.0% | 67.2% | 70.7% | 2.42 |

**But the benchmark gained less than predicted**, x1.08 instead of x1.15. Those unseen texts answer the same *kind* of prompts as the training texts. On 24 prompts that I wrote by hand, it only reaches 1.93 words per pass (the old one 1.55), and speed goes up by 19%. The benchmark's own prompts:

| Words per pass | Chat | Code | Maths | Long text |
|---|---|---|---|---|
| Benchmark | 1.37 → 1.49 | 2.40 → 2.89 | 1.84 → 2.23 | 2.15 → 2.31 |
| Holdout | 1.28 → 1.55 | 1.38 → 1.90 | 1.51 → 1.72 | 1.49 → 1.79 |

The benchmark already gained a lot from copying text that came before, above all for the long prompt. Every pass that copying fills is a pass where the guesser has nothing to add. And a pass with guesses takes 28 million cycles instead of 24, so more guesses also cost more.

**How the training went.** With full steps, it reached 2.33 words per pass on the texts that decide when to stop. Then a driver update reset the card and ended that run. It carried on from the saved network with smaller steps, which brought 2.40 at once, and two more reductions 2.44. After that, the loss on the training texts kept falling while the unseen texts stayed the same: it was learning them by heart. More of the same training won't help, only more text.

| Learned from | Words per pass on unseen texts |
|---|---|
| 150,000 tokens, 1 minute | 1.74 |
| 1.7 million tokens, 1 minute | 2.05 |
| 1.7 million tokens, 14 minutes | 2.42 |

**The time that the guesser takes** stayed about the same, although it is four times as large: reading 25 MB takes about 0.2 million cycles of 28, and all blocks work on it together.

**The rule for the number of guesses** now uses the measured times (1, 1.09, 1.12 and 1.15 for 1 to 4 words). It hardly matters: on my own prompts, other values gave the same time per word within 1%.

## Lesson

The cheapest speed was not in a kernel. A guess that is checked anyway costs nothing extra if it is right, so better guesses are worth more than faster ones. What limits a small guesser is how much text it has seen, and how much that text is like what it will meet. A test on texts from the same source flatters it: 2.42 there, 1.93 on prompts that somebody else might write.

## Sources

- Distillation of a small drafter from the large model's hidden states: [EAGLE](https://arxiv.org/abs/2401.15077) and [Medusa](https://arxiv.org/abs/2401.10774)
- Squared ReLU, no biases, and scaling to the root mean square, as in Dory itself: [docs/MODEL.md](../../docs/MODEL.md)
- Adam with decoupled weight decay: [AdamW](https://arxiv.org/abs/1711.05101)
