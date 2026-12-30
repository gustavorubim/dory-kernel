# 021: the guesser that was trained on the PC

**Idea:** Windows 015, brought over · **Branch:** `exp/021-wider-guesser` · **Date:** 2026-12-29

## Before coding

**On Windows** a larger guesser, trained there on 1.7 million words, made decoding x1.079 faster. It learned from the hidden states of the same model with the same weights, and those don't depend on the machine. So its weights should work here as they are. Only the code that runs it has to be written again: there it is CUDA, here it is C++ on the CPU.

**What changes in the network:** twice as wide (512 instead of 256), and a real hidden layer of 2,048:

    now:  z = a + d max(a, 0)                  a = V h + E[last word]
    new:  z = a + D relu(C norm(a))^2          odds = softmax(U norm(z))

**Prediction.** Words per pass on the benchmark, counted on both machines before (the Mac checks fewer guesses, because checking costs it more):

| | Chat | Code | Maths | Long |
|---|---|---|---|---|
| Windows, old guesser → new | 1.37 → 1.49 | 2.40 → 2.89 | 1.84 → 2.23 | 2.15 → 2.31 |
| Mac, old guesser | 1.44 | 3.17 | 1.83 | 2.38 |

Code is already near the most possible here (4 words), so I expect less from it. On average about x1.08. The CPU has to read 38 MB for three guesses instead of 18, at about 50 GB/s 0.4 ms more in a pass of 40 ms, -1%. Memory +13 MB, -0.2%. **Decode x1.07, prefill x1, memory x1.005 more. Score +6.5%**, just over the bar of +5.3%.

## Measured before judging

Passes over 28 prompts, which don't depend on heat, times what each kind of pass costs. The words are identical.

| Prompts | Main | 021 | 021, and 18 ms per word in the rule |
|---|---|---|---|
| Benchmark (4) | 51.1 tok/s | 55.0 | 55.6 (+8.9%) |
| Holdout (4) | 37.1 | 42.9 | 43.0 (+16%) |
| Varied (20) | 51.8 | 52.0 | 52.3 (+1%) |

The rule for how many words to guess still counted with the speed of the engine two experiments ago, 22 ms per word. It is 18 now.

The varied prompts gain nothing because the old guesser was trained on prompts of just that kind (see the correction in 018).

On the CPU a guess of three words takes 0.80 ms instead of 0.58. That is twice as long as the best case, because the CPU has just been waiting for the GPU and runs slowly at first.

The Mac's own trainer is gone, since it can't make this network. The new one is in `windows/src/guesser/`.

## Result

**Verdict:** merge, attempt 1 · **Score ratio x1.088**, won 5 of 5 rounds · decode 48.14 → 52.69 tok/s (x1.095), prefill 217.8 → 222.0, memory 2.834 → 2.821 GB, answers identical (KL 8e-8)

The Mac was warmer and busier than in the morning, so both engines were about 7% slower than the 51.7 tok/s that 018 recorded. The judge runs them in turns, so the ratio holds, but the score in the ledger (4.94) looks like a smaller step up from 018 (4.92) than it was.

## Why

Predicted x1.07 for decoding, counted x1.089, measured x1.095. The one thing I got wrong was memory: it went down by 13 MB instead of up. The new matrices are used where they lie in the program file. The old code copied them first, so they were in memory twice.

Per prompt (pass counts): chat x1.05, code x1.08, maths x1.17, long x1.07. On the holdout x1.13, x1.34, x1.04 and x1.16. So this gain is not one lucky prompt, unlike in 018.

On Windows the same network gave x1.079. A pass with three guesses costs 1.15 times a plain one there and 1.26 times here, so I expected less on the Mac. But the Mac also started from fewer words per pass on most prompts.

## Lesson

A drafter is data, not a kernel. The state it reads comes out of the same model on any machine, so what one machine learned works on the other without a change. Only the few loops that multiply its matrices had to be written again.

**Sources:** [Windows 015](../../windows/experiments/015-trained-here.md), and the weights from its commit 2234b92.
