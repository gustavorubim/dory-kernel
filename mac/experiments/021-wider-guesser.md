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
