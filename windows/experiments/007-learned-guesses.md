# 007: guess from what the model is thinking

**Idea:** B3, credit to 016 and 018 on the Mac · **Branch:** `win/007-learned-guesses` · **Date:** 2026-12-29

## Before coding

**Hypothesis:** copying only helps when the text repeats itself. The Mac climb trained a tiny network that guesses the next three words from the model's own hidden states, at three depths. It learned from this model's answers, so its numbers hold here too, and `guesser.bin` is copied as it is. The code is new.

    a = V h + E[last word]     z = a + d max(a, 0)     odds = softmax(U z)     then a = A z + E[guess], and again

**On the GPU instead of the CPU:** the network reads 2 MB for V, and 5 MB for U in each of three rounds. This CPU reads some 40 GB/s with one core: 0.4 ms, or 4% of a pass. The GPU needs about 0.05 ms. The hidden states are there already, and so are the cores.
- All cores share the work of V and U.
- The rest is small: every core repeats it for itself, which costs less than waiting for each other.
- After a pass, the CPU gets three guesses and their chances for every word that was checked.

**How many guesses to check:** as many as should gain the most time, by their chances and the measured price of a pass. Copying competes on the same terms.

**Prediction:** on the Mac, learned guesses brought x1.32 on top of copying, in three steps. A checking pass is a bit dearer here (x1.32 against x1.23), so x1.25 in decode. Memory +14 MB, -0.2%. Score x1.25.

## Result

**Verdict:** merge · **Score:** 2.901, +22.0%, won 5 of 5 rounds · decode 128.1 → 157.7 tok/s, prefill 1,493 → 1,452, memory 3.371 → 3.388 GB, answers identical

**Was the prediction right?** Yes: x1.23 for decode, x1.25 predicted. The three guesses take 0.7% of a pass. A pass that checks them costs 1.4 times a normal one, a little more than the 1.32 of 006.

**Read this number with care**, as with 006. Tokens per second in my own quick test:

| | 006 | 007 | |
|---|---|---|---|
| Benchmark, 4 prompts | 122 | 155 | x1.26 |
| Holdout, 4 prompts | 107 | 117 | **x1.09** |

The network never saw the benchmark: the Mac notes 016 and 018 describe its training text and how the overlap was checked. But the benchmark's questions resemble that text more than the holdout's do. For ordinary text, expect some 10%.

**Prompts got 11% slower at first**, though no line of their kernel had changed. All operations are compiled as one big function, and the new code made the compiler arrange the matrix kernel for prompts differently. `tiles` is now a function of its own (`__noinline__`), out of reach of such luck: 1,290 → 1,440 tok/s.

**Learned:**
- Guesses must compete on price. A checking pass costs 1.4, so a guess with a chance below about 40% is not worth it, wherever it comes from.
- On this PC the network belongs on the GPU. The hidden states are there already, and memory is ten times as fast as the CPU's.
- In one big kernel, a change can slow down code it doesn't touch. Compare the cycles of *all* operations, not only the one you worked on.
- A test on a busy PC is worthless: with another program's tests running, both engines were 17% slower. The judge waited for a quiet moment.
