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
