# Windows Drafter · Original three-proposal trainer

This directory documents the early trainer that guessed three tokens from the model's hidden states. The engine verifies the proposals. The filename `../guesser.bin` stayed the same when [Windows #025](../../experiments/025-conditional-seven.md) adopted `seven_all`, which can extend three proposals to seven. See the [later training study](../../drafter/README.md) and [seven-proposal evaluation](../../drafter/coupled/README.md).

## Historical training steps

Paths are relative to the repository root unless specified otherwise.

1. **Prompts.** `make_prompts.py` makes 9,463 prompts: the older ones in `mac/src/guess_prompts.txt`, questions on many topics, coding tasks, sums, functions of Python's library (some with a mistake put in) and paragraphs of Git's manual. It leaves out all prompts of the benchmark.
2. **Answers.** `batch.patch` changes a copy of the engine (`windows/src` as of experiment 014) so that it answers 64 prompts at once. Every token of a pass then belongs to another text, with its own memory. It writes the same texts as the real engine, about 5 times as fast, and keeps the hidden states behind every word at three depths, as bytes.
3. **Starting point.** `prepare.py` lists the words that the model used, and shrinks its own embedding and output head to the width of the guesser.
4. **Training.** `train.cu` learns to guess the next three words. It is written from scratch: the matrix product, every gradient and the optimiser. `--check 1` compares each gradient with the measured change of the loss. Of 50 texts, one decides when to stop and one only gives the final result. If two tests in a row are no better, it goes back to the best weights and takes smaller steps, and after the fourth time it stops. The original guesser took 17,500 steps in 19 minutes.
   ```
   train.exe --data DATA --init START --out OUT --attention 1 --seconds 1500
   ```
   `--block 1`, `2` and `3` train drafters like DFlash, DFlash 2 and DSpark instead, `--layers` gives them more layers, and `--tv 0.9 --mix 0` uses DSpark's loss. Experiment 018 compares them.
5. **Export.** `export.py` turns the result into 8-bit numbers, and counts on texts that were kept apart how often a guess is right for each level of the network's own confidence.

| File | Size | What |
|---|---|---|
| `DATA.tokens` | small | for each text its length, the length of its prompt, and the tokens |
| `DATA.states` | 9,216 bytes per token | the hidden states, in units of `DATA.scale` |
