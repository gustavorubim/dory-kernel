# 012: store less

**Idea:** B4 again, with D2 · **Branch:** `win/012-store-less` · **Date:** 2026-12-29

## Before coding

**Where the memory is:** the engine takes 3,388 MB. Two parts are larger than they need to be:

- **The output head** holds 131,072 rows of numbers that are only used to find the best word. Experiment 010 replaced it by a 5-bit copy that finds the few words that can still be the best, and checked those exactly in the model's file. It saved 139 MB and made decode 1% faster, for +3.0%. It needed +3.2%.
- **The KV cache** is reserved for 4,096 tokens as soon as the engine starts: 9 attention layers x 2 x 4,096 x 1,024 numbers of 16 bits = 151 MB. The longest text in the benchmark has 1,152 tokens, and most chats are shorter than 4,096.

Neither is large enough alone, so this branch does both. They have the same purpose and don't touch each other.

**Hypothesis:** the cache can be a list of blocks of 256 tokens, each made when the text reaches it. A block holds 9.4 MB for all layers together, so little is wasted. The attention kernel already has each warp take every 16th or 32nd past token. If it goes through the blocks one by one, the warps still do the same work, and only look up one address more per block.

**Prediction:**

| | Memory, MB | Decode |
|---|---|---|
| Now | 3,388 | 1 |
| 5-bit head (measured in 010) | -139 | x1.01 |
| KV cache: 5 blocks of 9.4 MB instead of 151 MB | -104 | x1 |
| Together | 3,145 | x1.01 |

Score (3,388 / 3,145)^0.5 x 1.01 = +4.8%. Prefill should not change. The first pass that reaches a new block has to wait for its memory, which I expect to take less than a millisecond, 5 times in 1,152 tokens.

**If I'm wrong:** the longer way to an address will slow down attention, which is 7% of a prompt.
