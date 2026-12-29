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

## Result

**Verdict:** merge · **Score:** 3.967, +7.4%, won 5 of 5 rounds · memory 3,388 → 3,117 MB · decode 191.8 → 197.2 (x1.028), prefill 1,744 → 1,756, answers identical (KL 8e-8, all 8 texts the same)

## Why

**Was the prediction right?** It was too low in both parts.

| | Predicted | Measured |
|---|---|---|
| Memory | -243 MB | -271 MB |
| Decode | x1.01 | x1.028 |

**The memory** saved more than the cache held. The engine places everything in pieces of 16 MB, and when the next array doesn't fit, it leaves the end of the piece empty. The two arrays of the KV cache were 8.4 MB each, an awkward size, so they left more gaps than most. Counting them showed that this is a much larger problem than the cache: the engine asks for 2,573 MB and gets 2,814 MB. Those 240 MB are the next experiment.

**Decode** gained more than the 1% of 010, although nothing in this branch should make it faster than that. The judge's measurements vary by 1% or so from day to day, and 010 may simply have been unlucky. I can't tell the two apart.

**Attention was not slower** for having to look up a block's address: 3.37 against 3.36 million cycles per layer in a prompt. A block holds 256 past tokens, and its address is needed only once for all of them.

## Lesson

Memory that is reserved but not used costs as much as memory that is. Compare what a program asks for with what the system says it has. And an experiment that just misses the bar isn't worthless: 010 lost by 0.2%, and it is most of this win.
