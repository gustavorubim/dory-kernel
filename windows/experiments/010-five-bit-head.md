# 010: a smaller output head, with a proven limit

**Idea:** B4, credit to 009 and 017 on the Mac · **Branch:** `win/010-five-bit-head` · **Date:** 2026-12-29

## Before coding

**Hypothesis:** the output head reads 415 MB in every pass, only to find the largest of 131,072 scores. A copy with 5 bits per weight is 264 MB. It gives each score with an error, but also a limit that the error can't exceed. A word whose highest possible score is below another word's lowest possible score can't win. On the Mac that left 1 word in most cases, and 11 or fewer in 90%. Only those are scored with the exact weights, so the answer can't change.

**The copy:** 32 weights share a step, 1/16 of the largest of them, and each is rounded to the middle of one of 32 steps. So no weight is off by more than half a step, and

    |error of a score| <= sum over the blocks of: step / 2 x (sum of |x| in the block)

The sums of |x| are the same for all words, so each core works them out once. Per word the limit costs one multiplication for every 32 weights.

**On the GPU:**
1. Every core scores its words. It stores the highest possible scores, and passes on the best of the lowest possible ones.
2. After one wait, every core knows the best of those, and lists its words that could still beat it. There used to be a wait and a search here already, so this adds none.

**On the CPU:** if more than one word is left, it reads their exact rows from the model file and decides. The file is read, not mapped, so the rows don't stay in memory. The exact head is only sent to the GPU for the `logits` command.

**Prediction:**
- The head takes 2.5 of 25 million cycles in a normal pass, and of 30 in a checking pass. At the same bytes per cycle, 264 of 415 MB take 1.6: decode x1.034.
- Reading a few rows in about half of the passes: some 30 µs each, x0.998.
- Memory 3.388 → 3.237 GB, worth x1.023.
- Together about +5.5%. The bar is +3.2%.

## Result

**Rejected: +3.0%, and a merge needs +3.2%.** It won 5 of 5 rounds, so the gain is real, but it's too small to count.

| | 009 | 010 | |
|---|---|---|---|
| Decode, tokens/s | 196.3 | 198.2 | +0.9% |
| Prefill, tokens/s | 1,499 | 1,499 | 0 |
| Memory, GB | 3.388 | 3.249 | −4.1% |
| Score | 3.64 | 3.75 | +3.0% |

All 8 texts are the same as before, every layer matches the reference, and the gates see no difference at all (KL 8e-8, top-1 100%).

**The head itself did what I predicted:** 2.47 → 1.56 M cycles for one token, 2.52 → 1.75 M for four. Memory did too. Decode didn't: +0.9% instead of +3.4%. Three things ate the difference.

### 1. The CPU had far too much to check

The first version made decoding 17% *slower*, though the GPU was faster. In half of the chat passes, 78 or more words were left, not 1. Three changes fixed that:

- **A tighter limit.** Half a step times the sum of |x| assumes that every rounding error is as large as possible. The length of a row's actual errors times the length of x is also a proven limit (Cauchy-Schwarz). It's no smaller on average, but much smaller for the rows with the largest limits.
- **A higher bar.** The GPU used to keep every word that could beat the best *proven* score. Real errors are about 1/55 of the limit, so the best rough score minus 1/8 of its limit is almost surely reached. That is a guess, but the CPU checks it: if the winner's exact score reaches the bar, no word below the bar can win. If not, the CPU looks at all words.
- **The likeliest words first.** The CPU takes them by their highest possible score, and stops when the next one can't win any more.

In chat, 15 rows per word are left to read, and 1 to 3 in the other texts. In the end the file is mapped after all, unlike planned above: that is simpler, and costs some 10 MB of memory.

### 2. New code slowed down old code

With the new head in the kernel, skipping zeros took 2,970 instead of 2,430 kcycles, though not a line of it had changed. A kernel gets its registers and its layout as a whole, so a large new function makes the compiler decide differently everywhere. Choosing the next words is now a kernel of its own, launched right behind the other. All the old steps are back at their old speed, and the second launch costs too little to measure.

### 3. The guesser starts from the wrong word now and then

It continues from the best *rough* word, because the exact one is only known later. In 1 of 164 states that's another word, and the guesses are wasted. In the "code" text, one pass more was needed: 107 instead of 106 for 200 words.

### What didn't help

| Idea | Outcome |
|---|---|
| **4 bits**, and the errors along 64 fixed directions stored in bytes. Half of \|x\|² lies along those, so the typical error is as small as with 5 bits. | GPU another 1% faster and 42 MB less. But the *limit* only shrinks by 30%, not by half, so 103 rows per word were left in chat. Decode −1%. |
| Asking for the next weights before working on the current ones | No faster, or slower. The memory is the limit, not the waiting. |
| Keeping the warps in step while skipping zeros | No faster |
| A flag in memory that the CPU watches, instead of waiting for the kernel's end | No measurable difference |

An early test of 4 bits looked good because its 164 states came mostly from easy texts. It was the engine on all 8 texts that showed the problem.

## Learned

- **A proven limit is far from the usual error, here by a factor of 55.** Rounding more coarsely saves bytes in proportion, but the words that can't be ruled out grow much faster: 15 → 103 for one bit.
- **Code in the same kernel isn't independent.** If an unrelated step gets slower, try a separate kernel before looking for a reason in the step.
- **Cycles on the GPU aren't tokens per second.** The version with the fewest cycles was the slowest.

The branch is worth picking up again together with something else. If more guesses are checked per pass, the head's share of the time grows, and so does this gain.
