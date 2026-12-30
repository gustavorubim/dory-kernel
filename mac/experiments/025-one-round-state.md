# 025: the recurrent state in one round

**Idea:** Windows 014 (and B5), brought over · **Branch:** `exp/025-one-round-state` · **Date:** 2026-12-29

## Before coding

**On Windows**, 014 made four small kernels for prompts faster: prefill x1.165, score +5.0%. The two that mattered most were attention and the recurrent state (GDP).

**What they cost here**, from a profile of a prompt of 1,024 words:

| | Share of the time, Windows | Mac |
|---|---|---|
| Attention | 8.5% | 1.8% |
| Recurrent state | 10.5% | 8.3% |
| Splitting inputs for the tensor cores | 3.7% | doesn't exist |
| Convolution | 2.3% | 0.7% |

So I leave attention alone: even if it took no time at all, the score would gain 0.5%. The state is worth a try, all the more because it also runs in every pass that writes: 36 times, and up to 30 times more to replay the guesses that were right. In a pass of four words that is about 3 of 44 ms.

**The algebra from Windows.** For each word, the state S (64 numbers per row) answers to three keys in turn, and changes after each: S' = S + s0 k0. Then it answers to a query. The kernel walks over S three times per key: k·k, S·k, and the change. But S'·k1 = S·k1 + s0 (k0·k1). So all four answers can be worked out in one walk, before S changes, and all three changes in a second one. The products of the keys with each other are the same for all 32 rows of a head, so each lane works out 2 of the 64 columns, and the lanes add them up.

| Walks over 64 numbers, per word | Now | New |
|---|---|---|
| Decay | 1 | 1 |
| Keys and query with themselves | 4 | 0 (shared by the lanes) |
| S with keys and query | 4 | 4, together |
| Changes of S | 3 | 3, together |

**Prediction:** 8 walks instead of 12, so a third less arithmetic, and about 25% less time for this kernel. Prefill x1.02, decode x1.02. **Score +2.3%.** Too small alone, like 022 and 024.

## While building

(The state is updated 34 times per pass, not 36: that is how many layers have one.)

**The step alone**, in µs per layer:

| | 1 word | 4 words | 256 words |
|---|---|---|---|
| Main | 32 | 63 | 2,694 |
| One round, as predicted above | 29 | 57 | 2,392 |
| **One round, and 8 rows per SIMD group instead of 32** | **26** | **42** | **1,272** |

One round alone gave 11% in prompts instead of the 25% I expected. So arithmetic was not all of it.

**The second change** wasn't in my prediction. Each lane kept a whole row of the state, 64 numbers, and each of the 32 lanes read all 64 numbers of all four keys: the same numbers 32 times. Now four lanes share a row, so each holds 16 numbers and reads a quarter of every key, and they add up their parts. There are 4 times as many SIMD groups, which also divide better among 10 cores than 96 did.

**New prediction, before judging:** the state's 8.3% of a prompt shrinks by 53%: prefill x1.046. A pass of four words saves 34 x 21 µs = 0.7 of 44 ms, and one of one word 0.2 of 35 ms: decode x1.01, or a little more with the replays. **Score +2%.**

## Result

**Verdict:** reject, attempt 1 · **Score ratio x1.014**, won 3 of 5 rounds, needed x1.053 · decode 53.36 → 53.07 tok/s, prefill 222.3 → 220.7, memory 2.821 → 2.812 GB, answers identical (KL 8e-8, all 8 texts the same)

The Mac became warm during this run, and the rounds differ more than usual. The medians of speed even went down while the ratio went up. So I read this as "no more than 1 or 2%", not as +1.4%.

## Why

**The prediction was wrong for prompts.** The step alone became 2.1 times faster, and whole prompts didn't (x0.99 when timed in turns with main on a cool Mac, with about 1% of noise). The reason: the engine starts this step together with a matrix, z, because neither needs the other's result. I timed the two together as well:

| µs per layer, 256 words | Main | This branch | Saved |
|---|---|---|---|
| The state alone | 2,694 | 1,272 | 1,422 |
| The state and z together | 3,600 | 3,145 | 455 |

The old version had only 96 SIMD groups, and each spent its time waiting for the numbers it had just asked for. Most of the GPU was free, and z used it. So the old version looked expensive in the profile, which runs one step at a time, and wasn't. What is left is 455 µs x 34 layers x 4 chunks = 62 ms of 4.2 s: 1.5% of a prompt, 0.4% of the score.

**In passes of four words** the step takes 42 instead of 64 µs, which is 0.7 of 44 ms.

**Why did Windows gain more?** Its prompts got 16.5% faster, but most of that came from attention and from splitting inputs for the tensor cores. Attention takes 1.8% of a prompt here, and there are no tensor cores.

The branch stays, to be judged together with 022 and 024.

## Lesson

A profile that runs one step at a time says how long each step takes, not how much time you would save without it. If something else runs beside a step, time the two together before you spend an evening on it.

**Sources:** [Windows 014](../../windows/experiments/014-small-prompt-kernels.md), where the algebra comes from.
