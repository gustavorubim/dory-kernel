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
