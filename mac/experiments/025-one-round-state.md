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
