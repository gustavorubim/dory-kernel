# 034. Redistribute the last two prompt passes

**Branch** `win/034-prompt-tail`

## Before coding

**Idea C10.** [030](030-chunk-size.md) found a sharp cost when a prompt barely spills into a second chunk. Keep the current allocation, KV pages and prompt kernels. Move a multiple of 32 tokens out of the penultimate pass when the last would be short. Every prompt chunk after the first needs more than FEW tokens to take drafter notes. Compare a fixed transfer to balancing both chunks on 32-token boundaries, using independent lengths across several pages.

**Prediction.** At 257 tokens the engine took 147 ms versus 114 ms for 256. A 192+65 split at roughly 2100 and 1500 tok/s would take 135 ms, a 9% speedup. If a quarter of prefill time is affected by half that much, expect prefill ×1.011, decode ×1.000, memory ×1.000, **score +0.27%**. The same number of weight traversals limits the upside.

**Sources.** The 030 chunk sweep and read_prompt in the current Windows engine.

## Result

**REJECT** on 2519b59, attempt 1. Median paired score change +0.21%, 5 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.243. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 287.88 | 288.29 |
| Prefill tok/s | 1997.82 | 2001.88 |
| Memory GB | 2.87003 | 2.86982 |

## Why

For two slices of real0 at 31 lengths from 255 to 3977, two alternating orders, all 62 generations agreed. Pooled prefill was 2065.9 tok/s on main. Transferring a fixed 32, 64, 96 or 128 tokens when the remainder was no larger than that amount gave 2082.9, 2092.0, 2079.1 and 2082.3. Filling only the last partial tile to 32 got 2060.1. Balancing the last two chunks, rounding the first up to 32 or 64 tokens, gave 2088.2 and 2101.8.

For CHUNK = 256 the best rule simply takes 192 when 257 through 384 remain. At 257 prefill rose from 1761.5 to 1875.1 tok/s, +6.45%. Near-boundary lengths were overrepresented in this diagnostic. The judge saw only +0.20% prefill. No decode work was changed.

## Lesson

Pass boundaries can improve the latency of a particular length at almost no code cost. The measured aggregate effect was too small to justify promotion. Even five wins can occur with identical engines as seen in the recent control run.
