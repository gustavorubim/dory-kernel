# 034. Redistribute the last two prompt passes

**Branch** `win/034-prompt-tail`

## Before coding

**Idea C10.** [030](030-chunk-size.md) found a sharp cost when a prompt barely spills into a second chunk. Keep the current allocation, KV pages and prompt kernels. Move a multiple of 32 tokens out of the penultimate pass when the last would be short. Every prompt chunk after the first needs more than FEW tokens to take drafter notes. Compare a fixed transfer to balancing both chunks on 32-token boundaries, using independent lengths across several pages.

**Prediction.** At 257 tokens the engine took 147 ms versus 114 ms for 256. A 192+65 split at roughly 2100 and 1500 tok/s would take 135 ms, a 9% speedup. If a quarter of prefill time is affected by half that much, expect prefill ×1.011, decode ×1.000, memory ×1.000, **score +0.27%**. The same number of weight traversals limits the upside.

**Sources.** The 030 chunk sweep and read_prompt in the current Windows engine.
