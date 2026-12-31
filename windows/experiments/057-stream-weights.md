# 057: read weights once, and read inputs in one piece

**Idea:** two edits proven in the assembly climb, D003 and D005 · **Branch:** `win/057-stream-weights` · **Date:** 2026-12-31

## Before coding

**Hypothesis:** the assembly climb edited the machine-level code that the compiler makes from 055, and two of its edits brought most of its gain. Both can be said in C++, so the ordinary engine can have them too.

1. **Weights stay out of the L1 cache** (D003). A pass over a few words reads each weight once. Storing it in a core's small L1 cache is useless, and it pushes out the inputs, which are read again for every row. `ld.global.L1::no_allocate` reads without storing. Prompts keep the cache, because D006 showed that their tiles do read weights again nearby (-5.4% without).
2. **The split inputs are read 16 bytes at a time** (D005). For prompts, an input is kept as two halves, 8 bytes each and next to each other. The compiler read them with two instructions, because it could not know that the pair starts at a multiple of 16. `alignas(16)` tells it.

**Prediction.** The other agent tried this very patch outside the official judge (`windows/asm/derived/port`, P002, on `win-asm/port-055`): decode ×1.027, prefill ×1.080, memory ×1.000, better in 5 of 5 rounds, and all 44 million raw scores the same to the last bit. By the score's formula: 1.027 × 1.080^0.25 = **+4.7%**. The bar is +3.16%.

**If I'm wrong:** the judge's rounds were noisier than its study, or `main` has changed.

## Decision

**Merge** at `29c573b`. The Windows judge recorded a **4.07%** median paired gain, five wins in five rounds and a weighted score of 6.71255. The threshold was 3.158%. The [official ledger](ledger.jsonl) names parent `733ab82`. The subsequent assembly integration left the Windows engine inputs and judge unchanged.

| Metric | Windows 055 | Windows 057 |
|---|---:|---:|
| Decode tokens/s | 297.37 | 303.64 |
| Prefill tokens/s | 2,012.68 | 2,170.99 |
| Counted GB | 2.86806 | 2.86792 |

Mean KL was 8.247e-8, top-1 agreement 100%, and token gap zero. The deployed drafter is still `seven_all`.

The improvement was smaller than predicted. Prefill rose 7.87%, close to the separate transfer study, while decode rose 2.11%. The paired trial tests the combination. The separate [D003](../asm/derived/experiments/D003-confirm-streaming.md) and [D005](../asm/derived/experiments/D005-load-halves.md) trials explain why cache behavior matters during decode and aligned reads matter during prompt processing. The assembly line retains its original 055 reference.
