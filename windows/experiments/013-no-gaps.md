# 013: memory that nobody uses

**Idea:** D3 (new) · **Branch:** `win/013-no-gaps` · **Date:** 2026-12-29

## Before coding

**Where the memory goes:** the engine takes 3,107 MB in my own test, after a text of 1,152 tokens. I counted what it asks for, and compared that with what it gets:

| | MB |
|---|---|
| Arrays: asked for | 2,573 |
| Arrays: ends of 16 MB pieces that stay empty | **241** |
| KV cache, 5 blocks | 47 |
| CUDA itself, on the card | about 150 |
| CUDA itself, in RAM | 80 |
| Our own buffers in RAM | 14 |

**Two parts are used by nobody:**

1. **The empty ends.** Arrays are placed one after the other in pieces of 16 MB. When the next one doesn't fit, a new piece is started, and the end of the old one is lost. A large matrix takes 4.7, 9.4, 14.2 or 18.9 MB, so that happens all the time.
2. **The stack.** CUDA reserves 1 KB for each thread that the card can hold: 46 cores x 2,048 threads = 94 MB. Kernels need a stack for function calls that the compiler can't resolve. Ours have none, and the driver adds what a kernel really needs when it starts. An empty CUDA program takes 146 MB on the card, and 72 MB with that limit set to 0.

**The change:** remember every gap, and put each new array in the smallest one that is large enough. The small arrays, 156 MB in total, fill the gaps that the large ones leave. I simulated this with the engine's list of 1,095 arrays:

| Piece size | As now | Smallest gap that fits |
|---|---|---|
| 4 MB | 2,796 | 2,582 |
| 8 MB | 2,745 | 2,577 |
| 16 MB | 2,814 | 2,579 |
| 64 MB | 2,819 | 2,617 |

And one line sets the stack limit to 0.

**Prediction:** memory -235 MB for the gaps and about -60 MB for the stack: 3,107 → 2,812 MB. Score (3,107 / 2,812)^0.5 = +5.1%. Speed should not change at all, since no kernel changes.
