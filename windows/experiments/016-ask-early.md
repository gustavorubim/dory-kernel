# 016: ask for the next weights before waiting

**Idea:** new (not in the backlog) · **Branch:** `win/016-ask-early` · **Date:** 2026-12-29

## Before coding

**Hypothesis:** when it writes words, the engine is limited by how fast it can read the weights from memory. But memory is not busy all the time. After every operation the cores wait for each other, and in between there are small steps that hardly touch memory. In that time nobody asks for the next weights, although the engine knows exactly which ones come next.

From the profile of a pass over one token, 24.6 million cycles:

| Memory has little to do | Million cycles |
|---|---|
| GDP, norms, gates, convolutions, gather, attention | 2.5 |
| Low-rank adapters: 1.5 MB per layer, 10,000 cycles of reading take 28,000 | 1.1 |
| About 200 waits of about 3,000 cycles in the other operations | 0.6 |
| **Total** | **4.2 (17%)** |

The card has a 36 MB cache (L2) between memory and the cores. If every warp asks for its first weights of the next matrix just before the cores wait, they are on their way in the dead time. The instruction for it, `prefetch.global.L2`, needs no register and nobody waits for it.

This doesn't make the small steps shorter. It gives the matrix after them a head start. Data from the L2 cache still has to travel to the cores, at about 500 bytes per cycle instead of 160, so about two thirds of the dead time can be won back at best: 2.8 million cycles.

**Prediction:** I expect to get half of that, 1.4 million cycles. Decode x1.06, prefill x1, memory x1. **Score +6%.**

## Result

**Verdict:** rejected without the judge. The requests saved 1.6% of a pass over one word, but a pass over four words, the more common one, took 3% longer. That can't become +3.2%.

A pass over one word, in thousands of cycles, without and with the early requests:

| Operation | Without | With | Change |
|---|---|---|---|
| FP8 3072x3072, right after attention, GDP or a gate | 2160 | 1620 | -540 |
| NVFP4 12288x3072 | 2901 | 2620 | -281 |
| FP8 12288x3072 | 2549 | 2432 | -117 |
| Norms | 694 | 1012 | **+318** |
| GDP | 648 | 843 | **+195** |
| Gather | 340 | 476 | **+136** |
| NVFP4 3072x12288, skipping zeros | 1170 | 1375 | **+205** |
| **Whole pass** | 21812 | 21473 | -339 |

Asking for fewer weights, or also for the small tables of coming operations, changed little.

## Why

**The requests do work.** The FP8 matrices after a small step got 25% faster, more than memory alone could deliver. Their first weights were already waiting in the L2 cache.

**But the small steps were never idle.** I had counted their time as time in which memory has nothing to do. Memory has little to *deliver* then, but the step is waiting for exactly that little: a few numbers, one after the other. If thousands of requests for weights stand in the queue before them, each of these waits gets longer. The time that the matrices won was lost again in the steps before them. With four words the small steps are longer, so there it is a loss.

I tried two more things in the same place:

| | Decode |
|---|---|
| One warp asks for the description of the **next operation** while the core still works on this one | **+1.9%** |
| An earlier operation asks for the small tables of the coming steps | -0.3% |

The first is not a request for weights, but it helps because it takes one wait out of the chain itself. It goes into the next experiment.

I also checked whether the order of reading matters, since a memory chip is faster if it stays in one row. Five different orders all gave 447 to 463 GB/s.

## Lesson

Bandwidth and waiting time are two different things. A step can use almost no bandwidth and still depend on memory completely. Filling its gaps with other traffic is not free, it makes each of its waits longer. What helps is to remove waits from the chain, not to fill them.

## Sources

- `prefetch` in the [PTX manual](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-prefetch)
