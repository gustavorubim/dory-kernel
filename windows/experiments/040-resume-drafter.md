# 040. Run the accepted row in a dedicated drafter kernel

**Branch** `win/040-resume-drafter`

## Before coding

**Idea A7.** The projection and first note still use every verifier row. Since [026](026-draft-one-row.md), later steps resume only the accepted row and are already launched separately. The launch nevertheless dispatches through the head kernel, including unrelated normalization and shortlist code, with 1024 threads for 512 features. Give resumed drafting its own loop over consecutive steps and tune the block size. Keep the same synchronization counter, two-layer network, exact token decisions, prompt scoring and timings.

**Prediction.** [031](031-pass-prices.md) put three guesses at 0.229 ms and the occasional extension at 0.241 ms. If less code and 512 threads save 25% of 0.229 + .18 × 0.241 = 0.272 ms in a 10 ms pass, decode ×1.007, prefill ×1.000, memory ×1.000, **score +0.7%**. Fewer warps will make each do more rows of the vocabulary and can increase time. Check acceptance and output across prompt mixtures.

**Sources.** [010](010-five-bit-head.md), 026, 031, the live profile after 036 and the engine's launch and guess functions.

## Result

**REJECT** on 3d577a7, attempt 1. Median paired score change +0.85%, 5 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.401. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 293.27 | 295.21 |
| Prefill tok/s | 2007.32 | 2009.16 |
| Memory GB | 2.86785 | 2.86806 |

## Why

The dedicated kernel with 1024 threads gained 0.43% and 0.52% on 24 fresh and 48 real1 prompts with two alternating orders and 160 generated tokens. At 768 threads the gains were 0.57% and 0.65%, at 640 they were 0.61% and 0.71%, and at 512 they were 0.56% and 0.73%. At 1024 threads each thread used 64 registers and eight stack bytes. At the three smaller sizes it used 72 registers and no stack. All outputs and estimated pass counts agreed. The 512-thread launch covers one feature per thread.

The official judge saw a repeatable but small gain. The median memory difference was about 0.21 MB. The change adds 16 net lines including another kernel and launch path.

## Lesson

The original kernel bundles unrelated work even though the later drafter steps always run on one row. Consider specializing the remaining one-row routines and their scratch space when returning to the engine. Keep the branch for review. Do not use these lower costs to score training until a corresponding engine is accepted.
