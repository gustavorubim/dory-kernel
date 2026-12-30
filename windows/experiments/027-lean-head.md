# 027. Smaller tiles in the eight-token choice kernel

**Branch** `win/027-lean-head`

## Before coding

**Idea A22.** The eight-token choice kernel still requires 544 bytes of stack per thread after 026, versus 312 in the body. Separate the causes by compiling smaller output-head tiles and smaller drafter projection tiles. Both operations run in the same kernel. Keep the first improvement that reduces stack without making the full pass slower. Only the eight-token path changes. Preserve the proven bounds and exact CPU check.

**Prediction.** Two output rows instead of four halve 32 accumulators and the live packed weights. Four drafter vectors at a time instead of eight save 64 inputs per lane. Getting the stack down to the 312-byte body saves 232 × 94,208 = 21.9 MB, or 0.38% score. If the roughly 2 million cycles spent on the head of a long pass shrink by a quarter in 20% of passes, the gain is 0.5 × 0.2 / 26 = 0.38%. Decode ×1.004, prefill ×1.000, memory ×0.992. **Score +0.8%**. If it only helps memory, record that finding for later.

**Sources.** [025](025-conditional-seven.md), [026](026-draft-one-row.md), local CUDA compiler output.

## Result

**MERGE** on 038eb56, attempt 1. Median paired score change +0.33%, 5 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.201. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 286.65 | 286.55 |
| Prefill tok/s | 1995.04 | 1996.42 |
| Memory GB | 2.88708 | 2.86999 |

## Why

The eight-token kernel had two independent sources of register pressure. Here is the stack per thread from cuobjdump, and timings over 24 varied prompts (all 895 passes, equal generations). The control is the mean of two rebuilt runs. Other rows are individual exploratory measurements.

| Rows per head tile | Projection input | Stack bytes | Decode tok/s |
|---:|---|---:|---:|
| 4 | Eight private vectors | 544 | 245.64 |
| 2 | Eight private vectors | 400 | 245.63 |
| 4 | Four private vectors | 528 | 245.66 |
| 2 | Four private vectors | 112 | 245.09 |
| 1 | Four private vectors | 96 | 240.66 |
| 2 | Direct shared reads | 112 | 245.47 |

The final version reads inputs directly from shared memory in the existing projection loop for all pass widths. This also removed the private copy and shortened the source. Only the eight-token head changes its tile. The expected memory saving of about 22 MB was close to the measured 17.1 MB. The eight-token body now sets the stack maximum at 312 bytes.

**Correction during 028.** The initial 239.56 and 240.14 tok/s controls were the 025 executable left on disk from judging 026. Rebuilding both revisions and alternating them gave 245.69 and 245.59 for 026, 245.91 and 245.26 for 027. All generations agreed. This confirms the negligible speed difference seen by the judge, which rebuilt both engines independently.

## Lesson

Reducing a private array in one operation can leave a kernel almost as expensive if another operation still needs a large stack. Check the compiled kernel after each change. Count this as simpler code using less memory.
