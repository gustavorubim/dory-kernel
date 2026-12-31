# 061: fill the last round when reading a prompt

**Idea:** C8, share the matrices evenly over the warps in the last round · **Branch:** `win/061-last-round`, on top of [060](060-more-text.md) · **Date:** 2026-12-31

## Before the judge

**What I saw:** 8 tokens take 15 ms to read, 12 tokens take 32 ms, and 64 tokens take 37 ms. For prompts, a job is 16 rows, all columns and 32 tokens, and one warp does it alone. The card has 46 × 16 = 736 warps, and the time goes up in whole rounds of about 160,000 cycles:

| 12,288 × 3,072 | Jobs | Rounds needed | Rounds used |
|---|---:|---:|---:|
| 32 tokens | 768 | 1.04 | 2 |
| 64 tokens | 1,536 | 2.09 | 3 |
| 128 tokens | 3,072 | 4.17 | 5 |
| 256 tokens | 6,144 | 8.35 | 9 |

The last round is nearly empty and takes about as long as a full one, because each warp still waits for its own 48 reads in a row. A matrix of 256 rows never fills even one round. C8 noted this after 014 and called it too small alone.

**The change:**

1. **Cut the last jobs.** If a core has at most half as many jobs left as warps, 2, 4, 8 or 16 warps share each job. They cut its columns into equal pieces, and the first of them adds up.
2. **Three edits of the assembly climb** that C++ still lacked: a wait before each strip of rows instead of inside it ([D023](../asm/derived/experiments/D023-tile-spacing.md)), and fixed sizes instead of sizes read from memory ([D024](../asm/derived/experiments/D024-down-strides.md), [D025](../asm/derived/experiments/D025-dense-widths.md)).
3. **Only as many tokens as there are.** The drafter's part of a prompt pass always computed six tokens per core, even for a prompt of 25 tokens.

Milliseconds to read a prompt, median of three, on texts that the judge doesn't use:

| Tokens | 8 | 24 | 32 | 40 | 64 | 96 | 128 | 256 | 512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 060 with the three assembly edits | 14.9 | 32.6 | 33.3 | 35.7 | 37.5 | 48.7 | 59.1 | 100.1 | 201.1 |
| **061** | 15.0 | **26.1** | **26.6** | **31.2** | **33.2** | **46.1** | **52.9** | **96.7** | **194.0** |

**Prediction.** The judge reads prompts of 25, 36, 96 and 1,024 tokens. From the table: about 526 ms for 060 and 490 ms for this, so prefill ×1.073, on top of 060's ×1.022. Decode stays at 060's ×1.016 and memory at ×1.000. The score: 1.016 × (1.022 × 1.073)^0.25 = ×1.040, so **+4.0%**, and the bar is +3.2%.

**If I'm wrong:** the sums are added in another order now, so a text could come out differently. The gates would show that.

## What didn't work

- **All cores on the same tokens.** My first version gave out the jobs in whole rounds over all cores. Prompts of 160 to 600 tokens got 3 to 7% slower. The likely reason is that all 46 cores then ask the L2 cache for the same inputs at the same moment.
- **Several small rounds at the end** (4 jobs with 4 warps each, then 1 job with 16). That fills the warps best, but every small round fetches all inputs again, 393 KB per core, and 65 to 200 tokens got slower.

## Between the attempts

Attempt 1 was invalid, before anything was measured: the branch started from 060's branch, so 060's note counted as a foreign file. I merged `main` into it. The engine is unchanged.
