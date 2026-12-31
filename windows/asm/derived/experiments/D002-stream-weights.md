# D002 · Bypass L1 allocation on dense weights

## Prediction before coding

Parent 0784d62. Keep activation and scale reads unchanged. A warp loads a stripe of packed weights once for a verified group, while many warps need the same activation vectors. A four-row 3072-wide vector set occupies 4 × 3072 × 4 = 49,152 bytes. Each SM sees about 21.2 MB / 46 = 461 KB of packed traffic for a single NVFP4 up projection. Test ld.global.L1::no_allocate on matrix words to protect activation lines during that stream. D001 showed a pure global address qualification was nearly flat.

If fewer activation misses save 6% on roughly 60% of decode, predict 1 / (1 − .60 × .06) = 1.037× decode and score. Expect unchanged prefill and memory. Hidden risks are lost sharing between partial reads, instruction scheduling and L1 write policy interaction. Preserve all FP operations.

Sources include D000, D001 and the matrix layout in Windows 055 kernels.cu.

## Attempt 1 and prediction for attempt 2

**Reject** at a1b5df637. Paired score 2.481%, 5/5 wins. Decode 306.896, prefill 2015.415, 2.867905 GB. Score 6.659650. KL 8.2470e-8, top-1 1, gap 0. Matched 240+128 tokens. Dedicated 2876313600, shared 81788928 bytes, 8029 MiB free. All pairs remain in [the ledger](ledger.jsonl).

The 48 one-use dense LDG.E.NA sites helped, but the median was 0.68 percentage points short. Extend the same policy to the high nibbles, low bits and packed scales of the approximate output projection. They stream 264 MB for a single pass while all warps reuse inputs. At 7.2% of four-row time, a 10% reduction would compound to 1.0248 / (1 − 0.072 × 0.10) = 1.0322×. Expect flat memory and prefill. Keep scales of the body unchanged.
