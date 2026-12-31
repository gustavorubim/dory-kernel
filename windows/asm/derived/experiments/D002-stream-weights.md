# D002 · Bypass L1 allocation on dense weights

## Prediction before coding

Parent 0784d62. Keep activation and scale reads unchanged. A warp loads a stripe of packed weights once for a verified group, while many warps need the same activation vectors. A four-row 3072-wide vector set occupies 4 × 3072 × 4 = 49,152 bytes. Each SM sees about 21.2 MB / 46 = 461 KB of packed traffic for a single NVFP4 up projection. Test ld.global.L1::no_allocate on matrix words to protect activation lines during that stream. D001 showed a pure global address qualification was nearly flat.

If fewer activation misses save 6% on roughly 60% of decode, predict 1 / (1 − .60 × .06) = 1.037× decode and score. Expect unchanged prefill and memory. Hidden risks are lost sharing between partial reads, instruction scheduling and L1 write policy interaction. Preserve all FP operations.

Sources include D000, D001 and the matrix layout in Windows 055 kernels.cu.

## Attempt 1 and prediction for attempt 2

**Reject** at a1b5df637. Paired score 2.481%, 5/5 wins. Decode 306.896, prefill 2015.415, 2.867905 GB. Score 6.659650. KL 8.2470e-8, top-1 1, gap 0. Matched 240+128 tokens. Dedicated 2876313600, shared 81788928 bytes, 8029 MiB free. All pairs remain in [the ledger](ledger.jsonl).

The 48 one-use dense LDG.E.NA sites helped, but the median was 0.68 percentage points short. Extend the same policy to the high nibbles, low bits and packed scales of the approximate output projection. They stream 264 MB for a single pass while all warps reuse inputs. At 7.2% of four-row time, a 10% reduction would compound to 1.0248 / (1 − 0.072 × 0.10) = 1.0322×. Expect flat memory and prefill. Keep scales of the body unchanged.

## Attempt 2 and prediction for attempt 3

**Reject** at bf3741e35. Paired score 2.797%, 5/5 wins. Decode 307.019, prefill 2022.351, 2.868011 GB. Score 6.667907. KL 8.2470e-8, top-1 1, gap 0. Matched 240+128 tokens. Dedicated 2876313600, shared 81788928 bytes, 7978 MiB free. All pairs remain in [the ledger](ledger.jsonl).

Applying the cache hint to 126 static output projection loads added about 0.3 points to the median gain across separate batches. The two trials were both positive in all five pairs, but the second missed the threshold by 0.36 points. Try the same bypass on the remaining dense scale streams. For NVFP4 one scale byte accompanies eight weight bytes. If that last stream adds 12.5% of the original 2.48% effect, expect 1.0280 × 1.0031 = 1.0312×. The cache also services repeated MXFP8 scale reads, so this could regress. Keep prompt tensor loads unchanged.

## Result

**REJECT** at d6f316b2e, attempt 3. The paired score changed by 2.748% with 5/5 wins. The speed threshold was 3.158%. The weighted score was 6.676593.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 299.489 | 307.666 |
| Prefill tokens/s | 2021.620 | 2015.888 |
| Counted GB | 2.867941 | 2.868031 |

Paired ratios 1.027479, 1.029781, 1.025062, 1.027827, 1.023805. The absolute score is 2.826% relative to the frozen D000 control. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 13 samples the process reached 2876313600 dedicated bytes and 81788928 shared bytes, with at least 7978 MiB free. See [the ledger](ledger.jsonl).

The last variant bypassed cache allocation on 48 packed body weight sites, 32 body scale loads and 126 head loads. Static register use, the three body instruction counts and the counts of local loads and stores were unchanged. These are disassembly observations. No hardware cache-hit counter was collected.

## Lesson

Bypassing allocation on dense weights consistently helped, with 15/15 paired wins across the three variants. Scales added no clear benefit over attempt 2. All three are below 3.158%. Keep the rejected branches for the owner and investigate integer address costs separately.
