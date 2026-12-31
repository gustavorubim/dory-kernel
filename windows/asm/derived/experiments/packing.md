# Lossless traffic study after D026

## Prediction before coding

Gustavo shared a recommendation to reduce the bytes transferred for each four-input pass. On the measured D025 development request the large NVFP4 and MXFP8 up projections accounted for 12.5% and 10.6% of the four-input pass. An NVFP4 scale byte per eight bytes of weights costs 1/9 of this traffic. An MXFP8 scale byte per 32 costs 1/33. If every scale fit in half the space for free, these two groups alone could save 0.125/18 + 0.106/66 = 0.855% of total time at the same bandwidth.

First measure every eligible tensor. Omit the CPU-only conditioning projections. Keep sparse down and dense traffic separate. Count the recurrent layers twice in a K=2 scan. Quantify the entropy of raw weights and scales and round-trip a block scale packing scheme including headers, alignment and raw escape. Check the narrower seven-bit FP8 weight proposal on every block. Predict any practical gain will be smaller than the quoted 7% ceiling. No altered model, inference, judge or held-out data is needed.

Local sources include the Windows 055 loader, the saved D025 profile at length 256 and the earlier exploratory scripts build/entropy.py, build/pack7.py and build/scales.py. The earlier scripts already investigated packing statistics. They did not test an integrated Windows inference path.

## Findings on the pinned model

[Full counts](packing.json) come from `python -B packing.py`. The two files include 307 GPU projection matrices. This calculation counts 14 input layers once, 24 central layers twice and 14 output layers once. It counts one full sweep of the dense weights. A real sparse down projection skips columns, so the down counts describe a full sweep only.

| Dense K=2 sweep | Original MB | Packed MB | Saved MB |
|---|---:|---:|---:|
| NVFP4 scales | 145.889 | 88.691 | 57.198 |
| MXFP8 scales | 33.006 | 7.315 | 25.691 |
| MXFP8 weights, optimistic | 1056.178 | 966.001 | 90.177 |

Every scale byte round-tripped using 256-element pages, one 32-bit offset, bit count and base per page, and one aligned 32-byte sector per bit plane. Each page still needs a metadata read and bit extraction. The 82.888 MB saved represents 3.35% of the 2477.488 MB dense stream, or about 0.186 ms at 446 GB/s before unpacking overhead. The 055 host uploads dense weights verbatim. A production encoder needs a permitted preparation pass and matching consumers in both the decode and prompt paths.

For FP8 the simulation encodes magnitudes 63 to 126 and sign in seven bits. Exceptional values retain both byte position and original code. It uses a raw fallback for 16 or more exceptions. All compact pages reconstructed exactly. Only 54.78 MB out of 1,056.18 MB were exception-free in groups of 256. Its size estimate charges a page header and the exceptions but omits a separate random access index. For NVFP4 the per-matrix zeroth-order entropy of 1,167.11 MB of dense nibbles was already 1,158.08 MB. That leaves very little room with independent codes.

Even combining both approaches removes roughly 7% of **dense traffic**, with other work untouched. This does not establish 7% faster end-to-end inference. Keep a correct baseline for any subsequent GPU study. A kernel that drops scales cannot qualify.

## CUDA transfer

The separate win-asm/port-055 study at 63e3cfd measured the D003 and D005 changes in CUDA. The first explicit-load patch gave +3.16% while compiler-scheduled aligned loads gave +4.58% over 055 with 5/5 paired wins and no mismatched scores. Use windows/asm/derived/port/D003-aligned.patch from that branch for a possible future official Windows trial. Neither study issues a merge verdict.
