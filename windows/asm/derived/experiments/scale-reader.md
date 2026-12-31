# Scale reader study on D029

## Prediction before coding

Use the actual four-input entry point and all 23 GPU MLP up matrices through a local CUDA Driver test harness. Keep a correct unmodified D029 control and compare output bits. This is a kernel measurement, separate from the promotion ledger and the held-out workloads. No wrong-answer ceiling or model change.

For NVFP4 each of the 12,288 rows has 192 scale codes. The maximum within-row spread over all 17 matrices is 45. A 6-bit delta from the row minimum always fits. For each warp and four consecutive rows place 32 low 16-bit words, 32 remaining bytes and four base bytes per four rows shared by all six warps of the row group. That costs 3/4 plus 1/192 of the original scale storage. At unchanged bandwidth the expected throughput ratio is 9 / (8 + .75 + 1/192) = 1.028. Also test an uncompressed interleaved layout with one 32-bit load per lane to isolate any gain from read count alone.

The six MXFP8 up matrices use codes 112 through 118. A 16-bit word holds four four-bit offsets, each shared by four lanes. At unchanged bandwidth the expected ratio is 33 / 32.5 = 1.015. An uncompressed interleaved control separates vectorization from packing. Both projections together account for 23.1% of the length-256 four-row pass. Theoretical decode improvement if only these two times change is 1 / (1 - .125 × (1 - 1/1.028) - .106 × (1 - 1/1.015)) = 1.005. New address arithmetic and shifts can consume that.

Use one 46-block launch per sweep of a format, 512 threads per block, the existing Op and Pass layout, unmodified matrix math and GPU event timers. Include more weight bytes than the L2 capacity in every sweep. Mix the order across rounds and report medians, variation and all raw timing samples. Check all 23 × 4 × 12,288 outputs and each input code. Source material is D029, windows/src/shared.h, the model and [the earlier CPU scan](packing.md).

## Measurement

At 8294526, [18 rotated rounds per layout](scale-reader.json) used 32 complete sweeps per event interval. The native D029 control matched its recorded cubin byte for byte. All 17 NVFP4 and six MXFP8 large up projections were exercised with deterministic float inputs. Linear outputs preceded ReLU and its mask. All 1,130,496 FP32 values matched bit for bit, as did the CPU scale reconstructions. The measurements exclude packing, loading and the other engine steps.

| Format | Original µs | Interleaved µs | Packed µs | Packed paired gain | Packed wins |
|---|---:|---:|---:|---:|---:|
| NVFP4 | 889.09 | 880.96 | 855.93 | 3.902% | 18/18 |
| MXFP8 | 496.04 | 495.97 | 496.13 | 0.023% | 12/18 |

NVFP4 interleaving alone gave 0.923%. Packing saved 9.818 MB per complete sweep as well. MXFP8 already shares each scale among four lanes. Its packed reader gave no convincing gain. Effective rates count requested weight and scale bytes, so they can exceed prior sustained rates if some data is cached.

The NVFP4 improvement applied to just 12.5% of four-input cycles would predict 0.47% overall. A full second scale copy on the GPU would cost about 30 MB for these 17 matrices and penalty of roughly 0.52% on score. Test a one-time conversion inside the current allocation instead. A complete scan found three rows outside the six-bit range in one other NVFP4 projection. A separate minimum for each 32 consecutive scale bytes covers even those three rows exactly. Include every consumer and retain the full precision of the stored code.

Run `python -B derived/scale_reader.py --compile` with the D029 study checkout to reproduce all three native images. Timing is for diagnosis only. The actual promotion path is the normal assembly duel.
