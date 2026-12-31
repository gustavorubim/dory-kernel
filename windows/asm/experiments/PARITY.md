# Assembly qualification

Before coding, 31 December 2026. The [handoff](../../experiments/review-20261231.md) pins the Windows 055 engine with seven_all. Preserve every feature and first establish whether both sides can be compared fairly.

## A0 and A1 prediction

The clean 055 control against itself should give a ratio near 1, all gates green and worst noise below 5%. The stored 3.158% noise remains a floor. The headroom check uses the board's actual free memory.

Start with an independently linked MASM and PTX executable. The first GPU test will exercise real packed model formats, including signed zeros and subnormals. Check all 16 NVFP4 codes, 256 MXFP8 byte patterns and 65,536 BF16 patterns. Expect 65,808 × 4 = 263,232 output bytes. This tests the ABI, rounding and transfer path. It predicts no model speedup.

## Later checkpoints

Compare exact layer and policy outputs before timing. The estimated speed effect of changing the language alone is unknown. The target baseline for comparison is 297.97 decode, 2005.88 prompt tokens/s and 2.868 GB counted memory. The profile measured 9.153 ms for four rows and 12.128 ms for five. Leave instruction scheduling studies until qualification.

Sources include Windows 002, 010, 012, 025, 033, 041, 049, 054 and 055, windows/src/shared.h, the accepted loader and kernels, docs/MODEL.md, and the local CUDA 13.0 driver header.
