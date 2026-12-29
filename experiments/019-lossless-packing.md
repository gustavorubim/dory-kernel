# 019: store the weights without their redundancy

**Idea:** A8, extended to the scales · **Branch:** `exp/019-lossless-packing` · **Date:** 2026-12-29

## Before coding

**Hypothesis:** a pass is limited by the bytes it reads, and some of those bytes say nothing new. The weights' 4-bit values are already dense (3.97 of 4 bits), but their scales are not:

| | Size in RAM | Read per pass | Information |
|---|---|---|---|
| NVFP4 scales, one byte per 16 weights | 157 MB | about 230 MB | 3.7 of 8 bits |
| MXFP8 scales, one byte per 32 weights (without the head) | 24 MB | about 35 MB | 1.1 of 8 bits |
| MXFP8 values (without the head) | 750 MB | about 1,100 MB | 6.6 of 8 bits |

**The change:** 16 neighbouring NVFP4 scales become one base byte and sixteen 4-bit differences: 9 bytes instead of 16. In 95% of the groups all sixteen fit. The others store a position in an overflow list that holds their 16 original bytes. So every scale comes back exactly, and any block's scale can still be found without reading the ones before it. The other two rows of the table follow if this works.

**Prediction for the NVFP4 scales alone:**
- Memory: -60 MB of 2,830, worth x1.011.
- About 90 MB less to read per pass, 0.9 ms of 33.6 at 98 GB/s: x1.027 for one and two tokens, less for four, where arithmetic is the limit.
- Together about +3.5%, if unpacking is free. The FP8 scales add about 1%, and the FP8 values about 1.5% (prototype measured after 013). All three: about +6%.

**Risk:** reading three places per block instead of two, and a branch for the overflow.

## Result

