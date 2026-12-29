# 004: spread the norm over a whole core

**Idea:** B4, small kernels · **Branch:** `exp/004-wide-norm` (built on 003) · **Date:** 2026-12-28

## Before coding

**Hypothesis:** `norm` runs 77 times per token and costs about 27 µs each, 2 ms in total, to handle only 3,072 numbers. It uses one SIMD group (32 threads), so each thread walks through 96 values twice, waiting on memory each time. Nothing else can run meanwhile, because the next kernel needs its output.

**Change:** 1,024 threads (32 SIMD groups on one core) with 3 values each. Each SIMD group adds up its squares, shares the partial sum in threadgroup memory, and all of them combine the 32 partial sums after a barrier.

**Prediction:** about 5 µs instead of 27, so 1.7 ms less per token: +3% decode.

