# 004: spread the norm over a whole core

**Idea:** B4, small kernels · **Branch:** `exp/004-wide-norm` (built on 003) · **Date:** 2026-12-28

## Before coding

**Hypothesis:** `norm` runs 77 times per token and costs about 27 µs each, 2 ms in total, to handle only 3,072 numbers. It uses one SIMD group (32 threads), so each thread walks through 96 values twice, waiting on memory each time. Nothing else can run meanwhile, because the next kernel needs its output.

**Change:** 1,024 threads (32 SIMD groups on one core) with 3 values each. Each SIMD group adds up its squares, shares the partial sum in threadgroup memory, and all of them combine the 32 partial sums after a barrier.

**Prediction:** about 5 µs instead of 27, so 1.7 ms less per token: +3% decode.

## Result

**Verdict:** merge · +7.8% score, won 5 of 5 rounds · decode 20.6 → 21.5 tok/s in the medians, and more in the round-by-round comparison (the machine warms up during a session, which lowers both engines' later rounds). An unofficial alternating test gave +6.9%.

**Was the prediction right?** The time per norm was (27 µs down to a few), but the gain is about twice the predicted 3%. The 27 µs came from repeating the norm back to back. My best explanation, not measured: in the real stream each norm also leaves the other nine GPU cores with nothing to do, and restarting them costs extra.

**Learned:** a kernel's cost is not only its own work. A small kernel that everything else waits for, running on one core, stalls the whole GPU. Look for serial bottlenecks before optimising arithmetic.
