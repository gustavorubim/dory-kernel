# 003: let independent kernels overlap

**Idea:** B4, first half · **Branch:** `exp/003-overlap` (built on 002) · **Date:** 2026-12-28

## Before coding

**Hypothesis:** a serial encoder waits for each kernel to finish completely before starting the next, so the GPU's 10 cores drain and refill about 700 times per token. Many of those waits are unnecessary: a GDP layer's six projections all read the same input and write different outputs, and so do an attention layer's q, k and v.

**What the time looks like after 002** (GPU timestamps, on battery): 48 ms in the layers and 5 ms in the output head per token. The CPU needs 0.2 ms to queue it all and the round trip costs 0.3 ms, so idea B3 (GPU runs ahead) can win about 1% at most. The head reads at 83 GB/s, the layers at about 68 GB/s.

**Change:** a concurrent encoder with a memory barrier after every kernel, except inside a group marked `together`, which gets one barrier at its end.

**Prediction:** this removes 34 × 5 waits in GDP layers and 9 × 3 in attention, about 200 per token. At a guess of 10 µs each that is 2 ms of 53, so +4% decode.

