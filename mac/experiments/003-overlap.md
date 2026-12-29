# 003: let independent kernels overlap

**Idea:** B4, first half · **Branch:** `exp/003-overlap` (built on 002) · **Date:** 2026-12-28

## Before coding

**Hypothesis:** a serial encoder waits for each kernel to finish completely before starting the next, so the GPU's 10 cores drain and refill about 700 times per token. Many of those waits are unnecessary: a GDP layer's six projections all read the same input and write different outputs, and so do an attention layer's q, k and v.

**What the time looks like after 002** (GPU timestamps, on battery): 48 ms in the layers and 5 ms in the output head per token. The CPU needs 0.2 ms to queue it all and the round trip costs 0.3 ms, so idea B3 (GPU runs ahead) can win about 1% at most. The head reads at 83 GB/s, the layers at about 68 GB/s.

**Change:** a concurrent encoder with a memory barrier after every kernel, except inside a group marked `together`, which gets one barrier at its end.

**Prediction:** this removes 34 × 5 waits in GDP layers and 9 × 3 in attention, about 200 per token. At a guess of 10 µs each that is 2 ms of 53, so +4% decode.

## Result

**Verdict:** reject · +2.0% score, won 4 of 5 rounds, needed +5.3% (the measured noise) · decode 21.0 → 21.4 tok/s

**Was the prediction right?** The direction was, the size wasn't: predicted +4%, got +2%. A wait between kernels costs nearer 5 µs than the 10 µs I guessed.

**Is it real?** Probably. An unofficial test with alternating runs gave +1.6%. But an effect this small can't be told apart from luck on this machine, and the rule exists so that we don't fool ourselves.

**Learned:** the pauses between kernels were not the main problem. Worth retrying later: as everything else gets faster, the same 1 ms becomes a bigger share. It would also count for more on a quieter machine.
