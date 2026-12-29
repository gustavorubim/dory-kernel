# 007: give the GPU only what it uses

**Idea:** C1 · **Branch:** `exp/007-map-what-is-used` · **Date:** 2026-12-28

## Before coding

**Hypothesis:** memory-mapping a file does not load it, but wrapping the mapping in one big GPU buffer does. When the GPU uses any part of a buffer, macOS makes all of its pages resident. 001 wrapped both model files whole, so it holds 3.83 GB, including the 805 MB embedding table (one row used per token, by the CPU) and the conditioning matrices (used once at load).

**Change:** one buffer per matrix, covering just its pages. After loading, drop the pages of anything the GPU doesn't use.

**Prediction:** −805 MB of embeddings and about −100 MB of conditioning: 3.83 → about 2.9 GB. Speed unchanged.

This also has to come before 006, which would otherwise keep two copies of the MLP matrices in memory.

## Result

**Verdict:** merge · +10.8% score, won 5 of 5 rounds (on battery) · memory 3.88 → 3.01 GB, speed unchanged

**Was the prediction right?** Yes: predicted −0.9 GB, got −0.87 GB.

**Learned:** memory-mapping alone does not keep weights out of memory. The GPU works with whole buffers, so the size of the buffer decides what gets loaded, not which bytes a kernel reads. The embedding table was the biggest waste: 805 MB held for one row per token.
