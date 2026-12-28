# 001: the simplest correct engine

**Idea:** milestone M1 · **Branch:** `exp/001-first-engine` · **Date:** 2026-12-28

## Before coding

**Hypothesis:** not a speed experiment. The goal is a readable engine that matches the reference, so later branches have something to improve.

**Design:** one matrix kernel per weight format, where each GPU thread computes one output row. Everything runs in float32. Weights are memory-mapped straight from NVIDIA's files. Loop conditioning is computed once at load (idea A3), because constants were simpler to write than extra kernels. The output head only runs on tokens we need (D2).

**Prediction:** slower than llama.cpp (about 14 tok/s in an unofficial check), since nothing is tuned.

