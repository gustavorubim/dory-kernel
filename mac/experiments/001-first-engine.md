# 001: the simplest correct engine

**Idea:** milestone M1 · **Branch:** `exp/001-first-engine` · **Date:** 2026-12-28

## Before coding

**Hypothesis:** not a speed experiment. The goal is a readable engine that matches the reference, so later branches have something to improve.

**Design:** one matrix kernel per weight format, where each GPU thread computes one output row. Everything runs in float32. Weights are memory-mapped straight from NVIDIA's files. Loop conditioning is computed once at load (idea A3), because constants were simpler to write than extra kernels. The output head only runs on tokens we need (D2).

**Prediction:** slower than llama.cpp (about 14 tok/s in an unofficial check), since nothing is tuned.

## Result

**Verdict:** merge · **Score:** 0.906 · decode 14.7 tok/s (llama.cpp 15.3), prefill 77 (191), memory 3.83 GB (5.40)

**Was the prediction right?** Yes: a little slower at generating, much slower at reading prompts, and smaller. It uses less memory because it keeps NVIDIA's FP8 weights as FP8, while the official GGUF expands them to 16 bits.

**Learned:** the outputs match the NumPy reference almost exactly (KL 8e-8), so any later loss of accuracy will come from that later change.
