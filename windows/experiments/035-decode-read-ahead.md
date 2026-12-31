# 035. Read several keys ahead during decode

**Branch** `win/035-decode-read-ahead`

## Before coding

**Idea A23.** Recheck [023](023-grouped-attention.md) on the current verifier. Test whether overlapping independent KV reads, as in [014](014-read-ahead.md), can save the same latency without keeping three online softmax states. Keep the existing order of accumulation and reduction within every warp. Limit reads to valid elements of each KV page, including the partial last group with twelve warps. Test grouped and ungrouped configurations with a single lookahead rule independent of the prompt.

**Prediction.** The old grouped path recovered about 0.66 ms from 11.41 ms near 4000 tokens. At eight tokens the ungrouped path needs five rounds of work for 192 jobs on 46 cores. Allow 0.8 ms of recoverable latency near 4000 and 0.08 ms around 400. Halving that latency alone gives +3.6% at 4000 or +0.4% at 400. Decode ×1.004, prefill ×1.000, memory ×1.000, **score +0.4%**. Prefer the simpler path unless the grouped version also helps shorter histories.

**Sources.** The Windows engine and experiments 014, 023 and 033.
