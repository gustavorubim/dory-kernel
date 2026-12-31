# D020 · Mark one-use decode and projection weights read-only for the kernel

## Prediction before coding

Parent 189c4a8. All 174 static sites using the D003 no-allocation hint read packed weights or projection data fully prepared before inference. None are written within their consuming launch. Use the PTX noncoherent global read form for these immutable arrays, retaining the cache hint. Leave operation descriptors, input data, recurrent state, KV and writable arrays alone. Inspect the native load flags and dependency schedule.

D003 improved score by 2.77%. A further 1% saving on about 60% of a pass would give 1 / (1 - .60 × .01) = 1.006× decode and score. Expect flat prefill and memory. The read path may already be identical on this architecture. Sources include D003, D019 and the host preparation order in dory.cpp.

## Result

**REJECT** at 521512629, attempt 1. The paired score changed by -0.070% with 1/5 wins. The one-batch speed threshold was 1.000%. Decision basis was insufficient evidence. The weighted score was 6.950066.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 311.434 | 311.293 |
| Prefill tokens/s | 2256.249 | 2255.229 |
| Counted GB | 2.865852 | 2.865877 |

Paired ratios 0.998114, 0.999304, 0.970507, 1.001411, 0.999526. The change from the frozen D000 control score was 7.038%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 12 samples the process reached 2874216448 dedicated bytes and 81788928 shared bytes, with at least 8010 MiB free. See [the ledger](ledger.jsonl).

The native image has 174 LDG.E.NA loads marked CONSTANT. The counts were 58 wide 128-bit, 32 wide 64-bit, 42 single-word and 42 byte loads. All affected kernels kept identical slot and local memory instruction counts.

## Lesson

Marking the fixed streaming weights read-only gave no reliable improvement. One pair had a slower trial, but even the other four were near a tie. D003's no-allocation policy stays in place.
