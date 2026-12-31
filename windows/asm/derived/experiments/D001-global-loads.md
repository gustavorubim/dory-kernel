# D001 · Use global loads in the dense verifier

## Prediction before coding

Parent fc97936. Each dense projection reads packed matrix words, block scales and activations from device allocations. The baseline PTX uses generic loads even for these known global addresses. Change only those loads, using cvta.to.global on their generic base addresses. Leave shared reductions, sparse paths, atomics, operation order and floating-point instructions intact.

Four-row verification spent 32.6% of its cycles on the three largest dense groups and substantially more when including grouped projections. If the explicit address space saves 5% on 60% of the pass, decode becomes 1 / (1 − 0.60 × 0.05) = 1.031×. Prefill and memory should be flat, giving 1.031× score. Generic pointers may already execute cheaply. Check both the disassembly and spills.

Sources are the D000 256+128 development profile, its body_1, body_4 and body_8 PTX, and the corresponding 055 matrix routine in kernels.cu.

## Result

**REJECT** at 5115b1f8d, attempt 1. The paired score changed by -0.229% with 1/5 wins. The speed threshold was 3.158%. The weighted score was 6.489852.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 299.439 | 299.007 |
| Prefill tokens/s | 2019.698 | 2017.204 |
| Counted GB | 2.867986 | 2.867933 |

Paired ratios 0.998873, 0.995344, 0.996100, 1.002039, 0.997712. The absolute score is -0.050% relative to the frozen D000 control. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 13 samples the process reached 2876313600 dedicated bytes and 81788928 shared bytes, with at least 8029 MiB free. See [the ledger](ledger.jsonl).

All 184 touched generic loads became global loads in SASS. For one, four and eight rows the counts changed by 28, 52 and 104 respectively. Total instructions, FFMA counts and static local loads and stores stayed unchanged in all three kernels.

## Lesson

Resolving the address space did not reduce instruction count, spills or bytes requested. The change fell well short of the predicted 3.1%. Test how the cache treats the data next.
