# Assembly review through D030

2026-12-31 · RTX 4070 · K=2 · seven_all · [Chart](chart.html) · [All review pairs](review-D030.json) · [Experiment ledger](ledger.jsonl)

The frozen engine is **D029** at 8d0bd6794. It won **5/5** direct comparisons with Windows 055 at 1022f21. The median paired score change was **7.82%**, with a score of **6.98316** against the frozen llama.cpp reference. This is the 055 C++ host and CUDA runtime with edited device PTX and generated sm_89 instructions. The separate handwritten assembly engine has its own records.

| Five-pair medians | Windows 055 | D029 | Change |
|---|---:|---:|---:|
| Decode tokens/s | 298.50 | 311.88 | 4.48% |
| Prefill tokens/s | 2010.96 | 2284.44 | 13.60% |
| Counted GB | 2.867941 | 2.867950 | 0.00% |

The worst deviation of 055 against itself was 0.37%. The five direct score ratios were 1.07626, 1.08017, 1.07826, 1.07823, 1.07634. The paired score compares back-to-back processes, so it can differ from the ratio of the displayed medians.

D021 through D025 and D029 qualified through simplification. D026, D027 and D030 were rejected. D028 was a speed win in both orders, up 0.285% and 0.333%. The chart records each against its own contemporary opponent. The cumulative gain above uses only a fresh comparison with 055.

## Correctness and memory

The accepted result had mean KL 8.24700e-8, 100.00% top-1 and token gap 0. All 240 development tokens and 128 more after 3,968 tokens matched. Full-context peaks reached 2,876,313,600 dedicated and 81,788,928 shared bytes with 8000 MiB free at minimum. The review matched all accepted binary identities and verified 25 relocated x64 table references.

The 26-length development grid and 32 additional wide requests compared 44,040,192 FP32 logits at 336 positions across the full vocabulary. The total number of differing bit patterns was 0. These checks include chunk transitions and the 4096 context limit.

## Reporting-only holdout

Three alternating pairs on frozen opponents gave a median paired score change of **6.35%**. These data are excluded from tuning.

| Medians | Windows 055 | D029 |
|---|---:|---:|
| Decode tokens/s | 205.80 | 212.25 |
| Prefill tokens/s | 1957.98 | 2216.85 |
| Counted GB | 2.873012 | 2.873147 |

## Lessons

1. Protecting a block from unnecessary work helped more than trying to make waiting cheaper. Moving the norm eligibility check cut 80 four-input norms from 531k to 427k cycles on the length-256 development request.
2. Two ways of postponing grid synchronization made the handoff slower. The main cost can be the work every block must do after the last participant arrives.
3. The CUDA transfer at win-asm/port-055 reproduced much of the assembly benefit. A typed 16-byte alignment beat a forced load with a memory clobber, even though both emitted the intended vector widths. See [the study](packing.md).

## Next

Test a lossless packed-scale reader under realistic memory traffic with full reconstruction. Then target the extra cost of wider verification while preserving the exact accumulation order. Continue on the isolated assembly branch and keep the official Windows records frozen.
