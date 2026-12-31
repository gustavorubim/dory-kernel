# Assembly review through D020

2026-12-31 · RTX 4070 · K=2 · seven_all · [Chart](chart.html) · [All review pairs](review-D020.json) · [Experiment ledger](ledger.jsonl)

The frozen engine is **D018** at 31403c92f. It won **5/5** direct comparisons with Windows 055 at 1022f21. The median paired score change was **6.56%**, with a score of **6.93505** against the frozen llama.cpp reference. This is the 055 C++ host and CUDA runtime with edited device PTX and generated sm_89 instructions. The separate handwritten assembly engine has its own records.

| Five-pair medians | Windows 055 | D018 | Change |
|---|---:|---:|---:|
| Decode tokens/s | 299.22 | 310.66 | 3.82% |
| Prefill tokens/s | 2017.30 | 2253.79 | 11.72% |
| Counted GB | 2.867954 | 2.865738 | -0.08% |

The worst deviation of 055 against itself was 0.33%. The five direct score ratios were 1.06552, 1.06563, 1.07288, 1.06531, 1.06997. The paired score compares back-to-back processes, so it can differ from the ratio of the displayed medians.

D013 and D017 won their reversed-order confirmations. D014, D015, D016 and D018 were accepted for source reductions inside the tie band. D011, D012, D019 and D020 were rejected. D010 remains the approved optional snapshot on local main. The assembly branch now checks the model and the packed arithmetic using [test_formats.py](../test_formats.py).

## Correctness and memory

The accepted result had mean KL 8.24700e-8, 100.00% top-1 and token gap 0. All 240 development tokens and 128 more after 3,968 tokens matched. Full-context peaks reached 2,874,216,448 dedicated and 81,788,928 shared bytes with 8010 MiB free at minimum. The review matched all accepted binary identities and verified 25 relocated x64 table references.

## Reporting-only holdout

Three alternating pairs on frozen opponents gave a median paired score change of **5.57%**. These data are excluded from tuning.

| Medians | Windows 055 | D018 |
|---|---:|---:|
| Decode tokens/s | 206.04 | 211.74 |
| Prefill tokens/s | 1965.93 | 2190.66 |
| Counted GB | 2.872979 | 2.871009 |

## Lessons

1. A second row-major copy for eight down matrices added 172 MB and gave no throughput gain. The measured build did take that path, confirmed separately by ten visits in a diagnostic run.
2. Converting two weights together matters most when it removes real work. D017 multiplied pairs of sparse NVFP4 weights and scales exactly and exceeded 310 decode tokens/s in ten consecutive trials.
3. Loading matrix pointers once for every loop cost 2.18% despite fewer repeated reads. The extra live registers and scheduling changes matter more than counting loads alone.

## Next

Look for redundant work across prefill tiles and repeated scale conversions. Keep the exact multiplication and reduction order. Use only development profiles and fresh central comparisons.
