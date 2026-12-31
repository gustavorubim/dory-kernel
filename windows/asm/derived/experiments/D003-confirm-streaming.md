# D003 · Confirm D002.2 unchanged against 055

## Prediction before coding

Parent 5f875eb. Owner-requested independent confirmation following the rule revision. Freeze D002 attempt two at bf3741e35, the highest paired gain in that family. Reproduce its exact source, x64 code and cubin with no additional tuning. The third version used 32 additional scale sites for slightly less paired gain.

The earlier medians were 307.019 decode, 2022.351 prefill and 2.868 GB. Predict 1.027 × 1.0016^0.25 × 1.000 = 1.0274× and four or more wins. The first comparison cannot supply any of the new pairs. See [D002](D002-stream-weights.md) and [the v2 rule](../SPEC.md).

## Result

**MERGE** at ceaed8f3e, attempt 1. The paired score changed by 2.773% with 5/5 wins. The one-batch speed threshold was 1.000%. Decision basis was speed. The weighted score was 6.664985.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 298.956 | 307.102 |
| Prefill tokens/s | 2018.016 | 2016.545 |
| Counted GB | 2.867986 | 2.867958 |

Paired ratios 1.028703, 1.025214, 1.028922, 1.021804, 1.027726. The absolute score is 2.647% relative to the frozen D000 control. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 13 samples the process reached 2876313600 dedicated bytes and 81788928 shared bytes, with at least 7978 MiB free. See [the ledger](ledger.jsonl).

The evaluator checked exact PTX source equality against bf3741e35, then checked the hashes of both the CPU .text and linked GPU image before generation. The accepted version bypasses allocation for packed body weights and rough head streams, preserving normal body scale caching. D002 remains recorded under the original threshold.

## Lesson

The fixed streaming policy won all five fresh pairs. Including its original comparison, this exact code won 10 of 10 at gains of 2.80% and 2.77%. Keeping the activation working set reusable is a better direction than generic address conversion alone.
