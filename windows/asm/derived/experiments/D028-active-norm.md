# D028 · Check the token count before loading the norm parameters

## Prediction before coding

Parent 938bdde. On a four-token pass only four of 46 blocks run the normalization loop, but all 46 first load at least one 3072-float parameter vector for each of 80 norms. Move the existing block predicate in front of all parameter reads, keeping the exact token count selected from Pass and the branch to the original grid wait. Do this only for the one-, four- and eight-input bodies. A four-row pass can avoid 42 × 3072 × 4 × 80 = 41.3 MB of logical reads even without the shift and mix vectors. Much of this is cache traffic. A 15% reduction in the 531,000 normalization cycles out of 24,534,000 predicts 1 / (1 - .15 × 531 / 24534) = 1.0033× decode and flat prompt speed. Earlier arrivals may instead prolong counter polling. Sources include Windows 004, the 055 norm function, D025 profile and the small-operations recommendation.

## Result

**MERGE** at d68597865, attempt 1. The paired score changed by 0.285% with 5/5 wins. The one-batch speed threshold was 1.000%. Decision basis was confirmed speed. The weighted score was 7.002134.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 311.545 | 312.565 |
| Prefill tokens/s | 2290.916 | 2289.084 |
| Counted GB | 2.867827 | 2.867835 |

Paired ratios 1.003738, 1.002851, 1.002832, 1.003911, 1.001362. The change from the frozen D000 control score was 7.840%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 12 samples the process reached 2876313600 dedicated bytes and 81788928 shared bytes, with at least 8000 MiB free. See [the ledger](ledger.jsonl).

Reversed starting order also tested. Trial/parent ratios 1.003327, 1.004032, 1.002955, 1.001741, 1.003690. Median 0.333%, 5/5 wins.

The emitted images retained the same static instruction, load and spill counts. The difference is which blocks execute the loads. The first median cleared the 0.2747% D000 noise estimate narrowly, so the reversed-order confirmation is particularly important.

## Lesson

Move the work check before loading per-token parameters. The predicted gain was close to the two medians, and all ten pairs favored the new placement. The active blocks still normalize identically and every inactive block participates in the same grid wait.
