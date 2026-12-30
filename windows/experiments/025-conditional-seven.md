# 025. Extend a confident draft to seven

**Idea F2** · **Branch** `win/025-conditional-seven` · 2026-12-30

## Before coding

The three-guess control is 024. Use the sequential two-layer seven_all continuation of all_data. Compute three guesses first. Only pay for another four if the probability of getting the first three right together is at least 0.55. Check the selected prefix using the same K=2 model and exact output decision. Reuse our local eight-token verifier study, preserving the short paths. This tests the integrated policy. A direct comparison with seven_all capped at three isolates extension.

The convolution needs the last three inputs, even after rejecting the first guess. Eight speculative writes must leave two older inputs intact. Grow both the convolution ring and the drafter note space to cover rollback. Keep GDP replay independent of the rejected tail. Compare sequential output across lengths and rejection positions before judging.

**Prediction.** In the trace replay at a 1.51× verifier price, conditional extension bought +3.45% on reserved training-study texts. The body-only profile misses launch, head and replay costs. Allow 0.5% for the extra launch and 1% for more verification work. Decode ×1.019, prefill ×1, memory ×1.006 if one 16 MiB arena allocation is added. Score ×1.019 / √1.006 = **+1.6%**. Getting above the bar probably requires a 1.40× verifier or a more favorable mix of prompts.

**Sources.** [Policy study](../IDEAS.md), [seven-word training](../drafter/seven.py), [export](../drafter/export.py), our local build/make_nine.py and variants/a1, [020 on multi-token loads](020-inputs-within-reach.md).

## Result

**Merge.** Commit 8828022, attempt 1. +4.29% paired score, five of five wins, absolute score 5.994. KL 8.25e-8, top-1 agreement 100%, maximum token gap zero.

| Same-session median | 024 | 025 |
|---|---:|---:|
| Decode tok/s | 263.21 | 277.82 |
| Prefill tok/s | 2,007.55 | 1,999.37 |
| Memory GB | 2.8371 | 2.8901 |

**Reproduction.** Used the existing local seven_all.net and seven_all.odds with build/batch/data.scale, layers 2, own 0. The trainer exporter with WORDS set to 7 gives the committed file. With WORDS at 3 the same procedure reproduced 024's all_data file byte for byte. The a1 study used ordinary cores with the tensor tiles disabled. This version keeps the eight-row ordinary-core path, with 384 threads for the body and 512 for selection. The convolution ring has 16 slots and each drafter bank has 520.

## Why

The predicted +1.6% was conservative on the speed questions. On the first 24 varied questions in build/fresh.json the outcome was different. At 96 generated tokens each, estimated passes fell from 996 to 895, but time per pass rose from 9.53 to 10.59 ms. Decode changed from 240.22 to 240.49 tok/s. An isolated copy with the same seven_all weights gave 238.81 tok/s capped at three versus 240.05 with conditional extension. These are single diagnostic runs.

The 40-case check included 16 additional prompt lengths from 1 to 4,088, covering both rings and the last context slots. All outputs matched 024. An instrumented copy reported 54, 34, 24, 31, 23, 25, 15 and 62 eight-token passes accepting respectively zero through seven guesses. All eight outcomes were exercised.

The fresh holdout run got 189.74 tok/s against 65.78 for llama.cpp, prefill 1,932.63 against 1,775.44, memory 2.895 against 5.127 GB. The same run got 277.02 against 65.81 on the speed prompts. Holdout decode was 3.5% below the earlier unpaired 024 run. A win on four prompts is no guarantee of a general speedup.

## Lesson

Three proposals hide the cost of preparing a continuation for every possible accepted prefix. With eight rows that becomes expensive. The compiler reports 576 stack bytes per thread for the eight-token choice kernel versus 144 for four. That extra storage could explain much of the 53 MB increase. Try drafting just the accepted row. Also correct for the profiler counting a resumed launch as another pass when computing averages.
