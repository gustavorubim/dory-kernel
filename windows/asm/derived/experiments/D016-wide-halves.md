# D016 · Share NVFP4 byte rearrangement between eight-row input groups

## Prediction before coding

Parent a92c41f. The one- and four-row loops in D015 benefited from paired half expansion. In the eight-row loop one read of eight packed nibbles feeds two groups of four inputs. Name a pair of prepared words for each row so that only their extraction is repeated in the second group. Use the D015 proof and PRE value, with exact per-input products and unaltered summation order. Inspect the assembler stack before measuring.

A development request ran three wide passes of 32.2M cycles in about 1,750M decode cycles. If these 5.5% gain as much as the D015 effect of 0.3%, predict +0.017% overall decode and score, flat prefill and memory. Expect the shorter shared implementation to meet the tie rule if the extra live words do not harm spills. Source is D015 and 055 matrix() with STEP=4.

## Result

**MERGE** at 03aae5745, attempt 1. The paired score changed by 0.229% with 5/5 wins. The one-batch speed threshold was 1.000%. Decision basis was simplification. The weighted score was 6.898941.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 308.641 | 309.177 |
| Prefill tokens/s | 2252.672 | 2250.236 |
| Counted GB | 2.865893 | 2.865934 |

Paired ratios 1.002261, 1.000845, 1.002324, 1.007151, 1.002289. The change from the frozen D000 control score was 6.250%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 12 samples the process reached 2874216448 dedicated bytes and 81788928 shared bytes, with at least 8010 MiB free. See [the ledger](ledger.jsonl).

The eight-row kernel retains 168 registers and a 256-byte stack. Its native image lost 88 slots, with 101 local reads as before and 71 local stores instead of 69. All 128 original element positions are accounted for using the D015 representation. Source shrank by 125 lines.

## Lesson

The wider loop can share the two words without growing its stack. All five pairs favored this version, but the +0.229% median remained below the measured noise floor. Record the simplification only.
