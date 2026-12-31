# First review of the assembly recovered from 055

31 December 2026 · RTX 4070 · K=2 · seven_all · [Chart](chart.html) · [All review pairs](review-D010.json) · [Experiment ledger](ledger.jsonl)

D010 at aefae2555 is the accepted engine after ten experiments. It beat Windows 055 at 1022f21 in all five fresh comparisons. The median paired score gain was **5.53%**. The score against the frozen Windows llama.cpp reference was **6.85294**. Both binaries use the same C++ host and CUDA runtime. The changes are hand edits to the GPU PTX recovered from 055, assembled to sm_89 machine code by ptxas. The independent all-handwritten engine has its own records.

| Five-pair medians | Windows 055 | D010 | Change |
|---|---:|---:|---:|
| Decode tokens/s | 299.00 | 306.96 | +2.66% |
| Prefill tokens/s | 2,021.39 | 2,257.99 | +11.70% |
| Counted memory GB | 2.86785 | 2.86801 | +0.006% |

Three speed wins came from D003, D005 and D010. D003 confirmed the second variant of D002, which had missed the older threshold. D004 and D007 qualified only as simplifications. The other five experiments remain on their branches. Every row retains its original verdict.

First we compared 055 with itself. The worst paired deviation was 2.94%, below the 5% stop threshold but larger than at D000. The direct D010 pairs ranged from +5.1% to +6.5%. Absolute rates fell during a busier stretch of the morning. The fresh paired comparison is the useful evidence for cumulative speed.

## Correctness and capacity

D010 had mean KL 8.247e-8, 100% top-1 agreement, no token gap, and matched all 240 development tokens plus 128 generated after a 3,968-token prompt. The full-context run peaked at 2,876,313,600 dedicated bytes and 81,788,928 shared bytes with 7,999 MiB free at minimum. The reported shared memory was unchanged from 055. No model memory was moved to system RAM for this change.

The CPU comparison in [test_unpack.py](../test_unpack.py) evaluated actual old and new PTX at all 64 edited output registers with 65,536 synthetic inputs per register. Every output agreed. The smaller GPU module moved two PE sections. All 25 changed host displacements point at the same table entries, one page lower. The remainder of the 321,024-byte host code section is identical.

## Reporting-only holdout

Frozen opponents ran three alternating pairs with the unchanged Windows speed function on its holdout split. The median paired score gain was **4.66%**. This is a report only. These prompts, timings and outcomes are excluded from optimization.

| Medians | Windows 055 | D010 |
|---|---:|---:|
| Decode tokens/s | 205.95 | 209.80 |
| Prefill tokens/s | 1,961.25 | 2,183.66 |
| Counted memory GB | 2.87299 | 2.87300 |

## Lessons

1. The weights in dense decode are read once while many warps reuse the activations. Keeping those weight reads from allocating in L1 improved decode. The same policy on tensor tiles slowed prefill by about 21%.
2. Wider loads help when the instruction issue rate matters. D005 halved the reads of split inputs and raised prefill 8.18%. Combining NVFP4 weight reads in D007 was essentially flat.
3. The two values in a packed word can share shifts and masks. D010 removed 360 PTX lines and improved prefill 2.38% and 2.30% in opposite orders. D009 shows why confirmation matters when the total score change is small.

## Next

Investigate the owner's suggestion of storing a second weight layout. First trace what the host already keeps resident. Test a representation only when it can reduce repeated accesses or conversion work. Report throughput, extra memory and score separately, keeping exact greedy verification, operating headroom and the original control.
