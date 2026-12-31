# D026 · Use spare on-chip shared memory for eight-row register spills

## Prediction before coding

Parent 90503ad. The latest eight-row kernel has 129 static LDL and 86 STL instructions with a 272-byte stack. NVIDIA ptxas may be able to place part of the compiler spill area in shared memory using the PTX enable_smem_spilling pragma. The explicit allocation is 12,544 bytes and the launch has 384 threads. At the existing 49,152-byte static ceiling there is room for at most 95 more bytes per thread. Inspect the actual native resource usage before launching anything. Keep one resident block per SM, all launch bounds, operands, synchronization and the driver settings. No request for larger allocations.

If a third of spill traffic moves on chip and reduces this path by 4%, at 5.5% of decode the gain would be +0.22%. Reducing the stack by 80 bytes could save about 6 MB, another +0.10% score for +0.32% combined. Prefill should stay level. The shared allocation competes with L1 cache. Sources include the local CUDA 13 assembler, D025 and the wide kernel disassembly.

## Attempt 1 and prediction for attempt 2

**Reject** at cda803d1d. Paired score -0.953%, 0/5 wins. Decode 307.998, prefill 2294.581, 2.865844 GB. Score 6.906340. KL 8.2470e-8, top-1 1, gap 0. Matched 240+128 tokens. Dedicated 2874216448, shared 81788928 bytes, 8003 MiB free. All pairs remain in [the ledger](ledger.jsonl).

The wide stack fell 272 → 232 bytes and shared allocation rose 12,544 → 24,832 bytes. A profile showed NVFP4 up projections at eight rows costing 167,860 → 185,907 cycles. A working set of eight width-3072 FP32 vectors spans 96 KiB. The spill area competes with that cache footprint. Restore body_8 and try the same directive on the four-input head only. It has a 144-byte stack and 36 local loads with 44 stores. At 48 KiB of inputs and 7.2% of a pass, a 5% local improvement would give +0.36% decode and score, with prefill flat. The largest stack stays in body_8, so expect no process memory gain.

## Result

**REJECT** at 7d8d86fae, attempt 2. The paired score changed by -0.080% with 2/5 wins. The one-batch speed threshold was 1.000%. Decision basis was insufficient evidence. The weighted score was 6.973790.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 311.362 | 311.270 |
| Prefill tokens/s | 2296.033 | 2289.994 |
| Counted GB | 2.867929 | 2.867855 |

Paired ratios 0.997865, 0.999199, 1.000414, 0.998988, 1.000057. The change from the frozen D000 control score was 7.403%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 12 samples the process reached 2876313600 dedicated bytes and 81788928 shared bytes, with at least 8001 MiB free. See [the ledger](ledger.jsonl).

The four-row head stack fell 144 → 96 bytes. It traded 12 local reads and 12 local stores for another 24,576 bytes of shared allocation, reaching 33,792 bytes. The full process peak did not improve because the wide body retained the largest stack.

## Lesson

Shared spills trade space with cached inputs. The eight-row variant cost throughput and the four-row head variant did not show a gain. Leave the default allocation in both.
