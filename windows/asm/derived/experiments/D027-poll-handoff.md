# D027 · Keep the final acquire and poll the grid counter cheaply

## Prediction before coding

Parent b1b261e. Gustavo's review pointed to hundreds of small operations, many dominated by grid waits. In the D025 four-input development pass the 80 norms, 34 convolutions and 33 gathers alone cost 1,063,000 cycles. For every dependent step, 46 blocks rendezvous. In the native code for the body each unsuccessful probe includes CCTL.IVALL. Probe the same counter with a device-scoped relaxed load. Once the target may be ready, perform the original device acquire, the same signed comparison and the same block barrier. Keep all acq_rel atomics. A stale probe cannot release a block and no dependent data is read before the acquire.

At 300 waits per 24.53M-cycle pass, saving 400 cycles at each would raise decode about 1 / (1 - 300 × 400 / 24534000) = 1.0049×. The extra successful read could cost more than that. Inspect SASS, preserve occupancy and the exact same barrier target. Sources include 055's meet function, Windows 002 and D025's compiled grid loop.

## Attempt 1 and prediction for attempt 2

**Reject** at 1bc3a4625. Paired score -0.558%, 0/5 wins. Decode 308.932, prefill 2289.785, 2.867896 GB. Score 6.921191. KL 8.2470e-8, top-1 1, gap 0. Matched 240+128 tokens. Dedicated 2876313600, shared 81788928 bytes, 8000 MiB free. All pairs remain in [the ledger](ledger.jsonl).

The emitted SASS eliminated CCTL.IVALL inside the first wait but performed a second strong read on every successful handoff. A 0.56% loss corresponds to about 458 cycles per wait at 300 waits and 24.53M cycles. Try a device-scoped relaxed counter read followed by a device-scoped acquire-release fence after the successful read, before the unchanged block barrier. This is the load plus acquire fence form of the handoff. The original acq_rel atomics and target remain. If saving the extra read leaves 250 net cycles of benefit per wait, predict +0.31% versus D025. An expensive fence could erase all of that.

## Result

**REJECT** at 1a6e27ed8, attempt 2. The paired score changed by -0.683% with 0/5 wins. The one-batch speed threshold was 1.000%. Decision basis was insufficient evidence. The weighted score was 6.920129.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 311.315 | 309.070 |
| Prefill tokens/s | 2291.002 | 2284.498 |
| Counted GB | 2.867880 | 2.868019 |

Paired ratios 0.993170, 0.991186, 0.993754, 0.987366, 0.996410. The change from the frozen D000 control score was 6.577%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 12 samples the process reached 2876313600 dedicated bytes and 81788928 shared bytes, with at least 8000 MiB free. See [the ledger](ledger.jsonl).

SASS for attempt two replaced the final extra read with BSYNC, MEMBAR.ALL.GPU, ERRBAR and CCTL.IVALL. All other blocks still had to wait until that path completed. The 055 host and the counter target were unchanged.

## Lesson

Both ways of delaying the cache invalidation lost all five pairs. The last arriving blocks need a short path even if others could spin more cheaply. Keep the original acquire load.
