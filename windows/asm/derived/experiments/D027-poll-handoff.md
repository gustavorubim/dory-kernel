# D027 · Keep the final acquire and poll the grid counter cheaply

## Prediction before coding

Parent b1b261e. Gustavo's review pointed to hundreds of small operations, many dominated by grid waits. In the D025 four-input development pass the 80 norms, 34 convolutions and 33 gathers alone cost 1,063,000 cycles. For every dependent step, 46 blocks rendezvous. In the native code for the body each unsuccessful probe includes CCTL.IVALL. Probe the same counter with a device-scoped relaxed load. Once the target may be ready, perform the original device acquire, the same signed comparison and the same block barrier. Keep all acq_rel atomics. A stale probe cannot release a block and no dependent data is read before the acquire.

At 300 waits per 24.53M-cycle pass, saving 400 cycles at each would raise decode about 1 / (1 - 300 × 400 / 24534000) = 1.0049×. The extra successful read could cost more than that. Inspect SASS, preserve occupancy and the exact same barrier target. Sources include 055's meet function, Windows 002 and D025's compiled grid loop.

## Attempt 1 and prediction for attempt 2

**Reject** at 1bc3a4625. Paired score -0.558%, 0/5 wins. Decode 308.932, prefill 2289.785, 2.867896 GB. Score 6.921191. KL 8.2470e-8, top-1 1, gap 0. Matched 240+128 tokens. Dedicated 2876313600, shared 81788928 bytes, 8000 MiB free. All pairs remain in [the ledger](ledger.jsonl).

The emitted SASS eliminated CCTL.IVALL inside the first wait but performed a second strong read on every successful handoff. A 0.56% loss corresponds to about 458 cycles per wait at 300 waits and 24.53M cycles. Try a device-scoped relaxed counter read followed by a device-scoped acquire-release fence after the successful read, before the unchanged block barrier. This is the load plus acquire fence form of the handoff. The original acq_rel atomics and target remain. If saving the extra read leaves 250 net cycles of benefit per wait, predict +0.31% versus D025. An expensive fence could erase all of that.
