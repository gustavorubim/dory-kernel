# D027 · Keep the final acquire and poll the grid counter cheaply

## Prediction before coding

Parent b1b261e. Gustavo's review pointed to hundreds of small operations, many dominated by grid waits. In the D025 four-input development pass the 80 norms, 34 convolutions and 33 gathers alone cost 1,063,000 cycles. For every dependent step, 46 blocks rendezvous. In the native code for the body each unsuccessful probe includes CCTL.IVALL. Probe the same counter with a device-scoped relaxed load. Once the target may be ready, perform the original device acquire, the same signed comparison and the same block barrier. Keep all acq_rel atomics. A stale probe cannot release a block and no dependent data is read before the acquire.

At 300 waits per 24.53M-cycle pass, saving 400 cycles at each would raise decode about 1 / (1 - 300 × 400 / 24534000) = 1.0049×. The extra successful read could cost more than that. Inspect SASS, preserve occupancy and the exact same barrier target. Sources include 055's meet function, Windows 002 and D025's compiled grid loop.
