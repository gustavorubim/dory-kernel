# D026 · Use spare on-chip shared memory for eight-row register spills

## Prediction before coding

Parent 90503ad. The latest eight-row kernel has 129 static LDL and 86 STL instructions with a 272-byte stack. NVIDIA ptxas may be able to place part of the compiler spill area in shared memory using the PTX enable_smem_spilling pragma. The explicit allocation is 12,544 bytes and the launch has 384 threads. At the existing 49,152-byte static ceiling there is room for at most 95 more bytes per thread. Inspect the actual native resource usage before launching anything. Keep one resident block per SM, all launch bounds, operands, synchronization and the driver settings. No request for larger allocations.

If a third of spill traffic moves on chip and reduces this path by 4%, at 5.5% of decode the gain would be +0.22%. Reducing the stack by 80 bytes could save about 6 MB, another +0.10% score for +0.32% combined. Prefill should stay level. The shared allocation competes with L1 cache. Sources include the local CUDA 13 assembler, D025 and the wide kernel disassembly.
