# D020 · Mark one-use decode and projection weights read-only for the kernel

## Prediction before coding

Parent 189c4a8. All 174 static sites using the D003 no-allocation hint read packed weights or projection data fully prepared before inference. None are written within their consuming launch. Use the PTX noncoherent global read form for these immutable arrays, retaining the cache hint. Leave operation descriptors, input data, recurrent state, KV and writable arrays alone. Inspect the native load flags and dependency schedule.

D003 improved score by 2.77%. A further 1% saving on about 60% of a pass would give 1 / (1 - .60 × .01) = 1.006× decode and score. Expect flat prefill and memory. The read path may already be identical on this architecture. Sources include D003, D019 and the host preparation order in dory.cpp.
