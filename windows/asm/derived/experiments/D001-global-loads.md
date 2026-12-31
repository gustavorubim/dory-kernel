# D001 · Use global loads in the dense verifier

## Prediction before coding

Parent fc97936. Each dense projection reads packed matrix words, block scales and activations from device allocations. The baseline PTX uses generic loads even for these known global addresses. Change only those loads, using cvta.to.global on their generic base addresses. Leave shared reductions, sparse paths, atomics, operation order and floating-point instructions intact.

Four-row verification spent 32.6% of its cycles on the three largest dense groups and substantially more when including grouped projections. If the explicit address space saves 5% on 60% of the pass, decode becomes 1 / (1 − 0.60 × 0.05) = 1.031×. Prefill and memory should be flat, giving 1.031× score. Generic pointers may already execute cheaply. Check both the disassembly and spills.

Sources are the D000 256+128 development profile, its body_1, body_4 and body_8 PTX, and the corresponding 055 matrix routine in kernels.cu.
