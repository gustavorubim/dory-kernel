# D024 · Use the fixed width and stride of turned down projections

## Prediction before coding

Parent 46eafba. All 21 NVFP4 and two MXFP8 mixer down matrices on the pinned model have shape 3,072 × 12,288. These are the only matrices sent through Weights::turned. In both dedicated prompt helpers, use the resulting constants for the 192 output strips, 1,536 row pairs and 768 column tiles. This drops signed correction sequences and repeated descriptor reads while leaving the live projection stride, output addressing, scales and input layout intact. All dense row projections and all decode work are unaffected.

The development profile puts the two groups at about 21% of prefill. If 14 instructions per 300-instruction group and constant strides save 5% locally, predict 1 / (1 - .21 × .05) = 1.0106× prefill, +0.26% score. Memory and decode flat. Sources are the pinned model shape scan, D019, D023 and 055 Weights::turned.
