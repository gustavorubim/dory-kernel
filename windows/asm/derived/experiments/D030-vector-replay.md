# D030 · Copy the retained convolution inputs four words at a time

## Prediction before coding

Parent 06567fd. A four-input pass spends 346k cycles on 34 keep + gate groups out of 24,440k. In KEEP the 11,264 convolution floats per input are already contiguous and start in 256-byte aligned scratch and retention buffers. Retain all values for the same accepted-prefix replay with 16-byte aligned word loads and stores. A warp copies 128 floats, so each input needs 88 warp jobs. Four inputs then need 352 jobs rather than 1,408 on a grid of 46 × 16 = 736 warps. Eight inputs need 704 jobs rather than 2,816 on 552 warps. Do not touch the two small scalars-per-head arrays or their offsets, or change replay.

If eliminating copy iterations saves 25% of this group, expect 1 / (1 - 0.25 × 346 / 24440) = 1.00355× decode. The bytes transferred do not change. Fewer active warps may offset the gain. Local sources are 055 keep, Engine::layer and the D028 length-256 profile.
