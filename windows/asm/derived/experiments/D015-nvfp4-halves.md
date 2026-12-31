# D015 · Arrange eight dense NVFP4 nibbles as half pairs before converting

## Prediction before coding

Parent 40b5113. For one- and four-row decode, operate on four bytes at a time. Collect the four low nibbles and four high nibbles into separate words, aligning each sign and magnitude to the upper byte of its FP16 representation. Permute these bytes into four half pairs. Widen each half to FP32 in the original accumulation order. A half now represents the signed E2M1 value times 2^-14, in place of the direct FP32 value times 2^-126. Replace the multiplication factor 2^100 with 2^-12, making every contribution identical. No rounding of activations or sums is permitted. Leave the interleaved eight-row loop unchanged for now.

This takes seven shifts and masks, four permutations and eight conversions per eight weights, versus 22 integer operations. Across a group of 64 weights it could remove 24 of about 650 instructions. If a third translates to time and 30% of decode is affected, predict +0.37% decode and score, flat prefill and memory. Verify all signed E2M1 values, all scale bytes and inactive lanes. Sources include 019, D010 and D013.
