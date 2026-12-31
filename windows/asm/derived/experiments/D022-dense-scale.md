# D022 · Combine the two powers of two in dense NVFP4 scale preparation

## Prediction before coding

Parent aff9a4c. After D015 and D016 the scale byte is still shifted into FP32 position and multiplied by 2^120, then multiplied again by 2^-12 or zero for a suppressed lane. Select 2^108 or zero first and multiply once. The denormal input can be as small as 2^-129 and both results are normal or exact zero. Use float multiplication to keep subnormal scale codes 1 to 7 correct. An integer exponent bias alone would fail there. Check all 256 scale patterns with both lane conditions before testing.

For four rows remove four FP32 multiplies from roughly 650 issued instructions in dense NVFP4. Assume a third of this reaches the critical path in 30% of a pass. Expect decode and score +0.06%, unchanged prefill and memory. Prefer the shorter logic if tied. Sources are D015, D016, D021 and the model scale scan.
