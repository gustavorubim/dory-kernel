# D021 · Restore the FP8 exponent once per reused prefill scale

## Prediction before coding

Parent 4c0673e. D014 multiplies each converted weight pair by 2^-8, an exactly representable operation. Each of four scale pairs is used four times. Move that adjustment to the scale, reducing 16 packed multiplies to four. The old scale ranges from 2^-14 through 2^4 for exponent spreads 0 through 18. The adjusted scales down to 2^-22 are exact subnormal powers of two. Keep round-to-nearest and never flush subnormals. Check old and new final half bits for all finite byte codes and every spread.

Eliminating 12 instructions over about 300 per group could save 4% on roughly 23% of prefill time. If half becomes actual time, expect +0.46% prefill, +0.12% score, flat decode and memory. Sources are D014 and the repeated tile scale operands in D018.
