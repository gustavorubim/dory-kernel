# D014 · Expand prefill MXFP8 pairs natively with exact exponent restoration

## Prediction before coding

Parent 0b76192. D013 made dense decode faster by converting FP8 pairs natively. The prefill tensor kernels already use half pairs. Convert the original two bytes directly for a row, or permute the two contributing bytes together in a turned matrix. Then multiply by a packed half constant 2^-8 with round-to-nearest and subnormals preserved. This gives exactly the prior bit arrangement for every finite E4M3 code, down to 2^-17. Keep the scale computation intact. Subtracting eight from the scale exponent instead would be unsafe on wide block-scale ranges.

At 16 pairs per group the two row instructions could replace five per pair, saving 48 instructions. Converting this to a 10% saving on 23% of prefill time predicts 1 / (1 - .23 × .10) = 1.0235× prefill, +0.58% score, flat memory and decode. F2FP and packed multiplies may compete with other pipes. Sources are D010, D013, 055 Mxfp8Tile and the model scan in D013. Check raw half bits for each finite pair and both turned selectors.
