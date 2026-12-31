# D010 · Expand two packed weights in parallel during prefill

## Prediction before coding

Parent e460180. The tensor helpers expand sign and magnitude bits into the two halves of a 32-bit word. Today they mostly build the two halves independently. For MXFP8, permute the two bytes into slots zero and two. For NVFP4 in row order, copy one byte at a distance of 12 bits so the two nibbles begin 16 bits apart. In the turned layout permute two input bytes and select their low or high nibbles together. Align both magnitudes and both signs with two shifts and combine using masks. Preserve all floating operations, lane ownership, scale calculations and accumulation order.

A four-tile group expands 16 pairs. If each expansion saves three native instructions over roughly 400 issued instructions per group and only half this translates to time with 70% of prompt time in these helpers, expect prefill +4.4% and score +1.1%. Decode and memory should be flat. Check each packed input combination and inspect the assembled code for scheduling and spills. Local sources are 055 kernels.cu, Nvfp4Tile, Mxfp8Tile, the two turned formats, D005 and D009.
