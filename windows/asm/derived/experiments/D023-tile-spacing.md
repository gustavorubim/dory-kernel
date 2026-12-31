# D023 · Retune prefill warp synchronization after widening and unpacking

## Prediction before coding

Parent cec49b2. Within a prompt tensor loop the warps compute distinct output rows and read the same 32 tokens. The barriers inside the tile loop protect cache locality by keeping the warps together, without sharing arithmetic results. The current 128-tile spacing was chosen before D005 widened input reads and D010 shortened unpacking. Try 256 tiles. For 3,072 columns this leaves one barrier per 192 tiles instead of two. For 12,288 columns it leaves three per 768 instead of six. This keeps the initial barrier, tail participation, all operation boundaries and every output order.

If fewer stalls save 2% over 70% of prefill, expect +1.42% prefill and +0.35% score. Decode and memory should be flat. Warp drift could easily reverse the effect. Sources include 005-in-step, 011-cheap-half, D005 and D010.
