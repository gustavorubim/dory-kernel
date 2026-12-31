# 047. Specialize dense indexing to model and adapter widths

**Branch** `win/047-dense-widths`

## Before coding

**Idea A31.** A dense projection reads 3072 columns, or 256 on the adapter up projection. The 12288-column down matrices already have a separate path. At 256 columns each warp has one piece. At 3072 it has six or twelve pieces determined by the weight format. Use constant divisors, with a host check on supported matrix shapes. Retain the partial warp for 4-bit adapter weights and all lane ordering.

**Prediction.** The exact reciprocal in [046](046-piece-quotient.md) gained +0.57% but still computed a reciprocal on every matrix. Saving an additional 150 cycles over 180 matrices is another 0.10%. Expect decode ×1.0067, prefill ×1.000, memory ×1.000, score +0.67%. Verify the model shapes, logits and full-context generations.

**Sources.** [037](037-decode-index.md), 046 and the local per-operation profiles.
