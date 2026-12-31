# 056. Prepare the dense job reciprocal once on the host

**Branch** `win/056-host-reciprocal`

## Before coding

**Idea A39.** In [046](046-piece-quotient.md) every block computed its own reciprocal to recover the job number from a piece. Supply that integer in the operation descriptor when loading the matrix. This should fit alignment padding and handle varying widths without the two fixed cases in [047](047-dense-widths.md). Use the same bounded arithmetic on decode only. Leave the prompt path unchanged.

**Prediction.** 046 gained +0.57% paired score and 047 gained +0.76%. Removing 150 cycles of reciprocal setup × 180 projections over 25 million cycles suggests another 0.11% over 046. Expect decode ×1.0068, prefill ×1.000, memory ×1.000 and score +0.68%. If the new field increases traffic it could erase that benefit. Check the descriptor size, quotient bounds, actual logits, generations and 4096-token memory. Preserve rejected results separately. If time permits, measure the frozen candidate in additional paired batches to distinguish timing noise from an opportunity below the official gate.

**Sources.** [039](039-job-bounds.md), 046, 047 and the current matrix operation descriptor.
