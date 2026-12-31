# 046. Compute the dense piece quotient with a bounded integer reciprocal

**Branch** `win/046-piece-quotient`

## Before coding

**Idea A30.** A warp divides each piece index n by the number of pieces per row group d. For d and n small, the high half of (n + 1) × floor((2^32 − 1) / d) is exactly floor(n / d). The product before flooring is strictly below (n + 1) / d and at least (n + 1) / d − (n + 1) / 2^32. Since (n + 1) × d fits in 32 bits, that error cannot cross the lower integer boundary. Share the reciprocal across iterations. Keep the same partial sums, lane assignments, and order. Derive the actual maximum from the supported shapes and check it exhaustively.

**Prediction.** The dense projection and grouped matrix calls account for over half of 25.8 million cycles at width four. Saving 50 cycles per iteration × 10 iterations × 180 matrices would recover 90k cycles, about 0.35%. Expect decode ×1.0035, unchanged prefill and memory, score +0.35%. A reciprocal expensive enough to compute can erase that gain.

**Sources.** [037](037-decode-index.md), [038](038-walk-jobs.md), [039](039-job-bounds.md), and the dense matrix loop.
