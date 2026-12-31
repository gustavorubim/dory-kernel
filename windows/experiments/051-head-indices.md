# 051. Use the contiguous output-head indices directly

**Branch** `win/051-head-indices`

## Before coding

**Idea A35.** The head accounts for about 7% of a four-token verification. A token's 96 groups of 32 values are contiguous. Read the linear index directly, use bounded element indices for rough weights and scores, and remove redundant token-index arithmetic. Preserve the five-bit approximation and exact fallback, token order and bar.

**Prediction.** A 3% improvement in the head would give .07 × .03 = .21% decode. Expect unchanged prefill and memory, score +0.2%. The compiler may already fold the contiguous input expression. Check outputs, logit equality and full-context memory.

**Sources.** [027](027-lean-head.md), [050](050-weight-offsets.md) and local group indexing.
