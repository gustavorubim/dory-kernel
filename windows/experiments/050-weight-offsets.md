# 050. Use bounded element offsets for verification weights

**Branch** `win/050-weight-offsets`

## Before coding

**Idea A34.** Decode computes addresses for both the dense and sparse matrices using 64-bit indices. Even a hypothetical VOCAB × FFN matrix contains 1,610,612,736 elements. Each index into a real packed weight array is smaller, and the sparse byte offset is below FFN × WIDTH. Use 32-bit offsets from the same 64-bit base pointers. Do not change loads or floating point operations.

**Prediction.** With over half of pass cycles in dense matrices, a 1% reduction in their cost would give +0.5% decode. The compiler may already infer some limits. Expect decode ×1.005, prefill ×1.000 and memory ×1.000, score +0.5%. Check stack usage, output equality, exact logits and 4096-token memory.

**Sources.** [029](029-tile-offsets.md), [037](037-decode-index.md) and the fixed model sizes in shared.h.
