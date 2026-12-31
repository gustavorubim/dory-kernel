# 050. Use bounded element offsets for verification weights

**Branch** `win/050-weight-offsets`

## Before coding

**Idea A34.** Decode computes addresses for both the dense and sparse matrices using 64-bit indices. Even a hypothetical VOCAB × FFN matrix contains 1,610,612,736 elements. Each index into a real packed weight array is smaller, and the sparse byte offset is below FFN × WIDTH. Use 32-bit offsets from the same 64-bit base pointers. Do not change loads or floating point operations.

**Prediction.** With over half of pass cycles in dense matrices, a 1% reduction in their cost would give +0.5% decode. The compiler may already infer some limits. Expect decode ×1.005, prefill ×1.000 and memory ×1.000, score +0.5%. Check stack usage, output equality, exact logits and 4096-token memory.

**Sources.** [029](029-tile-offsets.md), [037](037-decode-index.md) and the fixed model sizes in shared.h.

## Result

**MERGE** on e82293f, attempt 1. Median paired score change +0.38%, 5 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.460. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 296.35 | 297.86 |
| Prefill tok/s | 2012.27 | 2011.29 |
| Memory GB | 2.86792 | 2.86792 |

## Why

The packed format loads an eight-weight unit by its element index, so callers no longer track its byte size. Addresses still use 64-bit base pointers. The first version with explicit byte arithmetic gave +0.24% and +0.37% in two orders. Both versions lowered wide stack use from 288 to 272 bytes per thread and matched all 16,777,216 logits across 26 prompt lengths.

With typed loads, 24 varied questions gave 221.60 → 222.21 and 221.06 → 222.36 tok/s. Generated tokens and 1780 observed passes matched. At 3968 + 128, decode went from 178.17, 190.50 and 204.00 to 179.10, 191.39 and 204.61. Prefill went from 2099.8, 2115.6 and 2113.5 to 2103.1, 2115.6 and 2113.0. Both peaked at 2874.22 MB dedicated and 81.79 MB shared, with 7736 MiB free.

## Lesson

Every single matrix fits within signed 32-bit indexing even though the whole model requires 64-bit pointers. Indexing elements directly also keeps the sparse load interface independent of how many bytes each group of eight weights uses.
