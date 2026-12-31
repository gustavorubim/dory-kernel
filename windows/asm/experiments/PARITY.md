# Assembly qualification

Before coding, 31 December 2026. The [handoff](../../experiments/review-20261231.md) pins the Windows 055 engine with seven_all. Preserve every feature and first establish whether both sides can be compared fairly.

## A0 and A1 prediction

The clean 055 control against itself should give a ratio near 1, all gates green and worst noise below 5%. The stored 3.158% noise remains a floor. The headroom check uses the board's actual free memory.

Start with an independently linked MASM and PTX executable. The first GPU test will exercise real packed model formats, including signed zeros and subnormals. Check all 16 NVFP4 codes, 256 MXFP8 byte patterns and 65,536 BF16 patterns. Expect 65,808 × 4 = 263,232 output bytes. This tests the ABI, rounding and transfer path. It predicts no model speedup.

## A1 result

The native smoke test returned 263,232 bytes. All 65,808 bit patterns agreed including signed zeros, BF16 payloads and both E4M3 NaN encodings. This is a wire and format check only. It does not exercise block scales or model inference.

The first link pulled in a compiled CUDA 13 loader with an unresolved _fltused symbol. Building a plain import library from the driver's exports removes that loader. The executable now imports only KERNEL32.dll and nvcuda.dll. The PTX assembler reported ten registers, zero stack and zero spills for decode_codes.

## A2 prediction

Read the two original shards in MASM, validate offsets and perform model-side transformations. Test the 131,072-row output head against exhaustive CPU evaluation, with identical scores in the accepted four-accumulator order, then verify the error bound. There are 131,072 × 96 = 12,582,912 scale blocks. The bound needs 21 bytes per block and a 4-byte radius per row, 264,765,440 bytes in all, versus 415,236,096 bytes of exact weights and scales. Keep the authoritative rows mapped. Check a forced shortlist overflow, a missed threshold and a tie independently.

## A2 progress

Windows x64 maps both safetensors shards read-only. It parsed 1,382 tensor, scale and bias records, checking dimensions against byte ranges. On the last out51 vector from the reference trace, the independent NumPy implementation and the assembly scorer agreed bit for bit on all 131,072 scores and returned token 1784.

The handwritten sizes and pack_head PTX kernels produced 131,072 conservative row radii when checked against float64 norms. All bytes matched in 33 rows sampled at intervals of 4,093. Minimum step code 752. A separate executable forces shortlist and fallback branches.

## A3 prediction

Record the same layer order and verify intermediate states before assessing any speed. A useful trace must cover embedding + 14 input + 48 shared + 2 seam + 14 output = 79 hidden tensors and the final logits for K=2. Record the first divergent layer and whether the discrepancy is arithmetic, dispatch or storage. Development-only control kernels, if used to isolate host errors, must have a separate executable and can never enter the climb.

## A3 diagnostic results

At K=2 the two CPU conditioning vectors match the NumPy reference to 4.99e-8 relative L2. All K=1 through K=4 checks were below 1e-7. The descriptor test found 1,147 operations with 34 recurrent, 33 MLP and nine attention visits. The selection checks passed for lower-token ties, overflow and a missed bar.

To separate host bugs from device arithmetic, the test-only trace and generation programs load the pinned control's CUDA C++ module. They use the native assembly loader, preparation, recorder, exact head, drafter policy and state controller. All 79 intermediate layers and the final logits passed the reference's 0.01 limit. Worst error 0.000193 on out51. Greedy tokens matched 055 on 19 requests and 737 outputs including 3968+128, 4095+1, resets and short tails. These are diagnostic results, ineligible for A000.

## Protocol checks before replacing the GPU

The JSON diagnostic accepts fixed-count and chat requests and writes logits and named traces. Reset and chat stops passed. Of 81 layer and logit arrays, 39 were identical to the control. The state0 difference reached 1.2e-6 and out51 reached 0.00060 absolute on the diagnostic prompt. Relative L2 was 4.49e-6 for final logits. Investigate conditioning, activation and reduction rounding if any token diverges.

## A4 prediction

Implement the device path in authored PTX. Start with a straightforward resident interpreter for the recorded operations and explicitly bounded rendezvous. At K=2 sixteen KV pages × 9,437,184 bytes = 150,994,944 bytes at full context. The verified first implementation can be slower than 055. No performance claims before qualification.

## A4 results

All engine-owned inference code is now MASM and handwritten PTX. A build-time text expander expands literal PTX macros. NVIDIA ptxas produces sm_89 SASS, including its scheduling, register allocation and spills. The only two imported DLLs are KERNEL32 and nvcuda. Test-only binaries still support the pinned control module, a forced proposer and detailed diagnostic output.

The initial PTX run got the embeddings right and produced NaNs in the first recurrent layer. A per-op dump first found them at GDP. A local register in the exponential macro had the same name as its caller's output. The computation disappeared into the inner scope. Rename the caller's temporary and reject register capture at macro expansion. Rechecking the actual computation is important because a successful assembly says nothing about register initialization.

| Check | Result |
|---|---|
| Reference, all 79 hidden tensors plus logits | Worst relative L2 0.000192316 at out51, logits 0.000155828 |
| 055, JSON, reset and chat stops | 32 generated tokens matched twice, confirmed first and interior stops, clean follow-up |
| 055 arrays | 1 of 81 bit-identical, relative L2 9.18e−6 on logits and 6.99e−6 on chunk-boundary logits |
| Fixed-count 055 comparison | 737 / 737 outputs over 19 requests including 3968+128, 4095+1, chunk tails and ring wrap |
| Seven_all against the 055 device diagnostic | 113 / 113 identical draft decisions, words and calibrated chances. 95 three-turn, 15 seven-turn and three final single rows. Both 3- and 2-token copies exercised |
| Forced proposer vs sequential greedy and 055 | All 52 batches passed. 624 / 624 outputs with widths 1–8, accepted counts 0–7, including the follow-up after rewind |
| DORY_PROFILE | Repeated report groups, counts, reset and unchanged stdout passed |

The [fresh 055 control](A0-20261231-100000.json) passed with 0.2912% maximum noise and 0.999786 median after the earlier high-noise review. The original five pairs remain separate. The owner's 6 PM instruction opens the independent local climb after A000 qualification. Main remains under owner control.

## Later checkpoints

Compare exact layer and policy outputs before timing. The estimated speed effect of changing the language alone is unknown. The target baseline for comparison is 297.97 decode, 2005.88 prompt tokens/s and 2.868 GB counted memory. The profile measured 9.153 ms for four rows and 12.128 ms for five. Leave instruction scheduling studies until qualification.

Sources include Windows 002, 010, 012, 025, 033, 041, 049, 054 and 055, windows/src/shared.h, the accepted loader and kernels, docs/MODEL.md, and the local CUDA 13.0 driver header.
