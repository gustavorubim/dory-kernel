# 040. Run the accepted row in a dedicated drafter kernel

**Branch** `win/040-resume-drafter`

## Before coding

**Idea A7.** The projection and first note still use every verifier row. Since [026](026-draft-one-row.md), later steps resume only the accepted row and are already launched separately. The launch nevertheless dispatches through the head kernel, including unrelated normalization and shortlist code, with 1024 threads for 512 features. Give resumed drafting its own loop over consecutive steps and tune the block size. Keep the same synchronization counter, two-layer network, exact token decisions, prompt scoring and timings.

**Prediction.** [031](031-pass-prices.md) put three guesses at 0.229 ms and the occasional extension at 0.241 ms. If less code and 512 threads save 25% of 0.229 + .18 × 0.241 = 0.272 ms in a 10 ms pass, decode ×1.007, prefill ×1.000, memory ×1.000, **score +0.7%**. Fewer warps will make each do more rows of the vocabulary and can increase time. Check acceptance and output across prompt mixtures.

**Sources.** [010](010-five-bit-head.md), 026, 031, the live profile after 036 and the engine's launch and guess functions.
