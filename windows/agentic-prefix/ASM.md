# Cross-engine check for C16

The D029 cache prototype matched all 664 output tokens and the expected reuse count on 56 requests, including the full-context and divergence tests. It reused 48,896 input positions, with 832,634,880 bytes of allocated checkpoint storage and 7,116 MiB free at the last sample. These results are for R weights in separate copies of the original and modified hosts.

The research executable built with a changed host. The cubin extracted from that executable and the cubin produced by ptxas both matched the D029 SHA-256 digest `b995eaecc0e7b7b96a55bcec08d7a6dff0923b3e88c4e39d5489d129a5945a7c`. The cache adds no GPU instructions to inference kernels. Copying snapshots uses CUDA device-to-device transfers.

Run `build.py --build --target asm R` and `compare.py edge-asm-R test --target asm` with the study's pinned local assets. The original launcher verifies the model, accepted executable and original weights before the research harness uses its own copies.

Prediction before building the D029 lab copy. On 061, 72,960 of 157,876 input tokens could be reused. On the same conversations, expect the same reuse count on the assembly engine. If reading takes 30% of the cold total and 45% of reading time disappears, projected end-to-end speed is 1 / (1 − 0.30 × 0.45) = 1.16×. The fraction should rise if a better drafter reduces decoding time. Expect similar first-token and decode behavior to the 061 study.

Use the original 055 host source for the D029 build. Apply the same optional host cache inside an isolated working directory. Require the exact accepted D029 cubin digest and an unchanged, qualified local model. Check the bare accepted engine against its original identity before staging research weights in separate lab copies. Repeat the context-boundary test first. Compare the same drafter and inputs between cache-on and clean control. No assembly change or official judgment is involved in this transfer.
