# Lossless traffic study after D026

## Prediction before coding

Gustavo shared a recommendation to reduce the bytes transferred for each four-input pass. On the measured D025 development request the large NVFP4 and MXFP8 up projections accounted for 12.5% and 10.6% of the four-input pass. An NVFP4 scale byte per eight bytes of weights costs 1/9 of this traffic. An MXFP8 scale byte per 32 costs 1/33. If every scale fit in half the space for free, these two groups alone could save 0.125/18 + 0.106/66 = 0.855% of total time at the same bandwidth.

First measure every eligible tensor. Omit the CPU-only conditioning projections. Keep sparse down and dense traffic separate. Count the recurrent layers twice in a K=2 scan. Quantify the entropy of raw weights and scales and round-trip a block scale packing scheme including headers, alignment and raw escape. Check the narrower seven-bit FP8 weight proposal on every block. Predict any practical gain will be smaller than the quoted 7% ceiling. No altered model, inference, judge or held-out data is needed.

Local sources include the Windows 055 loader, the saved D025 profile at length 256 and the earlier exploratory scripts build/entropy.py, build/pack7.py and build/scales.py. The earlier scripts already investigated packing statistics. They did not test an integrated Windows inference path.
