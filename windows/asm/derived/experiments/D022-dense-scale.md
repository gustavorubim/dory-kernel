# D022 · Combine the two powers of two in dense NVFP4 scale preparation

## Prediction before coding

Parent aff9a4c. After D015 and D016 the scale byte is still shifted into FP32 position and multiplied by 2^120, then multiplied again by 2^-12 or zero for a suppressed lane. Select 2^108 or zero first and multiply once. The denormal input can be as small as 2^-129 and both results are normal or exact zero. Use float multiplication to keep subnormal scale codes 1 to 7 correct. An integer exponent bias alone would fail there. Check all 256 scale patterns with both lane conditions before testing.

For four rows remove four FP32 multiplies from roughly 650 issued instructions in dense NVFP4. Assume a third of this reaches the critical path in 30% of a pass. Expect decode and score +0.06%, unchanged prefill and memory. Prefer the shorter logic if tied. Sources are D015, D016, D021 and the model scale scan.

## Result

**MERGE** at ec6b78ccf, attempt 1. The paired score changed by -0.003% with 2/5 wins. The one-batch speed threshold was 1.000%. Decision basis was simplification. The weighted score was 6.948320.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 311.059 | 310.907 |
| Prefill tokens/s | 2259.439 | 2264.086 |
| Counted GB | 2.865820 | 2.865832 |

Paired ratios 1.000698, 0.999045, 0.986017, 1.000263, 0.999967. The change from the frozen D000 control score was 7.011%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 12 samples the process reached 2874216448 dedicated bytes and 81788928 shared bytes, with at least 7999 MiB free. See [the ledger](ledger.jsonl).

All 512 active and inactive scale calculations agreed. The four-row kernel contains four fewer FMUL operations and the eight-row stack stayed at 256 bytes. The shortest matrix path is still limited by more than scale adjustment.

## Lesson

Merging the two scale multipliers gave an essentially flat paired score. It shortens the live calculation without discarding any subnormal scales. Do not claim a decode gain.
