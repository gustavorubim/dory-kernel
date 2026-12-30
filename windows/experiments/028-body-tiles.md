# 028. Tune register use in the eight-token body

**Branch** `win/028-body-tiles`

## Before coding

**Idea A21.** Eight-token verification keeps eight rows of eight sums at once in dense projections and reads four sparse columns ahead. It has 168 registers and 312 stack bytes per thread. Reducing weight reuse may lower the live set enough to win time. Measure dense row groups of four and eight with sparse lookahead two and four, then try a smaller input tile where it reduces stack pressure. Keep shorter pass widths unchanged. Check the compiled stack, whole generations and real eight-token passes before choosing.

**Prediction.** In 025 the 8-token NVFP4 down projections were around 2.4 million cycles per reported pass, up from 1.6 for four. Assume 20% of passes run long, 25% of their cycles are affected and those speed up by 10%. That gives about 0.5% faster decode. If the stack falls by 160 bytes, memory shrinks by 15 MB, another 0.26%. Prefill unchanged. **Score +0.8%**, below the bar unless the change also simplifies the code. Compare full answers because splitting a row across warps can change summation order.

**Sources.** [020](020-inputs-within-reach.md) on sparse input traffic and [027](027-lean-head.md) on the stack.

## Result

**REJECT** on 6e9db24, attempt 1. Median paired score change -0.23%, 1 of 5 rounds won, 3.16% needed for a speed win. Absolute score 6.189. KL 8.247e-8, top-1 100.00%, token gap 0.

| Same-session medians | Main | Candidate |
|---|---:|---:|
| Decode tok/s | 286.75 | 286.12 |
| Prefill tok/s | 1995.33 | 1992.68 |
| Memory GB | 2.86996 | 2.86992 |

## Why

On 24 varied inputs every variant generated the same tokens in 895 passes. After rebuilding the control, 027 ran at 245.20 tok/s at the end of the sweep. With eight rows and four inputs per group, reducing sparse lookahead from four to two reduced the stack from 312 to 304 bytes per thread but averaged 244.61 tok/s. Four rows cut the stack to 24 bytes but averaged 241.2 tok/s at either lookahead. Keeping eight rows and halving the input group averaged 239.3–239.4 tok/s. The official comparison confirms that even the closest of these changes is flat to slightly slower.

## Lesson

Reducing live data costs reuse or the ability to overlap loads. The eight-token body already uses an effective balance. Check the executable after every merge because the judge builds main before the merge. The sweep above used a freshly rebuilt 027 control.
