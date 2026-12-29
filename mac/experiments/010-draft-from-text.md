# 010: guess the next words from text that repeats

**Idea:** A4 · **Branch:** `exp/010-draft-from-text` · **Date:** 2026-12-28

## Before coding

**Hypothesis:** generating is limited by reading 3 GB of weights per pass. If one pass checks several tokens, those bytes are shared. Text often repeats itself: names, code, phrases from the question. So look for the last 2 or 3 tokens earlier in the text, and guess that the same words follow. The model checks the guess, and only words it would have chosen anyway are kept, so the output does not change.

**Simulated first** on text the model had already generated (96 tokens per prompt, match 3 then 2 tokens, guess 3):

| | Chat | Code | Maths | Long |
|---|---|---|---|---|
| Benchmark prompts, tokens per pass | 1.09 | 2.26 | 1.38 | 1.19 |
| Holdout prompts | 1.12 | 1.20 | 1.20 | 1.16 |

Only 16% of passes carry a guess, so ordinary text pays almost nothing. Accepting a match of a single token drafts in 45% of passes for little more, so the minimum is 2.

**What it needs:**
1. Matrix kernels for 2-4 tokens that read each weight once.
2. A way back when a guess is wrong. The KV cache just moves its position back. The recurrent state can't be undone, so a checking pass doesn't save it. The pass keeps the state's inputs, and once the number of right guesses is known, the state kernel alone is replayed for those tokens.
3. The convolution's last 3 inputs move to a ring of 8 rows indexed by position, so going back needs no copying.

**Prediction:** 27% fewer passes on the benchmark prompts. If a 4-token pass costs 1.6x a normal one, that is about +25% decode. On the holdout prompts, more like +7%. The code prompt asks for a function to be rewritten, which is the best case for this idea, so **the benchmark flatters it** and both numbers should be reported.

## What changed while building

**The first version was barely worth it.** Checking 4 tokens cost 73 ms, against 34 ms for one, so guesses had to be mostly right to pay. A profile per kernel showed why:

| Kernel, 1 token to 4 tokens | First version | Fixed |
|---|---|---|
| 4-bit, 9216 x 3072 | 189 to 530 us (x2.8) | 176 to 229 us (x1.3) |
| FP8, 3072 x 3072 | 121 to 129 us (x1.07) | not measured again |
| Whole pass | 34 to 73 ms (x2.1) | 34 to 45 ms (x1.3) |

The 4-bit kernel held a whole block of 16 inputs for each of 4 tokens, plus the decoded weights: about 96 floats per lane. The FP8 kernel works in blocks of 8 and held half that. The likely cause is that the 4-bit kernel ran out of registers and spilled to memory; I inferred that from the fix and can't see the register count directly. The fix keeps the packed bits in registers and decodes 4 columns at a time, so only 16 inputs are held.

**Against `main`, same machine, one run each. The text is identical on all seven prompts:**

| | Chat | Code | Maths | Long |
|---|---|---|---|---|
| Benchmark | x1.10 | x1.95 | x1.34 | x1.08 |
| Holdout | x1.09 | x1.18 | x1.14 | not run |

**Is a gain above 1.3x a bug?** No: the bytes per pass haven't changed, there are fewer passes. The code prompt was simulated at 2.26 tokens per pass.

## Result

**Verdict:** merge · +32.0% score, won 5 of 5 rounds (started on battery, plugged in during the run) · decode 25.0 → 33.2 tok/s, prefill 138 → 139 tok/s, memory 3.01 → 3.02 GB, answers identical

**Was the prediction right?** Close: I predicted +25% decode and got +32%. The simulation of how often guesses are right held up. The gain was larger because a checking pass costs 1.3x a normal one, not the 1.6x I assumed.

**Read this number with care.** Most of the gain comes from one benchmark prompt that asks for code to be rewritten (x1.95). On the holdout prompts I measured x1.09 to x1.18. For ordinary new text, expect about +10%.

**Learned:**
- When the limit is reading weights, the best fix is to share each read between several tokens.
- Registers are a budget. The same arithmetic ran 2.3x faster per kernel once it held a quarter of the inputs at a time. Decode late, and keep data packed until it is needed.
- Simulating on saved text took minutes and picked the settings (match 2 to 3 tokens, guess 3) before any kernel was written.
