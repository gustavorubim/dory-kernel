# 011: the CPU's matrix unit helps read prompts

**Idea:** D4 · **Branch:** `exp/011-cpu-matrix-unit` · **Date:** 2026-12-28

## Before coding

**Hypothesis:** reading prompts is limited by arithmetic, not memory. Removing all input reads from the prompt kernel speeds it up only 15%, and removing the decoding 5%; the rest is multiplying. The GPU does about 1,100 GMAC/s on the big matrices. The M4's CPU has a matrix unit too (SME2), and it sits idle.

**Measured first:** a small test that only multiplies, with one CPU thread.

| | CPU | GPU (512-token prompt) |
|---|---|---|
| Alone | 770 GMAC/s | 184 tok/s |
| Both at once | 550 GMAC/s | 181 tok/s |

So they barely disturb each other. A second CPU thread adds nothing while the GPU is busy.

**The change:** each big matrix (3072 x 3072 or larger) is split by rows. The GPU computes the first part and the CPU the rest, at the same time. They hand over with Metal shared events, about 190 times per 256 tokens.

**Prediction:** if the CPU keeps 400 of its 550 GMAC/s after decoding weights and waiting, the big matrices run 1.36x faster. They are about 85% of the time, so prefill gains about 1.29x. Decode is unchanged. Score: 1.29^0.25 = +6.6%.

**Risk:** the handovers. At 0.1 ms each they would cost 19 ms of roughly 1,100 per chunk, which is fine. At 1 ms they would eat the whole gain.

## Result

**Not judged: stopped by my own measurement.** On the judge's prompts, prefill went from 177 to 187 tok/s (x1.053, unofficial, best of 3). That is about +1.3% score for some 300 extra lines. There is no ledger row.

**Checked:** the CPU kernel's results match directly computed values for all four weight layouts, at four positions each, and the engine's first word was the same as `main`'s. Because I stopped, I did not run the full quality check on the CPU path.

**Was the prediction right?** No. I predicted x1.29, assuming the CPU and GPU would not disturb each other. My first test said so, but it used a small loop that never touched the engine's data.

**What it really looks like** (512-token prompt, tok/s, CPU given 20% or 30% of the rows; about 184 without the CPU):

| | 20% | 30% |
|---|---|---|
| CPU does nothing, GPU does only its share (wrong answers) | 214 | 225 |
| CPU works, but the GPU never waits for it (wrong answers) | 207 | 208 |
| Real thing | 188 | 182 |

So a perfect handover would give about x1.12, and in practice the CPU finishes its rows after the GPU. Why the busy CPU slows the GPU is not proven. A shared power budget is my best guess.

**Learned:**
- The matrix unit is only fast at outer products. Other vector work on it ran at about one operation per nanosecond. Decoding with NEON made the CPU kernel up to 6x faster.
- The CPU must not read a buffer the GPU is still reading: 189 tok/s became 155. Giving the CPU its own copy fixed it. CPU writes next to GPU writes did no harm.
- Metal shared events cost about 0.11 ms per round trip, and the two sides do overlap. A GPU kernel that waits on a plain memory flag set by the CPU hung in my test.
- Test the parts together before predicting. Two things that don't disturb each other in a toy test can do so in the real program.

