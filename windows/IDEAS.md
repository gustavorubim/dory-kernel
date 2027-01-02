# Ideas backlog: Windows

"Expected" is arithmetic, not measurement: predict, then find out. The **Mac** column says what the same idea gave there, see [the Mac backlog](../docs/IDEAS.md).

Status: ⬜ open · 🟢 merged · 🔴 rejected · ⏸ needs the owner

## Windows drafter and prefix cache · 2 January 2027

- 🟡 F23. [I4](drafter/overnight/I4.md) replaced 41% of the tool targets with more varied conversations at the same network size. Two training seeds gave 8.22% and 8.70% more decode throughput on the second development panel against the same trainer with the older tool mix. The [frozen comparison](experiments/review-20270102.md) supports offering I4 locally. The official 064 drafter stays `again2`.
- 🟡 C16. [Process-local prefix reuse](agentic-prefix/README.md) saved 18.41% elapsed time with I4 on CUDA 064. Cache resets, divergent prompts and the 4,096 boundary passed. Keep reuse optional and reset at conversation boundaries.
- ⬜ F24. Build a new development set with several unrelated workflow structures. Compare a fixed-size I4 continuation against an equal-budget control across two seeds. Measure first-guess errors, accepted prefixes, drafting cost and actual tokens/s separately. Keep all published evaluation sets closed to training and selection.
- ⬜ A44. On new synthetic inputs, isolate the first change in prompt reductions between 060 and 061. Check full vocabulary scores and close decisions before timing any new ASM port. [D032](asm/derived/experiments/D032-prompt-rounds.md) stopped on changed scores even though all tested winners agreed.

## Windows CUDA and ASM · 1 January 2027

- 🟢 A43. [064](experiments/064-short-verify.md) keeps the width-four reduction order for two and three tokens and skips unused inputs and products. On top of 063 it clears the bar against 061 by 0.0102 percentage points, +3.168% paired score, 5/5. Decode 317.02, prefill 2,455.58 tokens/s. The narrower bodies alone cut 1.0–1.8% from short passes and at most 0.43% from the measured average across widths. In 12,919 development passes only 80 had five to seven tokens. Specializing those has little room to help without changing proposal length.
- 🟢 F22 and C11. The accepted 064 engine now carries the original 063 drafter `again2`, column splits for short prompts and the whole-line reads from 062. The archived standalone 062 and 063 attempts keep their original verdicts.
- 🟡 F23 and C16. [Complete simulated conversations](drafter/agentic/README.md) raised accepted guesses per pass on development and helped clean CUDA 061 and D029 on separate agent tasks. [Prefix reuse](agentic-prefix/README.md) reduces repeated prefill work. These remain optional studies. Check long-context cost and generalization on new workflows before changing defaults.

## Windows CUDA and ASM · 31 December 2026

**Checkpoint after 062, 31 December, 19:42 Eastern.** `main` is at 061 with `more_text`. Holdout: 217.9 tokens per second for writing and 2,335 for reading at 2.873 GB, up from 205.6 and 1,954 on 055; llama.cpp gets 65.5 and 1,776. On the judge's questions: 312.0 and 2,388.

- 🔴 A41. [058](experiments/058-wide-tensor.md) tried the tensor cores for passes over five to eight tokens. Stopped before the judge: waiting for weights takes 86 to 94% of a wide pass, so faster arithmetic can save at most 0.4 ms of a pass that is used 18% of the time.
- 🔴 A42. [059](experiments/059-paired-unpack.md) unpacks weights two at a time as exact 16-bit pairs, as D010, D013, D015 to D018 and D028 do. +2.0%, 5/5, below the bar of +3.2%. It brings the C++ engine within 0.2% of the assembly one, so the next branch that clears the bar should start from it.
- ⬜ A43. Kernels for five, six and seven tokens. In simulation +0.4 to +0.8%. A better rule for when to guess further has at most +12% to gain, but a learned estimate made it 0.4 to 1.0% slower.
- 🔴 F19. A larger drafter, study on `win/drafter-capacity`. After 4,000 steps from nothing, two and three times as many numbers guess 0.3 and 0.4% more words but need 5.3 and 10.8% to pay for their time; five times as many guess 11% fewer. Four layers instead of two, 10,000 steps from a finished start: +0.4% words, 1.1% slower in all. Cheaper attention (GQA, MLA) saves too little; spending the saving on a third layer gives +0.4%, within luck. What helps is more text and averaging networks.
- 🔴 F20. [060](experiments/060-more-text.md) gives the drafter 36% more text and starts it from averaged weights, on 059's kernels. On 48 varied questions +5.1% in the C++ engine and +3.5% in the assembly one, with the same texts. The judge's four questions take exactly as many passes as before, so there it got only 059's part: +2.3%, 5/5, below the bar. Its drafter went to `main` with 061.
- 🟡 F21. The drafter after 9% more text and 10,000 more steps (`win/062-whole-lines` has it): +1.2 to +1.7% in both engines on 48 varied questions, same texts. The judge's four questions show +0.1%. More text still helps, but less each time.
- 🟡 F22. The drafter `again2`, after another 8% more text and 10,000 more steps (on `win/063-column-ranges`): +1.7 to +2.4% over `more_text` in both engines on 48 varied questions, same texts, and +1.8% on the judge's four. More text hasn't stopped helping.
- ⬜ F23. **Train the drafter on agentic conversations.** In [agentic tasks](https://github.com/gustavorubim/dory-kernel/blob/win/agentic-bench/windows/agentic/README.md) a pass brings 2.2 words instead of 2.5 to 2.65, and `again2` is only 0.8% faster than `more_text`. None of its 34,040 training texts has tools or a second question, and none is longer than 513 tokens. Tool calls themselves are written fastest and the thoughts slowest, so it needs whole conversations, with Dory's own replies. The collector must first take longer texts. Guessing as well as on ordinary questions would bring 199 to about 230 tokens per second (estimate). Take other tasks than the ones in the test, and add `<tool_call>` to the word list.
- 🟢 C8. [061](experiments/061-last-round.md) lets the warps share the last jobs of a prompt pass. Together with 059 and 060 it was merged at +4.2%, 5/5: 311.0 tokens per second for writing, 2,387 for reading. The new drafter is on `main` with it.
- 🔴 C11. [063](experiments/063-column-ranges.md) cuts the large matrices of brief prompts into 256 rows × a range of columns, so that every core has the same work and reads only its inputs. 3 to 7% faster up to 64 tokens in both engines, slower from 65 on. With 062's whole lines and the drafter `again2`: +2.3%, 5/5, 316.8 tokens per second for writing and 2,450 for reading, score 7.22. Below the bar, but the best so far: start the next branch from it, about 1% more would clear the bar.
- ⬜ C16. **Remember what was read.** Every request starts from nothing. In [agentic tasks](https://github.com/gustavorubim/dory-kernel/blob/win/agentic-bench/windows/agentic/README.md), 92% of the prompt tokens had been read for the request before, and reading takes two thirds of the time. Going on from the last state when a request only adds to the text should finish the same requests 1.7 times as fast, and also going back to where the last question began 2.4 times (estimates). The judge can't see it: it sends every prompt once.
- ⬜ C17. **Faster reading of long prompts.** From about 512 tokens on, llama.cpp reads faster than we do: 3,239 against 2,335 tokens per second at 7,168. It reads 512 tokens in a pass, we 256, and our passes slow down as the context grows. Writing suffers too: 10.1 ms per pass at 2,000 to 3,000 tokens of context, 11.8 above 7,000. At 4,800 tokens a pass takes about 1.6 ms longer than with a short text, while reading its 170 MB of earlier keys and values should take 0.35. Profile a pass at 6,000 tokens of context first.
- 🔴 C12. `split`, which prepares the inputs of a prompt pass, takes 17,000 cycles per call however few tokens there are, because only 4 of 46 cores work on 32 tokens. Lab test: two steps that all cores share, first each token's largest value, then the halves. Together they still take 13,000 cycles, half of it waiting for each other. 24 to 32 tokens got 0.8 ms faster (3%), 96 and more nothing. Not worth 20 more lines.
- 🔴 C13. [062](experiments/062-whole-lines.md) asks for whole 128-byte lines of weights ahead when reading by row. 24 tokens 26.0 → 22.3 ms, 96 tokens 46.1 → 42.9, 256 and more the same. With a drafter trained once more: +0.5%, 5/5, below the bar. Put both on top of the next change that clears it.
- 🔴 C14. Two lab tests after 061, no branch. Letting the cores start at different columns made prompts 4 to 12% slower: reading the same inputs at the same moment is good, because the L2 cache then fetches them once. Asking for the next step's weights while computing this one made by-column matrices 69% slower at 256 tokens. These kernels don't wait for a late answer; they use all that the caches deliver.
- 🟡 C15. 061 and C13 in the assembly engine: branch `win/asm-last-round` compiles the four prompt functions from C++ and puts them into D029. Prompts +6.0%, writing the same, score +1.4% in 5/5 rounds, exact (KL 8.0e-8). The reversed order gives +1.4% and 5/5 again. Measured with the judge's functions but without a ledger row: the assembly climb's own judge has to decide.
- 🟢 A40. [057](experiments/057-stream-weights.md) combined the D003 weight streaming policy and D005 aligned input loads in CUDA. The official Windows judge measured +4.07% across five wins. Decode rose 2.11% and prefill 7.87% with `seven_all`.
- The [ASM review](asm/derived/experiments/review-D030.md) compares D029 to fixed CUDA 055. Keep this comparison separate from CUDA 057's official result. The [coupled trainer](drafter/coupled/README.md) retains profile 055 until a new profile is measured.

## Windows overnight inference climb · 30–31 December

**31 December closeout.** See the [final review](experiments/review-20261231.md), [direct paired measurements](experiments/paired-20261231.json) and [25 trainer decisions](drafter/coupled/review-025.md). Use 055 (1022f21) with seven_all for the assembly comparison. It beat 037 in 15/15 fresh pairs at +1.66% median paired score with effectively flat memory. Frozen holdout 205.64 tok/s. First establish full parity, then profile the roughly 3 ms verification jump at five tokens.

- 🔴 A39. [056](experiments/056-host-reciprocal.md) −0.23%, 1/5. Fifteen additional pairs were effectively flat. Host setup failed to reproduce 046 despite reusing descriptor padding.

- ⬜ A39. Combine the exact integer reciprocal from 046 with the operation description. Test whether preparing the divisor once on the host recovers the speed of 047 without specializing two matrix widths.

- 🟢 A38. [055](experiments/055-matrix-barriers.md) −0.14%, 2/5. Simplified sparse barriers only. The dense condition gave no clear benefit.

- ⬜ A38. Avoid a second shared-memory barrier when a matrix is immediately followed by the grid rendezvous. Keep barriers between independent grouped projections.

- 🟢 A37. [054](experiments/054-warp-row-mask.md) +0.03%, 3/5. The warp OR revisits 042 with three fewer lines and 8 fewer stack bytes per wide thread.

- ⬜ A37. Revisit 042 using one CUDA integer OR reduction to build the live row mask without hand-extracting ballot bits.

- 🔴 F18. [053](experiments/053-third-epoch.md) −1.84%, 0/5. +1.51 to +1.75% on 48 varied prompts, matching the +1.65% forecast. No extra memory. Keep seven_all deployed.

- ⬜ F18. Compare the 10,500-step trainer champion against deployed weights. The new model gained on both seeds with no extra memory.

- 🔴 A36. [052](experiments/052-whole-jobs.md) +0.13%, 5/5. No clear effect on separate varied questions. The broader evenly divided condition was slower.

- ⬜ A36. Adapter up projections fit one piece. Check whether these matrices can avoid the shared reduction and the associated two barriers.

- 🟢 A35. [051](experiments/051-head-indices.md) −0.016%, 1/5. Accepted as a simplification. The head stack fell to 80 bytes but the body still sets the peak.

- ⬜ A35. Carry the 050 element indexing into the exact shortlist calculation. The head reads 96 blocks per vocabulary row. Simplify token indexing and check the head stack.

**041–050 review, 04:43 Eastern.** The [chart](experiments/chart.html) shows three accepted changes and seven rejected. Best official score 6.460 on e82293f. The separate checkpoint gave 298.41 tok/s on speed and 205.40 tok/s on holdout, up from 201.90 on 037. Holdout prefill was 1959.29 tok/s at 2.873 GB compared with 1799.43 tok/s and 5.127 GB for the reference at 65.76 decode tok/s.

1. The first few guesses now cost about 0.17 ms. Specializing the scratch and computation to the surviving row let the benefit of 040 reach 041.
2. The best trainer candidate after 19 decisions gained 0.99% in simulation but lost 3.10% on the official workload. Keep the trainer and engine leaders separate. The higher copy-confidence threshold on 043 also varied considerably by workload.
3. Changes to integer arithmetic in the matrix loop can improve both simplicity and speed. Partial sums and narrow weight offsets met both goals. A future layout should avoid adding host assumptions like 047 unless it gives a larger benefit.

Continue alternating trainer and inference. Next investigate the adapter inputs and output projection costs. Keep comparing logits and checking long-context memory.

- 🟢 A34. [050](experiments/050-weight-offsets.md) +0.38%, 5/5. Using narrow indices and typed loads cut two lines and 16 bytes of wide stack. Matched 16.8 million logits.

- ⬜ A34. Apply the bounded offsets from 029 to verification weights. Preserve 64-bit pointers and narrow only element indices inside individual matrices.

- 🔴 A33. [049](experiments/049-replay-updates.md) +0.09%, 4/5. Decay alone was exact but flat. Cached update and gate prototypes showed state differences and were dropped.

- ⬜ A33. Replay the exact recurrent updates produced during verification. The [048 timing](drafter/coupled/p048.json) shows replay time rising to .306 ms at seven accepted proposals. Save update factors in place of old inputs.

- 🟢 A32. [048](experiments/048-partial-sums.md) +0.22%, 4/5. Identifying each partial sum by whether its warp starts the job removed redundant indexing and matched every checked logit.

- ⬜ A32. Use the order of the warps sharing a matrix job to index partial sums. The reduction should not need to re-derive the first job of every participating warp.

- 🔴 A31. [047](experiments/047-dense-widths.md) +0.76% paired, 5/5 wins and zero changed logits. The two known dense widths avoid division but add a constraint on future models. Explore a simpler common implementation of piece assignment.

- ⬜ A31. [046](experiments/046-piece-quotient.md) made division cheaper. In the dense loop, only 256 and 3072 input columns occur. Test using those dimensions directly.

- 🔴 A30. [046](experiments/046-piece-quotient.md) +0.57%, 5/5 with no material memory cost. Keep the bounded exact division on its branch for review.

- ⬜ A30. [037](experiments/037-decode-index.md) left one per-piece division in the dense loop. Try a bounded exact integer reciprocal with the same job and column assignments.

- 🔴 A29. [045](experiments/045-active-prefix.md) +0.11%, 5/5. Parallel counts preserved the order with no extra memory. The bulk of the sparse path remains.

- ⬜ A29. Parallelize the count and prefix of active feed-forward columns. The sparse path in 020 reads the same counts in all lanes. Preserve all column assignments and order.

- 🔴 F17. [044](experiments/044-longer-seven.md) −3.10%, 0/5 official. The trainer's longer7 gained 0.99% estimated and 0.41–0.75% on 48 varied prompts. Keep seven_all deployed. Continue matching new trainer trials against longer7.

- ⬜ F17. Test the [trainer winner](drafter/coupled/status.json) longer7 on 041. Same shape and weights format, 7,000 fine-tuning steps instead of 4,000. Estimated +0.99% on selection.

- 🔴 F15. [043](experiments/043-copy-tail.md) −0.10% official, 1/5. Discounting short copy tails gained 1.44–1.81% on varied and 3.14–4.22% at full context with no memory change. Keep as a separate result.

- 🔴 A28. [042](experiments/042-row-mask.md) +0.26% in 4/5 rounds, two extra lines. The single ballot reduced stack in the wide verifier. Investigate the larger cost of reading and multiplying weights across the entire projection.

- ⬜ A28. The [041 profile](drafter/coupled/p041.json) puts the jump from four rows to five at 3.00 ms. In the feed-forward projection, fold the live mask across tokens once before handing it to the sparse matrix.

- 🟢 A7. [041](experiments/041-one-row-scratch.md) +0.87%, 5/5 with four fewer lines. Reused 040's dedicated launch and specialized all post-selection scratch and reductions for a single row. Full-context dedicated and shared peaks 2874.22 and 81.79 MB.

**035–040 review, 21:49 Eastern.** Accepted [036](experiments/036-shared-attention.md) and [037](experiments/037-decode-index.md). Best official score 6.365. The [chart](experiments/chart.html) tracks all verdicts. In the checkpoint run 037 decoded at 292.86 tok/s on speed and 201.90 on holdout. Holdout prefill was 1942.30 tok/s and memory 2.873 GB. The reference on holdout gave 65.59, 1784.93 and 5.127 GB. These results are for reporting only.

1. Shared KV reads saved the most at long context. One shared loop removed more code than adding a separate read-ahead path.
2. Decode fits a single token group. Expressing that fact in the hottest matrix loop paid more than precomputing job boundaries.
3. The dedicated drafter gained 0.85% with 16 more lines. Keep the branch and revisit the one-row scratch layout only after the [trainer series](drafter/coupled/README.md). The [profile](drafter/coupled/p037.json) puts the greatest cost at the transition from four to five verification rows.

**Capacity check.** Three 3968 + 128 token sequences completed at 177.53, 189.06 and 201.78 decode tok/s. Prefill was 2095.73, 2102.86 and 2101.56 tok/s. Process peaks across 28 samples were 2876.31 MB dedicated and 81.79 MB shared. At least 7734 MiB of board memory remained free. Treat these as sampled peaks. A nonzero shared counter alone cannot establish paging.

- 🔴 A7. [040](experiments/040-resume-drafter.md) +0.85% with 5/5 wins, +0.2 MB and 16 extra lines. Retain for a coupled follow-up with simpler one-row scratch. The first trainer calibration uses 037.

- 🔴 A27. [039](experiments/039-job-bounds.md) precomputed exact matrix boundaries. +0.18%, 4/5, added a pointer and a table. Simpler reciprocal versions changed assignments at rounding boundaries.

- 🔴 A26. [038](experiments/038-walk-jobs.md) replacing the quotient with a counter changed paired score by +0.01% and increased stack. Nested loops lost up to 1.7%.

- 🟢 A25. [037](experiments/037-decode-index.md) +1.56% paired, 5/5, seven lines removed. Decode has one token group. The remaining division by pieces per row is on the critical path for dense matrices. Compare a short list of column sizes with walking the pieces in order.

- 🟢 A24. [036](experiments/036-shared-attention.md) consolidated attention with four reads ahead and two decode queries per group. Removed 33 lines, +0.33% official, +8.02% at 3936 and −0.46% at 64.

- 🔴 A23. [035](experiments/035-decode-read-ahead.md) +0.49%, 4/5. Four reads ahead gained 5.40% near 4k. With 023 grouping, +10.49% near 4k and −0.82% at 64. Check whether compiler unrolling and independent addressing can obtain this cheaply.

- 🟢 F16. [033](experiments/033-marginal-cost.md) carries forward the measured 031 prices as incremental costs. +0.82% paired score, 5/5 wins, judge accepted the simplification. Rates should be measured again if verifier geometry changes.

### Reconsidering previous rejections · 19:33 EST

**Decision proposal for the owner.** Keep the ordinary merge path. For small, low-maintenance changes consider a second path. Freeze the candidate, then require three new alternating five-pair batches, at least four wins in each, each batch median above +0.5%, and an improvement on separate varied prompts. Check the same quality and regression gates and repeat calibration across sessions. Keep the higher hurdle for extra kernels, state or code paths. These are recommendations only. The existing judge remains authoritative.

The 3.158% Windows threshold came from the worst single pair of five identical-engine pairs on 29 December. The median of those pairs was −0.708%. The configured minimum is 2%. On 30 December, rebuilt bdedfae against itself in five batches of five, interleaved with bdedfae against c525c58 in three batches of five. Used the unchanged Windows duel with its cooling, fresh processes and alternating order. No official verdict or calibration file changed.

| Trial | Batch medians, % | Individual wins | Pooled median |
|---|---|---:|---:|
| Same engine | −0.022, −0.058, +0.049, −0.022, +0.176 | 15/25 | +0.049% |
| 031 | +0.700, +0.742, +0.827 | 15/15 | +0.742% |

The largest absolute individual control swing was 0.483%. One identical-engine batch won every pair. Wins alone can fool us. This is one session on a quiet machine and 030 saw a much larger disturbance. Confirm on different sessions before selecting any permanent floor.

| Windows work | Decision now |
|---|---|
| 010 (+3.02%) | The exact five-bit shortlist is already in 012 with paged KV (+7.39%). Keep the fallback. |
| 015 invalid first attempt | Packaging issue resolved on attempt two. Training work has since moved on. |
| 016 exploratory | Next-operation prefetch reached 017. Fetching unrelated weights interfered with other reads. No spare traffic budget demonstrated. |
| 018 (+2.14%) and 020 exploratory | Both shipped in 021 (+4.95%). The current draft model builds on that design. Reusing either branch would double count the benefit. |
| 023 (−0.27%) | +6.16% near 4k on the older engine. Recheck the crossover with the new verifier before adding a second path. |
| 028 (−0.23%) | Smaller tiles cost reuse. Revisit only with a different data layout. |
| 030 (+0.62%, 3/5) | Additional scratch and note handling have poor payback. Try balancing the tail within the existing allocation. |
| 031 (+0.77%, 5/5) | Highest priority. Simplify the objective by charging only for the incremental cost of guesses. |
| 032 (−3.21%) | A strict seven-token suffix helped two other workloads. Keep the existing fallback because the cost of missing a short match is large. |

Other lessons from Windows notes include the 384-thread prefill trial in 003, the compiler sensitivity in 005 and 007, and overlapping gains in 017. A different tile layout could justify rechecking prompt parallelism. The skipped matrix in 004 changed the answers and remains excluded. The small adapter jobs, early GDP fetch and shared scale reads in 020 showed little or negative benefit.

**Mac cross-check, from notes only.** Overlap in 003 recovered in 015 after speculation added more parallel work. The 009 sketch gave way to the exact shortlist in 017. Prompt sparsity in 012 is relevant only if enough columns stay zero across an entire CUDA tile. Measure that first. 013, 017 and 018 all merged on later attempts. 022, 024, 025 and 026 shipped together as 027 (+7.20%). Their separate scores cannot be multiplied blindly since memory traffic and execution can overlap.

**Trainer cross-check.** Across the 21 rejected runs, more_words, two_outputs and three_brains added little. Three layers gained 0.01% on the trainer's selection metric and wide_768 and big_hidden lost speed. Extra computation has a real price on the verifier. Diffusion, DFlash, DSpark and their deeper or loss variants all lost at least 3%. None justifies a new engine path. Adam rate changes, Muon and NorMuon variants affect training. Muon came closest (+0.49%) but the equal-time result was negative. Keep that question on the trainer. The current inference priority is using the existing seven guesses more efficiently.

- 🟢 F16. Express 031 as expected additional accepted tokens minus additional pass time measured in tokens. The fixed cost of the first word cancels for every choice.

- 🔴 F15. [032](experiments/032-copy-confidence.md) gained 1.84% on varied prompts and 4.96% on already repeated passages, but lost 3.21% and 5/5 official pairs. Keep the short-match option. Test transitions into a copy separately from long runs.

- ⬜ F15. Check copy accuracy against suffix length in 031’s traces. Avoid paying for long verification on weak matches. Keep the current drafter and pass prices as the control.

- 🔴 C9. [030](experiments/030-chunk-size.md) compared ten sizes. 320 gained +0.62% score in a noisy session with +19 MB. 448 was fastest on independent prompts. Keep 256.
- 🔴 C10. [034](experiments/034-prompt-tail.md) moved 64 tokens to short prompt tails. +6.45% at 257 tokens, +1.74% on a boundary-heavy sweep, +0.21% overall score. Keep for future prompt scheduling work.

- 🟢 C6. [029](experiments/029-tile-offsets.md) shared prefill offsets and narrowed the element index. Up to 39 fewer instructions in a tile loop, +0.22% official prefill. A simplification.

- 🔴 **028** Reduce register pressure in the eight-token body. Smaller tiles lost reuse on varied prompts. Two sparse columns ahead lost 0.23% in the judge. Keep four.

- 🟢 A22. [027](experiments/027-lean-head.md) simplified the projection loop and cut the eight-token head to two rows. Choice stack 544 → 112 bytes, process peak −17.1 MB. Speed flat. The body now sets the stack limit.

- 🟢 [025](experiments/025-conditional-seven.md) implemented F2 with seven_all and conditional extension. Score +4.29% on the official workload, near flat on 24 varied texts. All eight possible acceptance lengths occurred. The extra 53 MB matters.
- 🟢 F13. [026](experiments/026-draft-one-row.md) finished drafting only on the accepted row. Score +3.36%, 5/5 rounds, same estimated pass count on 24 varied prompts. The stack fell only from 576 to 544 bytes per thread.
- 🔴 F14. [031](experiments/031-pass-prices.md) measured 8.90, 9.18, 9.37, 9.53, 12.74, 13.01, 13.09, 13.28 ms for widths one through eight. Price tuning gained 2.03% on varied questions and 0.77% official score.
- 🔴 A21. [028](experiments/028-body-tiles.md) tested smaller tiles independently of drafting.

## Windows inference cycle 022–024 · 30 December

The [trainer](drafter/README.md) promoted real questions, a second layer, longer training and finally `all_data`. [022](experiments/022-all-data.md) brought the two-layer winner into the engine. Keep three sequential guesses and the exact verifier as the control. The paired score bar is 3.16%. At flat decode, that takes 13.24% faster prefill or about 171 MB less memory. The predictions below are conditional estimates.

1. **A20 · [023](experiments/023-grouped-attention.md) rejected.** Three query heads shared one read. Score −0.27%, zero wins. Across two texts per length with identical outputs, decode was −0.11% at 256, +1.25% at 1,024 and +6.16% at 3,999. Keep the branch for long contexts.
2. **F2 · Conditional drafting is the next study.** In the [seven_all simulation](drafter/seven_score.txt), 2.056 / 1.979 = +3.89% and 2.005 / 1.939 = +3.40% on the reporting half. The printed +5.4% uses an older baseline. The simulator sees all confidences and charges for selected guesses. In the engine, the CPU chooses after the GPU computes guesses. Charge for all work.

   **Offline replay after 024.** Use the same 7-position trace capped at three, same bins and rate grid as [long_blocks.py](drafter/long_blocks.py). Fit bins, rates and the extension threshold only on 458 selection texts. Freeze them for 456 reporting texts. Price the first three at 0.0308 plain passes and all four extras together at 0.0388. Compare always paying for extras with paying only if the product of the first three calibrated probabilities reaches a threshold (0.25 to 0.95 in steps of 0.10). Once paid, select the length using expected output minus rate × verifier time. Walk accepted prefixes and weight each kind of question equally.

   | Verifier cost | Eager gain on reporting split | Conditional gain | Threshold | Passes paying extra |
   |---|---:|---:|---:|---:|
   | 1.51× | +0.81% | +3.45% | 0.55 | 17.8% |
   | 1.40× | +2.64% | +5.26% | 0.45 | 22.7% |
   | 1.30× | +5.23% | +7.40% | 0.25 | 37.6% |

   These are modeled gains in tokens per unit time. At 1.51×, a 16 MiB memory increase alone would consume the margin above the bar. Measure extension overhead, copies, head and replay before judging. Target 1.40× and keep the current three-guess path as control.
3. **F2 · Eight-token verification if the cost works.** The local a1 body profile is 30.89 million cycles against 20.51 for one token and 89.02 for the old eight-token path. Time the head and drafter too. Preserve the fast 1–4 paths. Before allowing seven guesses, protect the convolution history on rejection. Eight writes into eight slots overwrite two inputs needed if the first guess fails. Reserve at least ten or stage writes. Audit note history, GDP replay, export width and decision tables. Compare sequential generations after each possible rejection, including ring wrap. Isolated logits cannot cover this.
4. **C6 (completed in 029) · Reduce prefill tile address work.** In 011, 80 of 371 instructions calculated addresses. Hoist row offsets or advance pointers across a tile group, preserve both input halves. With 70% of prefill in matrices, a 10% cut in matrix time gives 7.5% faster prefill and +1.8% score. Check the instruction count and whole prompt time.
5. **C9 · More prompt tokens per weight read.** Test 512 versus 256 on full chunks only, with 256-token KV pages unchanged. Budget about 65 MB more scratch unless arrays share space. At +65 MB, prefill needs about +18.5% for a merge. First check 512-note wrap and prompt tails. [024](experiments/024-share-scratch.md) already shares scratch space. Measure actual peak memory again with the larger buffers.
6. **A9 · GDP replay.** A replayed token updates the state but discards its query output. First check whether the compiler already removes that last dot product. At 4% GDP share, one third replay and one quarter removable work, the ceiling is about 0.3% decode. Pursue as a simplification or alongside separately measured work.

Revisit the block prices only if measured costs change. In 015 price tuning alone gave less than 1% on varied prompts. Hold the reporting split and official holdout out of tuning. Profile real generations with copies, verification, the exact head, replay and the drafter active.

**Parked for this cycle.** F1/F11 lost the controlled trainer comparison. F8/F9/F12 lose fresh states to hide about 3% of a pass. F10 is a throughput study for another workload. A3/A10, small scratch reductions and pure wait tuning have little standalone upside. Require a profile before A2/A5/A7 or hand-written PTX. Keep A8/A15–17, B6 and F3/F4/F7 closed. LastKV changes the target model and needs approval. Shared drafter KV, deeper feedback and attention backward recomputation belong in the trainer backlog.

## A. Overheads: new on this machine

| | Idea | Expected | Mac |
|---|---|---|---|
| 🟢 A1 | **One launch per pass.** The kernel works through the recorded list by itself. | 002: +11.8%, 1.9 ms less | 015: +7.4% for fewer waits |
| ⬜ A2 | **Fewer waits**: fuse small operations into their neighbours (norm, conv + GDP, the gate). | 1.2 µs each | open |
| 🟢 A4 | **Ask for everything before waiting.** Small operations read a little, wait, and read a little more. | 004: +8.5%. Norm and GDP hardly gained, for a reason still unknown | not needed: other threads fill the time |
| 🟢 A6 | **Share the rows evenly.** A warp took 4 whole rows, so the last round of every matrix was nearly empty. | 009: +14.1% (holdout decode x1.07) | not needed |
| ⬜ A5 | **A cheaper wait.** Some 480 waits of 1.2 µs are 5% of a pass. | Up to +3% | |
| ⬜ A3 | **Start the next pass before the last token is printed**, or keep the kernel running between passes. | Measured in 010: some 100 µs of 10,000 per pass. A flag that the CPU watches gained nothing | 015 |
| ⬜ A7 | **Split the big kernel** into a few, launched one behind the other, so that the compiler can fit each to its work. | 010 did it for the last steps: free, and it undid a 20% slowdown elsewhere | |
| 🔴 A8 | **Ask for the next weights before waiting.** Memory has nothing to do for about 17% of a pass, while the cores wait or do small steps. | 016: 1 word 1.6% faster, 4 words 3% slower. The small steps wait for memory themselves, and the requests stand in their way | |
| ⬜ A9 | **Faster small steps when writing:** GDP reads 4 numbers at a time, every core does its own norm so that nobody waits for it, and the two adapter matrices in one go. | Decode up to x1.04 | |
| ⬜ A10 | **A shorter gap between passes.** The CPU prints words while the next pass runs since 017. What is left of about 11.5 ms: launching 0.045 ms and choosing the exact words 0.049 ms. That is not arithmetic: vector instructions changed nothing. The rows of the output head come from a file in memory, and the CPU waits for them. It could load the rows of the likely words while the card works. | Up to +0.4% | |
| 🟢 A11 | **Fetch the description of the next operation early.** | 017: +1.9% alone. Taking it out of 019 costs 1.6% | |
| 🔴 A12 | **Read the weights in another order**, so that memory opens fewer rows. | Five orders in a small test, all 447 to 463 GB/s of the 504 on paper. Nothing to gain | |
| 🟢 A13 | **A smaller program.** The kernel for 4 words went from 158 to 137 KB. | 017: almost nothing on top of A14 | |
| 🟢 A14 | **Add up many sums at once.** 16 sums over 32 lanes take 80 exchanges one by one, or 16 if each lane passes on the half that it won't get. | 017: most of its +3.9% | |
| 🔴 A16 | **Warps take pieces when they are free.** Every large matrix loses about 15,000 cycles, whatever its size. A warp has a fixed list of about 12 pieces, and memory answers some warps later than others, so a core waits for its slowest warp. | Tried: decode -8%, every matrix slower. Asking for the next weights while calculating was as bad, -9% | |
| 🔴 A17 | **24 warps per core instead of 16** for four words, so that the small matrices divide evenly. | Tried: every operation got slower, the pass by 5%. Fewer registers per warp, and memory was already asked for more than it can deliver | |
| 🔴 A15 | **No separate norm:** the adapter's first matrix normalizes its own input. | Tried: right, but 4.4% slower. It doubled the size of the program | |
| 🟢 A18 | **Unpack a weight in one line, and scale it once** instead of scaling every sum. 13% fewer instructions. | 019: +1.7%, and shorter code | |
| 🟢 A19 | **Divide a group of matrices among the cores as one list**, by bytes and arithmetic. Before, every core worked through all six matrices in front of the recurrent step. | 020: decode +0.6% on top of B5. Merged in 021 | |
| 🔴 A20 | **Read KV once per group of three heads in decode.** | [023](experiments/023-grouped-attention.md) scored −0.27%. At 3,999 tokens decode gained 6.16%. A 0.51 ms increase per thousand seen in the earlier study includes work that grouped loads cannot remove. |

## B. Read less per token

| | Idea | Expected | Mac |
|---|---|---|---|
| 🟢 B1 | **Skip the zeros** in the MLP's second matrix, stored by column. | 008: +11.0%, the same on the holdout | 006: +13% |
| 🟢 B2 | **Guess the next words** by copying from the text, and check them in one pass. | 006: +28.2%, x1.13 in decode on the holdout | 010: +32% |
| 🟢 B3 | **Guess with a tiny network.** `windows/src/guesser.bin` is a copy of the one trained on the Mac. | 007: +22.0% (holdout decode x1.09) | 014 and 016: +12%, +7% |
| 🟢 B4 | **5-bit copy of the output head** with a proven limit. | 010: +3.0%, rejected by 0.2%. 012, together with D2: +7.4% | 017: +5.9% |
| 🟢 B5 | **Fetch the inputs once per core** when skipping zeros, not once per warp. | 020: decode +2.1% in the lab. Merged in 021 |  |
| 🔴 B6 | **4-bit head**, with the errors along 64 fixed directions stored. | Tried in 010: 7 times as many words left to check in chat, decode -1% | |

## C. Faster prompts

| | Idea | Expected | Mac |
|---|---|---|---|
| 🟢 C1 | **A real matrix-matrix kernel.** | 003, together with C2: +36.8%. 20% slower than llama.cpp until 005 and 011 | 005 and 013: +14%, +7.5% |
| 🟢 C2 | **Tensor cores**, with each input split in two 16-bit halves so that nothing is lost. | 003 | not available |
| 🟢 C4 | **Keep the warps of a core in step** in the large matrices, so that they keep sharing each read of the inputs. | 005: +3.7%, prefill x1.20 | not needed |
| 🟢 C5 | **Add up the lost half in 16 bits**, which costs half as much, with the block scales already in the weights. | 011: +3.6%, prefill x1.18. Now ahead of llama.cpp | not available |
| 🟢 C7 | **Small kernels that wait less** in a prompt: attention reads each key once for 8 tokens, GDP breaks its chain of dependent steps with algebra. | 014: +5.0%, prefill x1.165 | |
| 🟢 C8 | **Share the matrices evenly over the warps** in the last round, by cutting pieces into columns. | 061, with 059 and 060: +4.2%, prefill x1.10. Measured after 014: 256 tokens 3% faster, 25 tokens 22% | |
| 🟢 C6 | **Fewer ordinary instructions around the tensor cores.** 371 for 4 tiles, 32 of them tensor instructions. Unpacking weights and computing addresses are most of it. | Without all else they take a third of the time | |
| 🟢 C3 | **Attention for many tokens** that reads each key once for several of them. | 014, with C7 | 008: +6.3% |
| 🔴 C9 | **More words at once in long prompts**, 512 instead of 256, as llama.cpp does here. | Same measurement: llama.cpp reads 2,727 words/s from a prompt of 1,000 and 3,181 from 8,000. We read 2,179 and 1,968. For 250 words we lead, 2,236 to 1,452 | |

## D. Less memory

| | Idea | Expected | Mac |
|---|---|---|---|
| 🟢 D1 | **Share temporary storage across layers.** | [024](experiments/024-share-scratch.md) merged as a simplification. Requested 15.43 MB less, external peak unchanged. |
| 🟢 D2 | **Grow the KV cache** in blocks of 256 tokens instead of reserving 4,096. | 012: about -104 MB | open |
| 🟢 D3 | **No gaps between arrays**, and no stack: each array goes into the smallest gap that fits. | 013: +5.0%, -294 MB | |

## E. Other ways to drive the GPU

| | Idea | Expected |
|---|---|---|
| ⬜ E1 | **Vulkan**: like Direct3D 12, but with access to tensor cores. Needs a shader compiler, so ask first. | Must beat 446 GB/s and 1.2 µs |
| ⬜ E2 | **Hand-written PTX** for the hottest loop, where the compiler does badly. | Look at its output first |

## F. Speculative decoding: guess more words, check them in one pass

**What limits it here**, measured after 010. A pass over 1, 4 and 8 words takes 25, 29 and 42 million cycles, that is 1, 1.17 and 1.7 times a plain pass. The 8 is a trial that loads its inputs a few at a time, because otherwise it runs out of registers and takes 60. If every guess is right with the same chance, words per plain pass's time are:

| Chance | 4 words per pass | 8 words per pass |
|---|---|---|
| 60% | **1.9** | 1.4 |
| 70% | **2.2** | 1.8 |
| 80% | **2.5** | **2.5** |
| 90% | 2.9 | **3.4** |

This table describes the old engine. The measured seven-word study above supersedes its constant-acceptance assumption.

| | Idea | Expected |
|---|---|---|
| 🟢 F0 | **A larger guesser of the same kind, trained here** on far more text, one word after the other. | 015: +7.9%. Words per pass on unseen prompts 1.55 → 1.93 |
| 🔴 F11 | **DSpark**, a parallel drafter with a table correcting each guess from the preceding word. | [Trainer comparison](drafter/README.md) against the two-layer sequential network at 12,000 steps. Two layers −4.3%, four layers −3.0%, its own loss −6.2%. |
| ⏸ F12 | **DPara**, draft while checking using older hidden states. | [018](experiments/018-drafter-with-memory.md) simulated −9%. Drafting now costs about 3% of a plain pass. |
| ⏸ F1 | **DFlash and DFlash 2.** Predict the block in parallel and optionally correct for earlier words. | DFlash −6.4% in the trainer. DFlash 2 trailed sequential attention 2.237 to 2.326 words per pass in 018. |
| ⬜ F2 | **An eight-token verifier using tensor cores.** | See the updated plan above. The fast prototype still caps generation at three guesses. |
| 🔴 F3 | **Two candidates for the same word** (a tree, as in EAGLE or Medusa). With 4 words per pass, the second candidate takes the place of a third guess, which is worth about as much. It also needs a copy of the recurrent state per branch. | Nothing, by arithmetic |
| 🔴 F4 | **Drafting with the model itself**, one loop instead of two. | Ruled out on the Mac: right 7.6% of the time |
| 🟢 F5 | **A guesser that reads the whole text**, with one attention layer over its own notes on all earlier words. | 018: +2.1% at the judge, too little alone. 021, together with 020: **+5.0%** |
| 🟢 F6 | **More varied training data and two layers.** | 022 scored +8.4%, 5/5 rounds. See [all_data](drafter/champion.json). |
| 🔴 F7 | **Several drafters at once**, trained differently, with their scores added up. Each costs about 1% of a pass and 26 MB. Suggested by the owner. | Two equally good ones get 2.23 words per pass together, the better one alone 2.20. Too little for its time and memory |
| ⏸ F8 | **A CPU drafter** using earlier states while the GPU verifies. | Larger networks lost on cost. Reconsider only with a new source of timely state. |
| ⏸ F9 | **Draft while the large model works.** | See F12. |
| ⬜ F10 | **Several conversations at once.** 64 texts in one pass gave 700 words per second in total, without any guesses, against 210 for one conversation. Suggested by the owner. | Outside the score, which counts one conversation. Compare with llama.cpp doing the same |

## Lossy: needs the owner's approval

⏸ Everything in section E of the Mac backlog.
