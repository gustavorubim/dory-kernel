# Assembly derived from Windows 055

On 31 December 2026 the owner changed the performance objective to extracting additional speed from Windows 055 itself. This line supersedes the standalone assembly score as the optimization target. Keep A000 and the A001 result intact. The handwritten implementation remains independently runnable.

On 31 December the owner authorized adding the exact D010 merge-verdict commit to local main as an optional build alongside 055. The integration includes the D010 review and export instructions. This was a single exception to the branch isolation rule below. Future experiments continue in dedicated worktrees.

## Baseline D000

Use the real local executable built at 1022f21, its embedded PTX and its deployed seven_all weights. Extract the GPU module and native machine code. Split PTX by function for editing and reassemble with NVIDIA ptxas for sm_89. Verify that rejoining the files reproduces the native module byte for byte before any performance changes. Check the linked result, not only an intermediate file.

Keep the original x64 host instructions. Use the same pinned C++ inputs, launch wrappers, compiler flags and runtime for the host, verify the .text section against the accepted binary and produce separate named host listings for study. An assembly listing is not evidence of authorship. This line explicitly permits the compiler-derived host and device code of the accepted engine. Report hand edits separately. Never call this the all-handwritten version.

D000 must pass the Windows quality gates, exact greedy comparisons, the original inference contracts and the 4,096-token checks. Establish repeatability using five alternating pairs of the actual 055 and the reassembled equivalent. The original 3.158% floor applied through D002. Pause judging above 5% control noise and preserve the complete record. No holdout, evaluation-only trainer data or answer caches may guide optimization.

## Optimization

Independent worktrees and branches win-asm/055-best and win-asm/DNNN-slug, under worktrees/win-asm-*. Only change windows/asm/derived on this line. Never merge to main, edit the Windows judge or official records, or delete an experiment branch. Keep the recovered version in history.

One idea per experiment, committed prediction with arithmetic before implementation, three judged attempts at most. The clean best worktree owns the evaluator. Only candidates based on the latest best and limited to assembly source and their own note may enter. Compare freshly rebuilt opponents using the unmodified Windows timing, memory, quality and scoring functions. Keep the exact frozen 055 as the external control. Report progress against 055 and paired strength against the current incumbent. D000 starts at 055 parity. Require a real improvement over 055 for the first performance promotion. Confirm the final best directly against 055.

## Promotion policy v2, effective after D002

On 31 December at 10:52 Eastern, the owner requested more flexibility on the assembly line and confirmation of D002 for promotion. The original Windows gate stays intact in its own climb. Never revise an old row. Recheck the frozen second version of D002 as D003, with a fresh prediction and no tuning. It had the highest paired score gain and a smaller change than version three.

- Use the Windows scoring formula, quality and 0.90 component gates. Preserve exact verified greedy tokens, all features and full precision. The first pair of opponents are the incumbent and trial.
- A speed win needs at least 4/5 paired wins and a median gain of at least 1% or twice the measured D000 noise, whichever is larger.
- For a smaller gain above D000 noise with at least 4/5 wins, run five more pairs with reversed starting order. Both batches must beat the measured noise on median score with at least 4/5 wins in each, and both must pass all component gates. Record both batches. No repeat on failures.
- A genuine simplification with fewer source lines and ratio at least 0.995 remains eligible under the Windows rule. Do not call this a measured speedup unless the speed criteria also pass. Preserve the component gates for both verdict routes.
- Only the dedicated evaluator appends to the new ledger. Promote only a merge verdict at the exact tested revision. Keep every result, lesson and chart in this directory.

Use one GPU job, refuse busy starts over 15%, cool below 60 °C, check free memory and keep passes far below the Windows two-second watchdog. No downloads, installs, system changes, pushes or changes to the owner's programs. Stop for review at ten experiments, eight consecutive rejections, suspect gates or noise above 5%. Respect the owner's 6 PM Eastern horizon.
