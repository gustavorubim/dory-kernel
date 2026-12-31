# Assembly derived from Windows 055

On 31 December 2026 the owner changed the performance objective to extracting additional speed from Windows 055 itself. This line supersedes the standalone assembly score as the optimization target. Keep A000 and the A001 result intact. The handwritten implementation remains independently runnable.

## Baseline D000

Use the real local executable built at 1022f21, its embedded PTX and its deployed seven_all weights. Extract the GPU module and native machine code. Split PTX by function for editing and reassemble with NVIDIA ptxas for sm_89. Verify that rejoining the files reproduces the native module byte for byte before any performance changes. Check the linked result, not only an intermediate file.

Keep the original x64 host instructions. Use the same pinned C++ inputs, launch wrappers, compiler flags and runtime for the host, verify the .text section against the accepted binary and produce separate named host listings for study. An assembly listing is not evidence of authorship. This line explicitly permits the compiler-derived host and device code of the accepted engine. Report hand edits separately. Never call this the all-handwritten version.

D000 must pass the Windows quality gates, exact greedy comparisons, the original inference contracts and the 4,096-token checks. Establish repeatability using five alternating pairs of the actual 055 and the reassembled equivalent. The original noise floor remains 3.158%. Pause judging above 5% and preserve the complete record. No holdout, evaluation-only trainer data or answer caches may guide optimization.

## Optimization

Independent worktrees and branches win-asm/055-best and win-asm/DNNN-slug, under worktrees/win-asm-*. Only change windows/asm/derived on this line. Never merge to main, edit the Windows judge or official records, or delete an experiment branch. Keep the recovered version in history.

One idea per experiment, committed prediction with arithmetic before implementation, three judged attempts at most. The clean best worktree owns the evaluator. Only candidates based on the latest best and limited to assembly source and their own note may enter. Compare freshly rebuilt opponents using the unmodified Windows timing, memory, quality and scoring functions. Keep the exact frozen 055 as the external control. Report progress against 055 and paired strength against the current incumbent. D000 starts at 055 parity. Require a real improvement over 055 for the first performance promotion. Confirm the final best directly against 055.

Use the Windows formula, gates and simplification rule. Require every component ≥0.90, at least four wins in five and a median score gain at least the largest of 2%, Windows noise and D000 noise for a speed win. Preserve exact verified greedy tokens. Retain all features and full precision. Only the dedicated evaluator appends to the new ledger. Promote only a merge verdict at the exact tested revision. Keep every result, lesson and chart in this directory.

Use one GPU job, refuse busy starts over 15%, cool below 60 °C, check free memory and keep passes far below the Windows two-second watchdog. No downloads, installs, system changes, pushes or changes to the owner's programs. Stop for review at ten experiments, eight consecutive rejections, suspect gates or noise above 5%. Respect the owner's 6 PM Eastern horizon.
