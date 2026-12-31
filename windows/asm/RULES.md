# Optional Windows assembly series

[The assembly specification](SPEC.md) defines the independent A000 baseline, promotion against the assembly incumbent and reporting against 055. During a noise pause follow the owner's review decision in section 3.

The control is Windows 055, commit `1022f2125dbb58931cb9a438278eeb9f5e541c6c`. Its engine and the deployed seven_all file are fixed. The main repository stays on main. Only the separate assembly tree changes. All work is local. Keep the application, driver, clock and power settings as they are.

## Qualification

Develop on win-asm/parity. Use small known-answer tests, the NumPy traces, the accepted control, and the unchanged Windows measurement functions. Implementation checkpoints are not speed experiments. Qualify the complete engine before any tuning. Show an inventory of engine-owned instructions, all assembler inputs, imports, GPU modules and generated SASS. Temporary bridges, C or C++ objects, CRT calls, CUDA C++ kernels, generated PTX, host helpers that perform inference and precomputed model answers disqualify a build.

The host uses MASM, the Windows x64 ABI, Win32 and the CUDA Driver API. Every device routine including weight preparation must have authored PTX source. NVIDIA ptxas generates the native sm_89 instructions. Python is for tests and evaluation. Keep controls and generated artifacts out of the build inputs of the qualified engine.

Match the model, K=2 per-loop cache, 4,096 context, token and chat contracts, diagnostics, seven_all proposals, copy policy, conditional extension and exact rescoring. Test every accepted prefix length and rejected suffix, subsequent recurrent replay, cache and ring wrap, and repeated resets. No lossy changes. Track logit and state differences even when all tokens agree.

## Measurement

Use an exclusive session on the RTX 4070. Refuse a busy board. Use the Windows judge's cooldown, warm-up, trim, fresh processes, 96-token requests, external timings, and external memory counters. Stay well below the Windows timeout on every launch. Check occupancy and cooperative support before using grid-wide waits. Report sampled full-context dedicated and shared peaks plus minimum board memory free separately from the judge's memory figure.

The trusted evaluator lives outside candidate branches. Import the pinned judge functions read-only with the original config, golden digest and corrected llama.cpp baseline. Never call the official record, noise or judge commands from this series. Keep the official holdout and trainer reporting windows out of development. At a review freeze both sides before running holdout. Report the chart, best score, three lessons and next work.

## Climb

After qualification, initialize win-asm/best at the qualified commit. Freeze the evaluator and the assembly noise estimate independently. Check the accepted engine against itself first. Start each candidate as win-asm/NNN-slug in worktrees/win-asm-NNN-slug. Never reuse a number. Predict before implementation. One idea per branch. Allow changes only to assembly src/, build.cmd and its own experiment note. Require a clean committed worktree based on the latest best. Keep every branch.

Apply all Windows gates including mean KL ≤ 0.002, top-1 ≥ 98%, gap ≤ 0.1 and worst component ratio ≥ 0.9. Also require exact greedy checks. Up to three attempts. The median paired score must exceed or equal 1 plus the largest of 2%, official Windows noise and assembly noise, with at least four of five wins. A net code deletion at ratio ≥ 0.995 qualifies as a simplification under the same gates.

Only the assembly evaluator appends to experiments/ledger.jsonl. Preserve all outcomes. Merge only the exact commit with an assembly merge verdict into win-asm/best. Write final commentary in a separate records commit, including rejected notes. Never promote assembly to main through this runner. Stop for review at calibration, ten completed experiments, eight consecutive rejections, noise above 5%, a suspect gate or only lossy options. Explain any >1.3× jump with bandwidth and correctness checks.
