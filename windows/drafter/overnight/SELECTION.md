# Frozen comparisons for the second part of the study

## Ordinary continuation

A first development screen chose U4 from E4 and U4. The larger network won on calibration and lost its five archived speed pairs. Leave that result in place. The second comparison considers only E5, U5 and their shared-weight baseline's average H5 (E4 plus E5). Use the same three equally weighted ratios and at least two positive directions as before. Freeze the leader before the speed measurement. Keep five alternating pairs, the exact output requirement, the control guard, and all attempts. Do not use these four prompts to design training changes.

## Agent continuation

Use the earlier 40 development conversations and a second 40-task development panel with simulated multi-field tools. Compare R, D4, F4, H4, G4, J4 and I4. Collect each trace once with warm-up. Explicitly count passes and emitted tokens per pass. Require exact stops, output IDs, tool calls, results and state. Report capped replies too.

Rank by the geometric mean of emitted token ratios and observed decode ratios on the two agent panels, all four relative to D4. Emissions track acceptance with no timing variation. Measured throughput includes the actual cost of making more guesses. Require at least 99% of R's reasoning and direct rates on the original development set, at least 98% of D4's original agent throughput and more than 3% over R on each agent panel. For selection an increase in deployed bytes is charged by the same square-root memory factor as the Windows score, relative to 2.868 GB. This criterion only chooses a candidate for evaluation. Never apply it to official verdicts. Keep D4 if no eligible successor scores at least 0.5% better. Note any inconclusive differences in the report.

## Independent evaluation after the freeze

Before opening any additional reporting results, commit the selection and hashes. Use fresh simulated engineering workflows paired against a fresh non-speculative greedy reference. For each engine alternate the original R and the selected network on the identical requests in five pairs. Also run D4 as a comparator if a successor is selected. Preserve per-pair results, the median paired ratio and task-level intervals. Compare ordinary and short direct-answer requests separately, including stopped and capped replies. Test prefix reuse on fresh conversations. No reporting data or speed-prompt result goes back into tuning. Reference time variation above 5% calls for review and a fresh identical-control check before any subsequent performance judgment.

A future optional drafter must still pass exact comparison through 4,096 tokens, be practical in local VRAM, and show reproducible real throughput. Keep the current default unless an official judgment accepts its replacement. Source, plots, hashes and measurements can be published. Private model-derived exports require separate authorization.

## Verification on the newly accepted Windows engine

Windows 064 was accepted after this study began. Keep both original controls, CUDA 061 and ASM D029. Add an independent comparison on the 064 executable from the official run (source `d43c6dd`, executable SHA-256 `849253307d9dad68e83cd8c9f2e8bb1547a91a3ff9efb3dc3bb6b2dcd109443d`). Stage identical copies in the local lab. The reference is the bundled `again2` file. Verify fresh raw scores and greedy continuations against 063 before timing. Check the default and every selected drafter separately. No training data, model files or compiled programs enter the study branch.

Use the ordinary leader frozen in `selection-second.json`, if eligible, and the agent leader frozen in `agent-selection.json`. Compare each against the same default 064 in five fresh alternating rounds of all four original speed prompts. Use distinct rounds for each comparison so each candidate has a matched control. Report all 384 generated IDs checked per run, 380 timed tokens, median, peak and paired change. Call 318 reached only when the median exceeds 318 on these prompts. Require the same controls as the archived diagnostic and keep every attempt. Use these measurements only for reporting.

Add the 064 control and frozen agent comparison to independent evaluation as time permits, prioritizing the tool workload. Keep the original five-pair method. Do not count the two CUDA versions as independent task samples. If the tool leader differs from D4, include both. Report incomplete or unstable results separately. The 061 and D029 comparisons remain pinned throughout.

For the engineering comparisons, [replay every answer through the simulator](replay_check.py) after timing. The GPU runner always receives fixed prompts. Checking copied tool metadata would add no evidence. Instead, start each simulated world from its seed, decode each run's output IDs, reconstruct the calls, apply them to local objects, render the next prompt and compare the resulting states and full token histories. Report stopped and capped replies alike. This establishes equivalence with greedy generation. It does not establish that Dory solved every task.

## Independent training repeat

Training noise can obscure the effect of changing the tool mix. Repeat F4 and I4 with seed 5 as a matched pair on the same respective data, before opening any new reporting results. These repeats cannot enter the selection or displace the frozen leader. Change only the random seed. Keep the 24-update checks, final 10,000-update exports and identical live panels. Compare I5 with F5 on the same task positions as I4 and F4. A credible benefit from data variety should reduce passes on the multi-argument tasks on both seeds. Report any loss on the original tasks and ordinary prompts.

Break down changes by the location of the last emitted token in each verification pass. Each pass has exactly one such token, including when an accepted stop ends the request. Count the other positions in that pass as extra tokens. This partitions the exact total reduction in pass count across output phases and turns. It does not time individual phases or establish why the network learned them.

## Reporting the margin above 318

The four-prompt median for the selected I4 on 064 was 319.07, only 1.07 above the stated target. Check all 384 IDs on single-step 064, single-step D029, and the two clean executables with R and I4. Require the same output on all six before any additional timing. Keep the ASM reasoning comparison failed independently. If the original prompts agree, take one further five-pair block on CUDA 064, reversing which side runs first. Publish both blocks, their combined ten-run medians and the count above 318 even if the margin disappears. Take one five-pair block with the identical R and I4 files on ASM D029, identified as a research comparison. Neither ASM configuration in that comparison uses D029's stock `seven_all`. Leave all official verdicts alone.

Use the same pooled 380-token timing loop, with fresh processes, matching memory checks and the 5% control limit. Check the observed IDs against a digest of the single-step result on every timed run. Use no result from these four prompts to select a network, change training data or alter a verification policy.
