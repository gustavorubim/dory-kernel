# Dory for Windows in assembly

## 1. A second performance climb

Build a complete optional assembly engine. Learn which specific x86-64 and GPU instruction choices change end-to-end performance on this RTX 4070. Keep Windows 055 with seven_all as a frozen external comparison. A faster assembly engine can advance on its own hill even while 055 remains faster. No assembly result replaces the Windows engine on main.

There are three distinct comparisons.

| Question | Denominator | Decision |
|---|---|---|
| Is this change worth keeping? | Current qualified assembly best, freshly rebuilt | Only this duel can promote an experiment |
| How far have we climbed? | First complete qualified assembly engine A000 | Show cumulative progress from 1.000× |
| How close are we to 055? | Frozen 1022f21 with the deployed seven_all weights | Show the gap and paired uncertainty independently |

Also report the absolute Windows score against the corrected llama.cpp row for context. Use identical workload, units and scoring throughout. For metrics x and reference y, compute

    S(x,y) = decode(x)/decode(y) × (prefill(x)/prefill(y))^0.25 × (memory(y)/memory(x))^0.5

A000 must first pass feature, exactness, provenance and operating headroom checks. Freeze the full source revision, builds, inputs, configuration, tool versions and measurements. Its initial comparison to 055 is informative even if individual metrics lag by more than 10%. Enforce the 10% component gate on every subsequent assembly candidate versus the current assembly best. Never use slower reference code or a deliberately disabled feature to inflate the starting gain.

## 2. What qualifies

All engine code must be authored in x86-64 MASM and PTX, from program entry through model reading, packing, precomputation, policy and I/O to every kernel. Use ml64, link without default libraries and ptxas for sm_89. NVIDIA generates SASS. Verify imports, build inputs and module contents. OS services, the NVIDIA Driver API, readable assembly macros and the original weights are permitted. Test-only bridges must be named, separate and ineligible. No runtime C, C++, Python, framework, compiler-translated engine, dispatched control executable, generated CUDA source, cached answers, or prompt-specific behavior.

Match the frozen [model](../../docs/MODEL.md) and [Windows protocol](../SPEC.md) at K=2 with per-loop state. Preserve the current CLI and JSON-line contracts including token streaming, fixed-count generation ignoring EOS, chat_v1 prefill and confirmed stops, logits, traces and DORY_PROFILE. Preserve dense and sparse packed matrices, split-input tensor prefill, on-demand KV pages, grouped execution, exact output rescoring with bounded shortlist and full fallback, three hidden taps and the trained seven_all model. Use its 12-bin calibration, 3+4 extension at 0.55 with room, incremental prices, 3/2 suffix copying and one surviving drafter row. Verify every proposed token. Rewind rejected writes and replay accepted GDP inputs.

Test each width 1–8, accepted counts 0–7, the next pass after rejection, 16-slot convolution wrap, 508-token recall, 520-slot note wrap, 256-token KV and chunk boundaries, short tails, 3968+128 and 4095+1, resets and chat stops. Inspect the first diverging layer, state and logits. Check greedy output against a sequential exact path and the frozen control. Require zero wrong acceptances. Keep the Windows golden gates without modification. Retain full context, modest VRAM, measured shared and dedicated storage and desktop headroom.

## 3. Noise and operation

Use a single GPU job. Quiet-board preflight, cooldown below 60 °C and unchanged fresh-process timing are mandatory. Preflight rejects utilization over 15%. Stop before an unsafe allocation or launch. Preserve a comfortable margin below the two-second Windows watchdog, verify occupancy and never rely on a nonresident block arriving at a barrier. Leave the owner's programs and settings alone. Offline only.

The uncertainty check compares an identical binary against itself in five fresh alternating pairs, using max absolute deviation from 1. Any batch above 5% suspends timing decisions and triggers a recorded review. Preserve every pair and the reason. The owner authorized continuing implementation and correctness during this pause on 31 December 2026. Resume performance judging only after a fresh clean control passes. Record a separate A000 self-duel before the first optimization. Keep the previous measurements. Do not pool batches to hide a bad pair, retry a candidate until lucky, overwrite the original noise, or change the 3.158% Windows floor.

## 4. Owner checkpoint

Present the first qualified A000 commit with the same-workload benchmark, exact control identity, feature tests, measurements and provenance for owner review and merge. A subroutine test or a mixed build is ineligible. Keep both engines independently runnable. The owner's 09:54 Eastern direction on 31 December authorizes continuing the isolated climb until 18:00. Freeze A000 and its measurements before A001, and reserve integration into main for the owner.

## 5. Experiments

Follow [the local rules](RULES.md). One idea, prediction with arithmetic before code, up to three committed attempts and independent append-only records. Use the fixed Windows speed prompts and five alternating paired rounds against the current assembly best. Measure time to first output, remaining 95 tokens and external peak memory using the trusted judge functions. No tuning with holdout or trainer reporting data. Keep code variants, rejected results and tests reproducible. Use both representative development prompts and the full context to explain speed changes.

Require the original gates and the larger of 2%, Windows noise and the frozen assembly noise, with at least four wins. The simplification rule requires a net code reduction and median ratio at least 0.995. Promote only an exact judged commit on the assembly line. The chart shows accepted and rejected points, A000 progress, the 055 reference and absolute score. Keep per-round metrics, quality, launch geometry, registers, spills, bytes, memory and commit identifiers. A microbenchmark can explain a result. Only the assembly duel makes the decision.

After each experiment report predicted and observed effect, decode, prefill, memory, score, wins, verdict, gap to 055 and one lesson. At ten experiments, eight consecutive rejections or other repository stop conditions, freeze results and review. Include the chart, best score, three lessons, holdout and next idea.
