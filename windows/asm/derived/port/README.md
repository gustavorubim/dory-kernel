# Local CUDA transfer study, P001

## Prediction before coding

Use clean 055 sources at 1022f21 with seven_all in a disposable build. Do the two dominant assembly wins survive a rebuild through CUDA C++? Reproduce D003's eviction hint on dense decode and rough output weights, and D005's aligned 16-byte read of the value and residual in the four tile helpers. No other algorithm, host, model or policy changes. Check how many load sites survive in the linked SASS.

D003 and D005 scored 1.0277 and 1.01996 relative to their respective parents. If the two effects compound, 1.0277 × 1.01996 = 1.0482 against 055, about 307 decode and 2,180 prefill tokens/s at flat memory. The compiler could change instruction scheduling, register pressure and spill counts. This is a transfer test of that combined patch, with no attribution to either single change.

Use unmodified Windows quality, timing and score functions, 240 greedy checks, 3968+128 headroom, all 44,040,192 raw comparisons and five alternating pairs against frozen 055. Preflight and cool the card. Report every result separately. This study cannot issue an official Windows or assembly merge verdict and leaves both ledgers intact. No holdout data.

Sources include D002 attempt two, D003 and D005, plus the independent review supplied by Gustavo.

## P001 measurement

Measured at f448016. [All five pairs](result.json) favored the port, at ratios of 1.02700, 1.02933, 1.03176, 1.03241 and 1.03161. Median score ratio 1.031610, weighted score 6.67754. The official Windows noise floor was 3.15795%. A margin of 0.003 percentage points here does not establish that another judge would pass it.

| Median | 055 | Port |
|---|---:|---:|
| Decode tokens/s | 298.503 | 306.544 |
| Prefill tokens/s | 2011.285 | 2046.724 |
| Counted GB | 2.867995 | 2.868036 |

All 44,040,192 raw scores were bitwise equal, including the 208 wide cases by position. All 240+128 greedy tokens matched. Mean KL was 8.247e-8, top-1 100%, gap zero, and minimum free memory was 8,008 MiB.

The linked SASS had all 174 bypass sites. In the prompt body, 64 new LD.E.128 loads replaced 128 LD.E.64 loads. However local stores and loads went from 1 and 3 in 055 to 4 and 6. The explicit inline load and its memory clobber may inhibit instruction motion. Decode gained 2.69% while prefill gained just 1.76%, well short of 8.18% in the original D005.

## Second transfer prediction before coding

Keep the same D003 patch. Test a pure C++ expression for D005, declaring the existing 16-byte Halves record aligned with alignas(16) at its existing location. If necessary use a single uint4 field and typed access to preserve four words. Allow CUDA to place the load freely and inspect whether it emitted a single instruction before any timing. Restoring half of the missing prompt gain would give 1.02694 × (1.01762 + (1.0818 − 1.01762) / 2)^0.25 = 1.0395 versus 055. Same inputs, acceptance checks and frozen opponent. No impact on official records.

## P002 measurement and recommendation

Measured at 5da29a7. [Five paired ratios](result-P002.json) of 1.04554, 1.04582, 1.04400, 1.04737 and 1.05002 gave a median of 1.045818. Score 6.76806. Prefer [the aligned CUDA patch](D003-aligned.patch) for the next Windows judge trial. Run it through its own worktree and judge before any Windows merge.

| Median | 055 | Aligned port |
|---|---:|---:|
| Decode tokens/s | 298.130 | 306.309 |
| Prefill tokens/s | 2005.921 | 2166.515 |
| Counted GB | 2.867966 | 2.867970 |

All 44,040,192 raw scores and 240+128 greedy tokens matched, with top-1 100%, KL 8.247e-8 and zero token gap. Free memory stayed at or above 8,008 MiB. The compiler produced the same 174 bypass sites and 64 additional wide reads, with 3 local stores and 5 local loads in the prompt body. Prefill improved 8.01%. The earlier patch manually forced the same width but restricted scheduling and only gained 1.76% in prefill. Instruction counts alone failed to predict the size of that gap.

For reproduction, use the port-055 worktree, the configured local 055 lab and the cached Python interpreter. Run `python -B derived/port/study.py P002 --inspect` from windows/asm to build a scratch copy, check resources and inspect the compiled loads without using the GPU. The original one-time timed run used the same command without --inspect. Existing records cannot be overwritten. The patch paths are relative to windows and target exactly 1022f21. None of the model, host, official ledger or primary Windows sources was changed.
