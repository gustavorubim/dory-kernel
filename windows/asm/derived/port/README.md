# Local CUDA transfer study, P001

## Prediction before coding

Use clean 055 sources at 1022f21 with seven_all in a disposable build. Do the two dominant assembly wins survive a rebuild through CUDA C++? Reproduce D003's eviction hint on dense decode and rough output weights, and D005's aligned 16-byte read of the value and residual in the four tile helpers. No other algorithm, host, model or policy changes. Check how many load sites survive in the linked SASS.

D003 and D005 scored 1.0277 and 1.01996 relative to their respective parents. If the two effects compound, 1.0277 × 1.01996 = 1.0482 against 055, about 307 decode and 2,180 prefill tokens/s at flat memory. The compiler could change instruction scheduling, register pressure and spill counts. This is a transfer test of that combined patch, with no attribution to either single change.

Use unmodified Windows quality, timing and score functions, 240 greedy checks, 3968+128 headroom, all 44,040,192 raw comparisons and five alternating pairs against frozen 055. Preflight and cool the card. Report every result separately. This study cannot issue an official Windows or assembly merge verdict and leaves both ledgers intact. No holdout data.

Sources include D002 attempt two, D003 and D005, plus the independent review supplied by Gustavo.
