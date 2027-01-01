# Agent training shard

The frozen R model generated 768 synthetic conversations across 24 training families in 5 consecutive runs. Each family received 32 scenarios. The collector stored new assistant continuations and the preceding rows needed for the drafter. The teacher always read the full rendered conversation. None of the prompts or labels came from benchmark or reporting tasks.

| Stage | Result |
| --- | ---: |
| Requests | 3,402 |
| Complete usable assistant replies | 3,307 |
| Replies skipped due to truncation or length | 95 |
| Tasks with at least one retained reply | 732 |
| Usable replies after tool observations | 1,908 |
| Usable replies to a subsequent user turn | 667 |
| Longest retained prompt plus output | 2,719 |
| Packed teacher rows | 2,132,413 |
| First proposal positions | 529,537 |
| Original shortlist coverage | 501,747 |
| With tool markers | 505,627 |

The collector checked the input IDs of every retained row after speculative rollback. `shard.py --audit` checked all rows, all turn boundaries, the supervision mask and the stop token. It excludes the prompt, previous answers, tool observations and the first teacher-generated token from the first proposal targets. There were 394,619 reasoning positions, 74,246 answer positions, 57,365 tool-call positions and 3,307 stops. The extra 3,880 covered targets split equally between the call start and end delimiters.

Use four references to this shard alongside the nine original sources. This gives 2,118,148 of 10,538,171 possible first proposals before vocabulary masking (20.10%). Repeated examples are not independent evidence. The trainer separately logs the share of sampled, masked positions and normalized loss weight. The effective mass can differ because updates normalize by the targets in a batch.

Use `play.py NAME --start START --count COUNT --capture` for pilot (0,12), train01 (12,228), train02 (240,240), train03 (480,240) and train04 (720,48). Then use `shard.py turns pilot train01 train02 train03 train04 --audit`. The SHA-256 values of the resulting files are below. Keep large data, model files and raw traces in the excluded local lab.

- `turns.tokens` · `ab21f4d34a15a3f937fc03bb0b3f8d1d945e05663082c1a21c075c99c80d547d`
- `turns.states4` · `b9dd2e9da541e3ba0740754432e32340388ab97af9c6215a4782aaf19545021e`
