# Reusing a conversation prefix on Windows

## C16 feasibility experiment, 1 January 2027

This is a separate agent workload study on 061. The Windows judge sends independent prompts and cannot score this effect. No change to the judge, accepted executable, model, drafter, greedy verification or main. Compare the same weights in both arms. Keep the cache opt-in, process-local and valid only for consecutive chat requests. Cache model state only. Never cache answers.

## Correctness

The first boundary test compared the original CUDA 061 executable built from 725ac13 with the experimental cache, both using frozen again2. All 664 output tokens across 56 requests matched. Predicted and observed reuse agreed for each request, totaling 48,896 prefix tokens. Fifteen pages occupied 832,634,880 bytes (794 MiB) at full context. The final GPU sample had 7,518 MiB free.

This covers the final 4,096th token, divergence immediately before and after a 256-token boundary, progressively shorter prefixes, unrelated prompts, a non-chat generation and an explicit reset. It establishes the behavior of this test set. Speed requires separate measurements.

Use `python -B build.py --build M R` after staging 061 controls in the agentic drafter lab. Then run `python -B compare.py edge-R test` in a fresh lab, followed by matched `control`, `off` and `on` comparisons. Use `--live` to regenerate the tools and outcomes from a dev recording. Chat mode accepts `--prefix_cache 1` on the prototype. Send `{"op":"cache_reset"}` before each independent conversation. This clears logical reuse eligibility. A separate process per user isolates the retained memory.

## Prediction before implementation

Prior agent traces spent about two thirds of the time on prompt processing. Suppose complete blocks cover 60% of the prompt work in a new conversation and saving state costs 2% of total time. Then 1 / (1 - 0.67 × 0.60 + 0.02) gives 1.62 times the end-to-end speed on those traces. New shorter tasks could gain considerably less. Expect little change to decode tokens per second.

Keep the exact chunk partition of cold prefill. Each reusable boundary must have a full 256-token chunk followed by more than eight tokens in both prompts. The next token after the boundary must also match because the drafter's notes use it. Preserve the recurrent state, convolution rings and both layers of notes. Earlier KV blocks stay in place. Invalidate suffixes immediately on divergence. Start cold for unrelated requests. Use explicit reset when changing users.

Compare clean outputs, exact stop positions and tool calls for multi-turn, same-length, divergent, shortened, alternating, one-token and full-context requests. Test the last token used in the notes and verify that the old state is discarded after non-chat operations. Record memory use and refuse to spill beyond dedicated VRAM. Measure full-task latency, time to first token and decode separately on the independent dev tasks from win/drafter-agentic. Keep the confirmation set sealed. Include cold requests and measure repeated matched runs.
