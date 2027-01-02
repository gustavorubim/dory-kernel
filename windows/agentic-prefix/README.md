# Reusing a conversation prefix on Windows

## C16 feasibility experiment, 1 January 2027

This opt-in study reuses process-local state for consecutive chat requests on CUDA 061, CUDA 064 and ASM D029. It saves the state after complete prompt chunks. No answers are stored. The Windows judge measures independent prompts, so timings here are separate. The [launcher](../drafter/agentic/README.md) supports the bundled drafters and the local D4 and I4 files. The official builds, model, judge and greedy verification are unchanged.

## I4 on independent engineering conversations

Across 40 simulated conversations on each engine, all 141 follow-up requests reused a prefix. In five paired runs per engine, CUDA 064 took 18.41% less total time with the cache, CUDA 061 took 18.40% less and D029 took 18.63% less. Each reused 96,000 of 168,292 total prompt tokens. [The new measurements](https://github.com/gustavorubim/dory-kernel/tree/4abc2fb/windows/drafter/overnight) include all pairs and the exact checks. These measure inference time on a fixed request history. A real agent also waits for external tools.

## Checks with bundled drafters

On 1 January 2027 the integrated launcher passed [56 requests per engine](bundled-checks.json) with the original 061 and D029 weights. Each cached run reproduced all 664 output tokens from its cold control and reused 48,896 input tokens. The test includes reset, shorter and longer prompts, changed suffixes, ordinary generation between chats and boundaries through the 4,096-token limit. Maximum allocated cache storage was 832,634,880 bytes (794 MiB). The cache sits in one process. Send `{"op":"cache_reset"}` between unrelated conversations.

## Frozen D4 on reserved conversations

![Prompt time and time to first token for both engine builds](combined.png)

The [drafter study](https://github.com/gustavorubim/dory-kernel/tree/win/drafter-agentic/windows/drafter/agentic) chose D4 before this test. Both engines reused 62,464 of 141,143 input tokens (44.3%). Each of 40 conversations started cold. All 131 follow-up requests reused a prefix. In this workload the largest allocated cache was 444,071,936 bytes (424 MiB). Full-context capacity is higher.

CUDA 061 served the 171 cached D4 requests in 140.68 seconds and ASM D029 in 141.36 seconds. Mean time to first token was 189 and 194 ms respectively. Including local tool handling and resets, live elapsed time was 141.02 and 141.75 seconds. All 32,470 output tokens, stops, regenerated tool calls, observations and final states matched the same single-step greedy reference.

The plot compares request times inside the client, excluding external tool handling and cache resets. A cold replay resends the original prompt tokens, while the live cached path rebuilds and checks the same prompts after each tool result. Prompt processing uses the engine timer. The remainder includes generation, the final response and pipe overhead. The uncached data currently cover five runs per drafter and engine. The first ASM pair had timing drift. The cached measurements are single runs. Treat differences as preliminary.

[Aggregate data](combined.json) · [Chart and verification](combined.py). Run `python -B combined.py --collect` after the lab comparisons to check the local recordings against the frozen reference and collect the measurements. Use `python -B combined.py` to plot the saved aggregates. Each cached comparison ran `compare.py confirm-cache-ENGINE on --target ENGINE --weights D4 --source confirm-greedy --live` with ENGINE set to `cuda` or `asm`.

### Throughput including prompt time

For a comparison with the engines' [original weights](https://github.com/gustavorubim/dory-kernel/blob/win/drafter-agentic/windows/drafter/agentic/pairs/originals.json), divide all 32,470 output tokens by total request time. This includes the first token and the wait to read each prompt. The decode metric in the drafter study excludes each request's first choice and prefill time.

| Engine | Original drafter, cold | D4 with cache | Request time saved |
| --- | ---: | ---: | ---: |
| CUDA 061 | 169.9 tokens/s | 230.8 tokens/s | 26.4% |
| ASM D029 | 165.9 tokens/s | 229.7 tokens/s | 27.8% |

This combines two changes in a single comparison. Each endpoint is one run on the same generated conversations. The original weights used replayed requests. The cache variant rebuilt those requests live. Time in external tools is excluded. The chart above separates the effect of reusing a prefix with D4 fixed.

## First paired result

![Cold and cached agent task timings](first-pair.png)

The same 40 synthetic development tasks with 193 live requests took 192.50 seconds on 061 and 164.95 seconds with the prefix cache. All 40 tasks ran faster. Mean time to the first token fell from 322 to 180 ms. Generating tokens after that stayed at 253.1 versus 253.2 tokens/s. End-to-end speed was 1.167×, with a paired whole-task 95% bootstrap interval of 1.154× to 1.182×. This interval describes variation across these tasks. A single run in each condition cannot quantify run-to-run timing noise.

All 33,143 output tokens including initial tokens, stop positions, tool arguments, returned observations and final state matched. The same two capped replies are included. These numbers are for research weights R (again2), the ordinary 061 executable and a second build with cache enabled. Each conversation started cold. The following 153 requests reused 72,960 of 157,876 total input tokens.

Reading prompts took only 32.3% of the initial time here. Reusing 46.2% of input tokens implies a simple estimate of 1 / (1 − 0.323 × 0.462) = 1.175×. That explains the gap from the original 1.62× estimate based on longer conversations. Reuse cuts prompt time. The drafter still has to improve decode throughput separately.

[First paired results](first-pair.json) · [Chart and paired resampling](report.py)

The [D029 cache prototype](ASM.md) also passed the boundary tests with an unchanged GPU image.

## Reuse by turn

![Wait for a first token after a tool response and a new question](turns.png)

The first live development pair has 115 requests immediately following a tool result and 38 starting a later user question. During a tool loop, a larger fraction of the previous prompt usually survives. Here 58% was reusable after a tool response, compared with 30% after a new question. On a new question the [renderer](https://github.com/gustavorubim/dory-kernel/blob/ab745d2/windows/agentic/chat.py) drops reasoning from earlier turns. Keep this behavior intact. A mismatch in earlier context invalidates any later states even when the same words occur again.

Of 157,876 prompt tokens, 95,324 matched the previous prompt exactly from its start. The cache reused 72,960. The remaining 22,364 matched tokens include partial blocks and boundary guards. Including the previous generated reply in a hypothetical prefix comparison adds a further 17,010 token matches, all within tool loops. These numbers bound text overlap. They do not establish that states produced during speculative generation are safe to reuse in cold prefill. Any follow-up implementation would need proof of identical state, rollback, stop and next-token behavior before speed testing.

[Turn counts](turns.json) · [Replay analysis](turns.py). The first 40 requests have no earlier prompt in the same conversation. Run `python -B turns.py --collect` with the development recordings or `python -B turns.py` to draw the chart from the aggregates.

## Correctness

The first boundary test compared the original CUDA 061 executable built from 725ac13 with the experimental cache, both using frozen again2. All 664 output tokens across 56 requests matched. Predicted and observed reuse agreed for each request, totaling 48,896 prefix tokens. Fifteen pages occupied 832,634,880 bytes (794 MiB) at full context. The final GPU sample had 7,518 MiB free.

This covers the final 4,096th token, divergence immediately before and after a 256-token boundary, progressively shorter prefixes, unrelated prompts, a non-chat generation and an explicit reset. It establishes the behavior of this test set. Speed requires separate measurements.

Use `python -B build.py --build M R` after staging 061 controls in the agentic drafter lab. Then run `python -B compare.py edge-R test` in a fresh lab, followed by matched `control`, `off` and `on` comparisons. Use `--live` to regenerate the tools and outcomes from a dev recording. Chat mode accepts `--prefix_cache 1` on the prototype. Send `{"op":"cache_reset"}` before each independent conversation. This clears logical reuse eligibility. A separate process per user isolates the retained memory.

## Prediction before implementation

Prior agent traces spent about two thirds of the time on prompt processing. Suppose complete blocks cover 60% of the prompt work in a new conversation and saving state costs 2% of total time. Then 1 / (1 - 0.67 × 0.60 + 0.02) gives 1.62 times the end-to-end speed on those traces. New shorter tasks could gain considerably less. Expect little change to decode tokens per second.

Keep the exact chunk partition of cold prefill. Each reusable boundary must have a full 256-token chunk followed by more than eight tokens in both prompts. The next token after the boundary must also match because the drafter's notes use it. Preserve the recurrent state, convolution rings and both layers of notes. Earlier KV blocks stay in place. Invalidate suffixes immediately on divergence. Start cold for unrelated requests. Use explicit reset when changing users.

Compare clean outputs, exact stop positions and tool calls for multi-turn, same-length, divergent, shortened, alternating, one-token and full-context requests. Test the last token used in the notes and verify that the old state is discarded after non-chat operations. Record memory use and refuse to spill beyond dedicated VRAM. Measure full-task latency, time to first token and decode separately on the independent dev tasks from win/drafter-agentic. Keep the confirmation set sealed. Include cold requests and measure repeated matched runs.

## Additional comparison on Windows 064

The independent lab already has 061 and D029. Add an opt-in 064 build using the same boundary rule and state storage. Keep both earlier builds available. In [the first D4 comparison](../drafter/agentic/README.md), 62,464 of 141,143 prompt tokens were reusable and CUDA service time went from about 164 seconds to 140. A similar mix on 064 would save about 15% of service time. If prompt processing falls to one quarter of service time and 40% of that work is reusable, the saving before overhead is 10%. Predict 8–16% less total time, little change to decode rate and at most 795 MiB of additional device storage. Check exact resets, branches, stops and short prompt tails through the full 4,096 context before timing. Keep each conversation private to one process and reset between independent tasks.

Compare the selected drafter to itself on fresh engineering conversations with cache on and off, in alternating order. A control uses the unchanged executable. Report task-level intervals, prompt reuse, time to first token and complete service time. No deployment or official score follows from this study.

### 064 boundary results

[Both checks](064-checks.json) passed. The original 064 drafter and D4 each matched 664 output IDs over 56 requests with 48,896 reused prompt tokens. The largest cache allocation was 794 MiB. Use `python -B check_064.py` here to check the pinned sources, original weight hashes and recorded results. Add `--local` on the study machine to verify the recorded files and exercise weight recovery without local training exports. This checks saved evidence. To run the boundary cases again after preparing both launcher variants, use a new output name with `python -B compare.py my-064-edges test --target cuda064 --weights R`.
