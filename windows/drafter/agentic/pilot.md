# Pilot · full-context training traces

The first 12 training scenarios produced 51 complete assistant replies, 27 tool responses and 12 second questions. Each reply used the original conversation up to that point. The longest prompt and reply together had 2,048 tokens. All 12 primary actions used the intended returned reference. This flag says nothing about the quality of subsequent discussion.

The instrumented model emitted 7,800 tokens including the first token from each prompt. The single-step greedy version emitted exactly the same tokens and stops. The unmodified 061 program with the same frozen weights then regenerated all 12 tasks, matching tokens, stops, choices, arguments, tool responses and final state. Its decode rate was 240.0 tokens/s. The collector wrote teacher states and telemetry while decoding at 231.7. That difference is instrumentation cost.

## What needs work

| Group | Passes | Emitted tokens/pass | No accepted proposal |
| --- | ---: | ---: | ---: |
| Overall | 3,242 | 2.390 | 43.7% |
| Reasoning | 2,503 | 2.400 | 43.4% |
| Tool calls | 326 | 2.482 | 44.8% |
| Visible answer | 387 | 2.344 | 44.7% |
| Stop | 26 | 1.000 | 46.2% |

Groups refer to the first position needing a proposal. A pass can cross a boundary. The neural model missed 1,541 first proposals. Of those, 1,335 targets were already in the vocabulary. The broader data distribution matters more than just adding markers.

All 32,413 saved state rows had three finite, distinct, nonempty depth slices after packing. The retained input ID matched the verified history after every rollback. Supervision covers 7,749 first-proposal positions. Of those, 5,963 were reasoning, 795 tool calls, 940 visible answers and 51 stops. There were 7,294 covered targets with the original shortlist and 7,348 with four additional markers. The extra 54 came from 27 opening and 27 closing tool calls. The result markers occur in the input history only.

The old and expanded variants both completed 24 updates using only pilot turns and produced finite losses. The extended vocabulary exported 18,076 entries. Both the clean CUDA and D029 lab copies loaded that export and matched the frozen 061 output across 17 sequences spanning the last available token at context 4,096 (418 output tokens per engine). See [pilot diagnostics](pilot.json).

The pilot is part of training. Development and confirmation use different tool families and wording. No feedback from confirmation enters this decision.
