# Windows drafter research, 1–2 January 2027

The aim is to reduce verification passes without changing a single output token. Compare general and tool workloads separately. Keep the original Windows and ASM judges, defaults, records and official controls intact. The earlier [D4 study](../agentic/README.md) stopped selecting networks before confirmation. Its reserved tasks, transfer tasks and ordinary confirmation remain closed to selection here.

## E · Additional ordinary training data

The two previous additions of 8–9% more ordinary data gave estimated gains of 0.6% and 0.9% on the same 458 calibration windows. A4 with a restart and no fresh data barely changed live throughput. Continue from the same full-precision `again2` network with a fresh set of previously unused questions from the existing local training collections. Use only in-memory or local material. Screen for duplicates and exclude overlap with exam, benchmark and study questions before the teacher answers. Do not weaken source quality filters to reach a quota.

Aim for 2,800–5,000 genuinely new prompts, about 0.8 to 1.4 million targets. At roughly +0.08% speed per 1% extra data, predict +0.7 to +1.2% on the ordinary development estimates. If the local collections are depleted, record the available count and adjust the prediction in proportion before training. Use a clean continuation control, matching the 10,000 updates, 512-wide network, 2 layers, 8 heads, seed 4, TV 0.8, no input dropout, 0.0005 initial rate, cosine and the final checkpoint. Check calibration replay and fresh generation. This idea changes training data alone.

### E data selection

[The selector](fresh.py) follows the local capacity study's OASST2, Dolly and GSM8K training filters. It excludes exact previous prompt IDs, repeated normalized questions within the candidate input, and 12-token question matches against the exam, ordinary study questions, Windows benchmark and held training windows. The selection used the original task shares where possible, then filled shortfalls up to twice each group's quota. No unused English opening questions or instruction-with-passage items remained under those filters. [4,800 questions](fresh.json) were selected from 25,536 available, with 1,600 instructions, 1,114 math questions, 1,282 English follow-ups, 485 non-English starters and 319 non-English follow-ups.

Use `python -B fresh.py` to count and `--save` once to write the local prompt IDs. Use `python -B collect.py --generate` with the pinned local batched teacher. It checks every prompt against the selection and validates row alignment and the packed file size. The two previous 2,806-question collections averaged roughly 240 generated tokens per prompt. At 4,800 prompts that gives 1.15 million generated tokens, about 13.7% of the current target count. Predict an ordinary throughput gain near 1.1% before checking coverage.

## Architecture and selection

The development audit found that most passes missing the first guess already have the right token available in the neural shortlist. Changing the vocabulary or copy rule alone has limited potential. Compare a change to the way later predictions use the first prediction with an equal-data training control. Record its exact design and arithmetic before implementation. Also test more varied simulated tool protocols on training-only families if time permits.

For each new checkpoint, collect development-only estimates and actual passes before selecting a candidate. Distinguish accepted guesses per pass from emitted tokens. Preserve stops, rollback and replay. Freeze a candidate before any new independent reporting. Keep the same score and gates for default Windows promotion. A proposal, fast development run or old rejected branch cannot replace a merge verdict.

Use the machine serially, with a clean preflight, cool starts and dedicated VRAM headroom. Stop launching work in time to finish integration, validation, plots, the owner report and GitHub checks before 08:00 Eastern on 2 January 2027. No base model, raw data or training checkpoints belong in these records.
