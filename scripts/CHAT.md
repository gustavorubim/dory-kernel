# Local Dory terminal chat

Use this client to ask your own questions, not to run the experiment judge.
It runs the repository's already-built, local engine, with a local tokenizer.
No listening socket, API key, model download, or remote inference is involved.
Do not run it during timing experiments on the same GPU.

## Build and run

The existing setup instructions in [the project spec](../SPEC.md) describe
downloading weights and building. From the repository root, after setup:

**Windows (RTX 4070)**

```powershell
.\windows\build.cmd
uv run scripts/chat_dory.py --loops 2 --ctx 4096
```

**Mac (Apple Silicon)**

```bash
make -C mac
uv run scripts/chat_dory.py --loops 2 --ctx 4096
```

Use `--engine PATH` and `--model PATH` to select another local build or
model directory. Defaults are `windows/build/dory.exe` or `mac/build/dory`,
and `models/Dory2.0-4B-NVFP4`. The model directory must include its original
`tokenizer.json`. The client uses Python 3.11+ and `tokenizers>=0.22,<1`;
the first `uv run` may download the Python dependency. Alternatively install
that dependency in a local virtual environment and run
`python scripts/chat_dory.py`.

Type a question after `You>`, then continue with follow-ups. `/reset`
clears history, `/quit` exits, and Ctrl+C closes the engine. For one question:

```bash
uv run scripts/chat_dory.py --prompt "Explain why the sky is blue." --max-new-tokens 256
```

## What the statistics mean

A rebuilt engine advertises chat_v1; its engine prefill line prints before
first-token selection, and TTFT prints once the first token arrives. Older
engines continue to work with TTFT only.

- **Prompt tokens:** actual token IDs sent to the engine, including chat
  framing and retained history.
- **TTFT:** wall-clock time from sending the JSON request to receiving its
  first token. This is a prefill-plus-first-token measurement, not a pure
  GPU prefill timer.
- **Engine prefill:** for a rebuilt engine, host monotonic wall time from model
  reset through completion of final-prompt logits on GPU, excluding CPU
  first-token selection. Includes transfer, scheduling and reset, not just
  GPU kernel time. Rate = prompt tokens / engine prefill seconds.
- **Effective prompt rate:** prompt tokens / TTFT, including first-token selection
  and transport.
- **Decode tok/s:** (all emitted tokens - 1) / elapsed time between first and
  last received token. Speculative bursts are included. A single output
  token has no separately measurable decode throughput.
- **Total latency:** time from request to the engine's done response.
  Initial model load is printed separately.
- **Generated vs before stop:** the rebuilt engine stops as soon as the first
  confirmed EOS/chat delimiter is emitted, including in speculative batches.
  The delimiter itself counts as one generated token, not visible output.
  Old builds still emit their full fixed quota; the client drains their tail.
  Latency and decode rate count the actual emitted tokens.

These are end-to-end client timings, not new benchmark ledger values.
Current engine generation is greedy. For each turn the engine resets and
prefills the entire retained transcript, rather than reusing session KV
state. It uses the same no-extra-BOS ChatML-style framing and thinking
prefix as the frozen benchmark, preserving previous visible assistant token
IDs (including reasoning tokens if produced). It is not a full implementation
of arbitrary Hugging Face Jinja templates or sampling controls. For an explicit cap, oldest complete user/assistant pairs are dropped if
needed to reserve the output budget. In auto mode, retain complete recent
turns while leaving room for at least one output token. The client reports
any dropped turns.
A current message that is too large is rejected rather than silently clipped.
With a rebuilt engine, omitting `--max-new-tokens` (or using `auto` or `0`)
means generate until EOS or all remaining context has been used. It does
not mean an unlimited context: generation stops and reports the context
limit, rather than silently sliding the context during a response. Optional
explicit caps (e.g. `256` or `512` with `--ctx 4096`) still work. The output
budget plus prompt including delimiters must fit in context; one million
output tokens cannot fit into 4,096. Legacy builds require an explicit cap
because their fixed-count protocol cannot stop on EOS. Judges remain on the
original fixed-count generate protocol without the `--chat 1` opt-in.

## Test without GPU

```bash
uv run --with "tokenizers>=0.22,<1" python -m unittest discover -s tests -p "test_chat_dory.py" -v
```

Tests use a synthetic tokenizer and a mock subprocess speaking the exact JSON
protocol. They check multi-turn framing, context budgeting, incremental
Unicode decoding, EOS draining, response errors, and the token/timing counters.
