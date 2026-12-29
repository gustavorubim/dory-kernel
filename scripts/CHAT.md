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
uv run scripts/chat_dory.py --loops 2 --ctx 4096 --max-new-tokens 256
```

**Mac (Apple Silicon)**

```bash
make -C mac
uv run scripts/chat_dory.py --loops 2 --ctx 4096 --max-new-tokens 128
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

The first status line prints as soon as the first generated token arrives,
even if the tokenizer has not yet rendered a complete character.

- **Prompt tokens:** actual token IDs sent to the engine, including chat
  framing and retained history.
- **TTFT:** wall-clock time from sending the JSON request to receiving its
  first token. This is a prefill-plus-first-token measurement, not a pure
  GPU prefill timer.
- **Effective prompt rate:** prompt tokens / TTFT. The engine does not expose
  a separate prefill-complete event.
- **Decode tok/s:** (all emitted tokens - 1) / elapsed time between first and
  last received token. Speculative bursts are included. A single output
  token has no separately measurable decode throughput.
- **Total latency:** time from request to the engine's done response.
  Initial model load is printed separately.
- **Generated vs before stop:** the engine emits the requested fixed number
  of tokens even after an EOS/chat delimiter. The client stops rendering at
  that delimiter but drains the remainder to keep the pipe synchronized;
  latency and decode rate count those actual generated tokens.

These are end-to-end client timings, not new benchmark ledger values.
Current engine generation is greedy. For each turn the engine resets and
prefills the entire retained transcript, rather than reusing session KV
state. It uses the same no-extra-BOS ChatML-style framing and thinking
prefix as the frozen benchmark, preserving previous visible assistant token
IDs (including reasoning tokens if produced). It is not a full implementation
of arbitrary Hugging Face Jinja templates or sampling controls. Oldest complete
user/assistant pairs are dropped if needed to reserve the full output budget.
A current message that is too large is rejected rather than silently clipped.

## Test without GPU

```bash
uv run --with "tokenizers>=0.22,<1" python -m unittest discover -s tests -p "test_chat_dory.py" -v
```

Tests use a synthetic tokenizer and a mock subprocess speaking the exact JSON
protocol. They check multi-turn framing, context budgeting, incremental
Unicode decoding, EOS draining, response errors, and the token/timing counters.
