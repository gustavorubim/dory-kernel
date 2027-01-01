# Port of 061 to the assembly engine: fill the last round when reading a prompt

31 December 2026. Not a judged D-experiment and not merged: a proposal for the assembly climb, measured with `windows/bench`'s own functions but without a ledger row.

## What changed

The C++ climb's [061](../../../experiments/061-last-round.md) lets several warps share the last matrix jobs of a prompt by cutting their columns. A second step, not judged in C++ yet, asks for whole 128-byte lines of weights ahead, because by row a step reads only 32 or 64 bytes of each row and memory is faster with whole lines.

- The four `tile_*` functions are compiled from that C++ source (`port-061.py` does it). They replace the four of D029. The C++ source already has D010, D023, D024 and D025. It lacks D014 and D021, which shortened the FP8 tiles and brought +0.2% prefill each, below noise. They could go back in on top.
- `body_prompt` calls the new names. Nothing else in it changed.
- The new functions add up in the prompt kernel's shared memory, so its declaration moved from `body_prompt` to `header`.

All other kernels are D029's.

## Result

The judge's quality test and five paired rounds against D029. The candidate also has the newer drafter `more_text`, which alone is worth +0.07% on these questions.

| Median | D029 | Port |
|---|---:|---:|
| Decode tokens/s | 311.6 | 311.3 |
| Prefill tokens/s | 2,276.5 | **2,414.1 (+6.0%)** |
| Memory GB | 2.8679 | 2.8679 |
| Score | 6.971 | **7.066** |

Paired score **+1.4%**, 5 of 5 rounds. Mean KL 8.0e-8, top-1 100%, token gap 0.

**Reversed order**, the port first and D029 second, as the assembly climb asks for small gains: the port wins 5 of 5 again, in the middle by 1.4% (prefill 2,431.8 against 2,289.8, decode 312.1 against 312.3).

Milliseconds per prompt, median of three:

| Tokens | 12 | 24 | 40 | 64 | 80 | 96 | 128 | 256 | 512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D029 | 32.2 | 33.0 | 35.6 | 37.4 | 47.3 | 48.9 | 58.4 | 98.6 | 197.5 |
| With 061's cuts | 27.5 | 27.3 | 32.5 | 34.2 | 45.2 | 46.7 | 54.0 | 97.5 | 195.0 |
| **And whole lines ahead** | **24.1** | **23.3** | **31.3** | **33.3** | **41.8** | **43.2** | **53.1** | **96.9** | **193.8** |

## What it says

- An idea from the C++ engine carries over one to one, because both run the same algorithm. Short prompts gain most: they are nearly all "last round".
- 1.4% is below the Windows judge's 3.16%, but the assembly climb accepts 1% with a confirmation in reversed order. Its own judge has to decide.
