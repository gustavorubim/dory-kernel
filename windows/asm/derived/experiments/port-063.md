# Port of 063 to the assembly engine: column ranges for brief prompts, and the drafter `again2`

31 December 2026. It builds on [port-061](port-061.md). Like that one it is a proposal, measured with `windows/bench`'s own functions but without a ledger row.

## What changed

- The four `tile_*` functions now come from the C++ climb's 063 (branch `win/063-column-ranges`). `port-063.py` makes them from its source.
- **The host program** needs `port-063-host.patch` on top of 055's `dory.cpp`: a second list of steps for prompts of up to 64 tokens. Without it, the new functions work as in port-061, bit for bit the same as C++ 061 on twelve short prompts.
- **The drafter** is `again2`, which is `windows/src/guesser.bin` on `win/063-column-ranges`.

The patch and the drafter are not applied on this branch, because `export.py` takes both from Git at 1022f21.

## Result against D029

| Median | D029 | Port |
|---|---:|---:|
| Decode tokens/s | 312.1 | **317.7 (+1.8%)** |
| Prefill tokens/s | 2,287.0 | **2,438.0 (+6.6%)** |
| Score | 6.98 | **7.230** |

Paired score **+3.5%**, 5 of 5 rounds. Mean KL 8.0e-8, top-1 100%, token gap 0. All pairs are in [port-063.json](port-063.json).

On 48 varied questions it writes 262.7 (invented) and 274.7 (real people) tokens per second, with the same texts as C++ 061. D029 got 249.3 and 259.5 in an earlier run.

The assembly climb's own judge has to decide.
