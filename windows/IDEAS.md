# Ideas backlog: Windows

"Expected" is arithmetic, not measurement: predict, then find out. The **Mac** column says what the same idea gave there, see [the Mac backlog](../docs/IDEAS.md).

Status: ⬜ open · 🟢 merged · 🔴 rejected · ⏸ needs the owner

## A. Overheads: new on this machine

| | Idea | Expected | Mac |
|---|---|---|---|
| 🟢 A1 | **One launch per pass.** The kernel works through the recorded list by itself. | 002: +11.8%, 1.9 ms less | 015: +7.4% for fewer waits |
| ⬜ A2 | **Fewer waits**: fuse small operations into their neighbours (norm, conv + GDP, the gate). | 1.2 µs each | open |
| 🟢 A4 | **Ask for everything before waiting.** Small operations read a little, wait, and read a little more. | 004: +8.5%. Norm and GDP hardly gained, for a reason still unknown | not needed: other threads fill the time |
| ⬜ A5 | **A cheaper wait.** Some 480 waits of 1.2 µs are 5% of a pass. | Up to +3% | |
| ⬜ A3 | **Start the next pass before the last token is printed**, or keep the kernel running between passes. | Launch and return, some 20 to 50 µs per pass | 015 |

## B. Read less per token

| | Idea | Expected | Mac |
|---|---|---|---|
| ⬜ B1 | **Skip the zeros** in the MLP's second matrix, stored by column. | 88% of its inputs are zero; it is 0.7 of 3.69 GB | 006: +13% |
| ⬜ B2 | **Guess the next words** by copying from the text, and check them in one pass. | About x1.3 on the benchmark, x1.1 on other text | 010: +32% |
| ⬜ B3 | **Guess with the tiny network** in `mac/src/guesser.bin`. It was trained on this model's answers, so its numbers hold here. | x1.2 on top of B2 | 014 and 016: +12%, +7% |
| ⬜ B4 | **5-bit copy of the output head** with a proven limit. | -150 MB per token and on the card | 017: +5.9% |

## C. Faster prompts

| | Idea | Expected | Mac |
|---|---|---|---|
| 🟢 C1 | **A real matrix-matrix kernel.** | 003, together with C2: +36.8%. Still 20% slower than llama.cpp | 005 and 013: +14%, +7.5% |
| 🟢 C2 | **Tensor cores**, with each input split in two 16-bit halves so that nothing is lost. | 003 | not available |
| ⬜ C4 | **Keep the warps of a core in step** in the large matrices, so that they keep sharing each read of the inputs. | Those matrices are 40% of a prompt and vary by 45%: up to x1.15 in prefill | not needed |
| ⬜ C3 | **Attention for many tokens** that reads each key once for several of them. | Depends on the profile | 008: +6.3% |

## D. Less memory

| | Idea | Expected | Mac |
|---|---|---|---|
| ⬜ D1 | **Smaller work buffers.** The sizes for 256 tokens at once take about 60 MB. | +1% | open |
| ⬜ D2 | **Grow the KV cache** instead of reserving 4,096 tokens. | About -110 MB of 3,360: +1.7% | open |

## E. Other ways to drive the GPU

| | Idea | Expected |
|---|---|---|
| ⬜ E1 | **Vulkan**: like Direct3D 12, but with access to tensor cores. Needs a shader compiler, so ask first. | Must beat 446 GB/s and 1.2 µs |
| ⬜ E2 | **Hand-written PTX** for the hottest loop, where the compiler does badly. | Look at its output first |

## Lossy: needs the owner's approval

⏸ Everything in section E of the Mac backlog.
