# Ideas backlog: Windows

"Expected" is arithmetic, not measurement: predict, then find out. The **Mac** column says what the same idea gave there, see [the Mac backlog](../docs/IDEAS.md).

Status: ⬜ open · 🟢 merged · 🔴 rejected · ⏸ needs the owner

## A. Overheads: new on this machine

| | Idea | Expected | Mac |
|---|---|---|---|
| 🟢 A1 | **One launch per pass.** The kernel works through the recorded list by itself. | 002: +11.8%, 1.9 ms less | 015: +7.4% for fewer waits |
| ⬜ A2 | **Fewer waits**: fuse small operations into their neighbours (norm, conv + GDP, the gate). | 1.2 µs each | open |
| 🟢 A4 | **Ask for everything before waiting.** Small operations read a little, wait, and read a little more. | 004: +8.5%. Norm and GDP hardly gained, for a reason still unknown | not needed: other threads fill the time |
| 🟢 A6 | **Share the rows evenly.** A warp took 4 whole rows, so the last round of every matrix was nearly empty. | 009: +14.1% (holdout decode x1.07) | not needed |
| ⬜ A5 | **A cheaper wait.** Some 480 waits of 1.2 µs are 5% of a pass. | Up to +3% | |
| ⬜ A3 | **Start the next pass before the last token is printed**, or keep the kernel running between passes. | Measured in 010: some 100 µs of 10,000 per pass. A flag that the CPU watches gained nothing | 015 |
| ⬜ A7 | **Split the big kernel** into a few, launched one behind the other, so that the compiler can fit each to its work. | 010 did it for the last steps: free, and it undid a 20% slowdown elsewhere | |

## B. Read less per token

| | Idea | Expected | Mac |
|---|---|---|---|
| 🟢 B1 | **Skip the zeros** in the MLP's second matrix, stored by column. | 008: +11.0%, the same on the holdout | 006: +13% |
| 🟢 B2 | **Guess the next words** by copying from the text, and check them in one pass. | 006: +28.2%, x1.13 in decode on the holdout | 010: +32% |
| 🟢 B3 | **Guess with a tiny network.** `windows/src/guesser.bin` is a copy of the one trained on the Mac. | 007: +22.0% (holdout decode x1.09) | 014 and 016: +12%, +7% |
| 🔴 B4 | **5-bit copy of the output head** with a proven limit. | 010: +3.0%, needed +3.2%. The gain is real, so pick the branch up again with something that checks more words per pass | 017: +5.9% |
| ⬜ B5 | **Fetch the inputs once per core** when skipping zeros, not once per warp. | Measured in 010: checking passes 1.4% cheaper, decode +0.6%. Too small alone | |
| 🔴 B6 | **4-bit head**, with the errors along 64 fixed directions stored. | Tried in 010: 7 times as many words left to check in chat, decode -1% | |

## C. Faster prompts

| | Idea | Expected | Mac |
|---|---|---|---|
| 🟢 C1 | **A real matrix-matrix kernel.** | 003, together with C2: +36.8%. Still 20% slower than llama.cpp | 005 and 013: +14%, +7.5% |
| 🟢 C2 | **Tensor cores**, with each input split in two 16-bit halves so that nothing is lost. | 003 | not available |
| 🟢 C4 | **Keep the warps of a core in step** in the large matrices, so that they keep sharing each read of the inputs. | 005: +3.7%, prefill x1.20 | not needed |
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
