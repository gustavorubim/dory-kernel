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
| 🔴 A8 | **Ask for the next weights before waiting.** Memory has nothing to do for about 17% of a pass, while the cores wait or do small steps. | 016: 1 word 1.6% faster, 4 words 3% slower. The small steps wait for memory themselves, and the requests stand in their way | |
| ⬜ A9 | **Faster small steps when writing:** GDP reads 4 numbers at a time, every core does its own norm so that nobody waits for it, and the two adapter matrices in one go. | Decode up to x1.04 | |
| ⬜ A10 | **A shorter gap between passes.** The CPU prints words while the next pass runs since 017. What is left of about 11.5 ms: launching 0.045 ms and choosing the exact words 0.049 ms. That is not arithmetic: vector instructions changed nothing. The rows of the output head come from a file in memory, and the CPU waits for them. It could load the rows of the likely words while the card works. | Up to +0.4% | |
| 🟢 A11 | **Fetch the description of the next operation early.** | 017: +1.9% alone. Taking it out of 019 costs 1.6% | |
| 🔴 A12 | **Read the weights in another order**, so that memory opens fewer rows. | Five orders in a small test, all 447 to 463 GB/s of the 504 on paper. Nothing to gain | |
| 🟢 A13 | **A smaller program.** The kernel for 4 words went from 158 to 137 KB. | 017: almost nothing on top of A14 | |
| 🟢 A14 | **Add up many sums at once.** 16 sums over 32 lanes take 80 exchanges one by one, or 16 if each lane passes on the half that it won't get. | 017: most of its +3.9% | |
| 🔴 A16 | **Warps take pieces when they are free.** Every large matrix loses about 15,000 cycles, whatever its size. A warp has a fixed list of about 12 pieces, and memory answers some warps later than others, so a core waits for its slowest warp. | Tried: decode -8%, every matrix slower. Asking for the next weights while calculating was as bad, -9% | |
| 🔴 A17 | **24 warps per core instead of 16** for four words, so that the small matrices divide evenly. | Tried: every operation got slower, the pass by 5%. Fewer registers per warp, and memory was already asked for more than it can deliver | |
| 🔴 A15 | **No separate norm:** the adapter's first matrix normalizes its own input. | Tried: right, but 4.4% slower. It doubled the size of the program | |
| 🟢 A18 | **Unpack a weight in one line, and scale it once** instead of scaling every sum. 13% fewer instructions. | 019: +1.7%, and shorter code | |
| 🟢 A19 | **Divide a group of matrices among the cores as one list**, by bytes and arithmetic. Before, every core worked through all six matrices in front of the recurrent step. | 020: decode +0.6% on top of B5. Merged in 021 | |
| ⬜ A20 | **Read each note of the attention once when writing.** Every query head and every word of the pass reads the keys and values again, although three heads share them. In a prompt we already read them once (C3). | Measured on 30 December after 250 to 8,000 words (`drafter/engine/long_context.py`): a pass gets 0.51 ms longer per 1,000 words, while the memory needs 0.07 and llama.cpp takes 0.07. About -0.4 ms of 9.9 after 1,000 words, -3.4 of 13.5 after 8,000 | |

## B. Read less per token

| | Idea | Expected | Mac |
|---|---|---|---|
| 🟢 B1 | **Skip the zeros** in the MLP's second matrix, stored by column. | 008: +11.0%, the same on the holdout | 006: +13% |
| 🟢 B2 | **Guess the next words** by copying from the text, and check them in one pass. | 006: +28.2%, x1.13 in decode on the holdout | 010: +32% |
| 🟢 B3 | **Guess with a tiny network.** `windows/src/guesser.bin` is a copy of the one trained on the Mac. | 007: +22.0% (holdout decode x1.09) | 014 and 016: +12%, +7% |
| 🟢 B4 | **5-bit copy of the output head** with a proven limit. | 010: +3.0%, rejected by 0.2%. 012, together with D2: +7.4% | 017: +5.9% |
| 🟢 B5 | **Fetch the inputs once per core** when skipping zeros, not once per warp. | 020: decode +2.1% in the lab. Merged in 021 |  |
| 🔴 B6 | **4-bit head**, with the errors along 64 fixed directions stored. | Tried in 010: 7 times as many words left to check in chat, decode -1% | |

## C. Faster prompts

| | Idea | Expected | Mac |
|---|---|---|---|
| 🟢 C1 | **A real matrix-matrix kernel.** | 003, together with C2: +36.8%. 20% slower than llama.cpp until 005 and 011 | 005 and 013: +14%, +7.5% |
| 🟢 C2 | **Tensor cores**, with each input split in two 16-bit halves so that nothing is lost. | 003 | not available |
| 🟢 C4 | **Keep the warps of a core in step** in the large matrices, so that they keep sharing each read of the inputs. | 005: +3.7%, prefill x1.20 | not needed |
| 🟢 C5 | **Add up the lost half in 16 bits**, which costs half as much, with the block scales already in the weights. | 011: +3.6%, prefill x1.18. Now ahead of llama.cpp | not available |
| 🟢 C7 | **Small kernels that wait less** in a prompt: attention reads each key once for 8 tokens, GDP breaks its chain of dependent steps with algebra. | 014: +5.0%, prefill x1.165 | |
| ⏸ C8 | **Share the matrices evenly over the warps** in the last round, by cutting pieces into columns. | Measured after 014: 256 tokens 3% faster, 25 tokens 22%. Too small alone | |
| ⬜ C6 | **Fewer ordinary instructions around the tensor cores.** 371 for 4 tiles, 32 of them tensor instructions. Unpacking weights and computing addresses are most of it. | Without all else they take a third of the time | |
| 🟢 C3 | **Attention for many tokens** that reads each key once for several of them. | 014, with C7 | 008: +6.3% |
| ⬜ C9 | **More words at once in long prompts**, 512 instead of 256, as llama.cpp does here. | Same measurement: llama.cpp reads 2,727 words/s from a prompt of 1,000 and 3,181 from 8,000. We read 2,179 and 1,968. For 250 words we lead, 2,236 to 1,452 | |

## D. Less memory

| | Idea | Expected | Mac |
|---|---|---|---|
| ⬜ D1 | **Smaller work buffers.** The sizes for 256 tokens at once take about 60 MB. | +1% | open |
| 🟢 D2 | **Grow the KV cache** in blocks of 256 tokens instead of reserving 4,096. | 012: about -104 MB | open |
| 🟢 D3 | **No gaps between arrays**, and no stack: each array goes into the smallest gap that fits. | 013: +5.0%, -294 MB | |

## E. Other ways to drive the GPU

| | Idea | Expected |
|---|---|---|
| ⬜ E1 | **Vulkan**: like Direct3D 12, but with access to tensor cores. Needs a shader compiler, so ask first. | Must beat 446 GB/s and 1.2 µs |
| ⬜ E2 | **Hand-written PTX** for the hottest loop, where the compiler does badly. | Look at its output first |

## F. Speculative decoding: guess more words, check them in one pass

**What limits it here**, measured after 010. A pass over 1, 4 and 8 words takes 25, 29 and 42 million cycles, that is 1, 1.17 and 1.7 times a plain pass. The 8 is a trial that loads its inputs a few at a time, because otherwise it runs out of registers and takes 60. If every guess is right with the same chance, words per plain pass's time are:

| Chance | 4 words per pass | 8 words per pass |
|---|---|---|
| 60% | **1.9** | 1.4 |
| 70% | **2.2** | 1.8 |
| 80% | **2.5** | **2.5** |
| 90% | 2.9 | **3.4** |

Now it is 1.85 on the benchmark. So better guesses come first, and longer blocks only pay above 80%.

| | Idea | Expected |
|---|---|---|
| 🟢 F0 | **A larger guesser of the same kind, trained here** on far more text, one word after the other. | 015: +7.9%. Words per pass on unseen prompts 1.55 → 1.93 |
| ⬜ F11 | **DSpark, the main line from here**, chosen by the owner. [DSpark](https://arxiv.org/abs/2607.05147) guesses the whole block at once like DFlash, and then a small table adds what usually follows the word before (a "Markov head"). New for us: a loss that rewards accepted words directly, 0.9 · sum of abs(our odds − the model's) + 0.1 · cross entropy; more than one layer; and a trained score for how sure it is of each guess, which decides how many to check. All of it in our own trainer and kernels. | The paper has +16% accepted words over DFlash with blocks of 7 and 5 layers, most of it from the second layer. It says nothing about blocks of 3, where a word knows most of what it needs. 018, after equally short training: 2.28 words per pass with two layers, 2.33 for one word at a time with attention. Its loss and its confidence score add nothing on top. **Next:** compare again on the new, varied texts, with more layers |
| ⬜ F12 | **DPara, with the CPU as the second device**, chosen by the owner. [DPara](https://arxiv.org/abs/2609.27396) drafts while the model checks: it prepares guesses for each number of words that could turn out right, and only the small table waits for the last word. That costs about 17% of the accepted words, because the latest states are missing. In the paper it pays because drafting takes a quarter of the time, and it runs on a second GPU. Here it takes about 1%. So it only pays if it allows a much larger drafter: the CPU can read 24 MB of weights 40 times during a pass, if they fit in its cache. This joins F8 and F9. | 018, simulated: 9% fewer words per second, because the latest states are missing and drafting only takes 1% of a pass. One part of it we already do: draft for every number of words that could turn out right. It would need a drafter so large that drafting takes a real share of the time |
| ⬜ F1 | **A drafter like DFlash 2.** [DFlash](https://arxiv.org/abs/2602.06036) guesses a whole block of words at once with a few transformer layers. They read the large model's hidden states for *all* earlier words, where our guesser only sees the last one. [DFlash 2](https://inco.ai/blog/dflash2/) adds a step that picks words that fit together. Ours would be small: 1 or 2 narrow layers and blocks of 4. Nobody published one for this model, so it has to be trained here, from scratch in C++ and CUDA. | 65% right: decode x1.08. 70%: x1.17. 80%: x1.36. Less 1 to 2% for its own work |
| ⬜ F2 | **A kernel for 8 words, on the tensor cores.** The trial above took 1.7 plain passes because of its arithmetic. The tensor cores multiply 16 rows by 8 words at once, about 3 times as fast as memory delivers the weights. | A first version, right to 0.0006: 37 million cycles, so 1.7 plain passes, down from 3.8 with the prompt kernels. Since then, ordinary cores do it in 31.6 million (1.55 plain passes) with 020 and 8 rows per input. **Next:** the tensor cores inside the even division of `matrix()`. The code is written (`build/make_nine.py`), built, not yet checked or timed. The large matrices are then no longer limited by arithmetic. With up to 7 guesses, a simulation gives +4.7% at 1.45 plain passes and +9% at 1.25. Not worth it below 70% right. If a pass took 1.25: x1.03 at 60% right, x1.14 at 70% |
| 🔴 F3 | **Two candidates for the same word** (a tree, as in EAGLE or Medusa). With 4 words per pass, the second candidate takes the place of a third guess, which is worth about as much. It also needs a copy of the recurrent state per branch. | Nothing, by arithmetic |
| 🔴 F4 | **Drafting with the model itself**, one loop instead of two. | Ruled out on the Mac: right 7.6% of the time |
| 🟢 F5 | **A guesser that reads the whole text**, with one attention layer over its own notes on all earlier words. | 018: +2.1% at the judge, too little alone. 021, together with 020: **+5.0%** |
| ⬜ F6 | **More to learn from:** more answers, and reading existing text, which is 3 times as fast as writing it. The model's own odds are the target. | 2.3 million varied tokens are collected, for which the model invented most questions itself. Not trained on yet. First see if 1.6 million tokens beat 0.6 million |
| 🔴 F7 | **Several drafters at once**, trained differently, with their scores added up. Each costs about 1% of a pass and 26 MB. Suggested by the owner. | Two equally good ones get 2.23 words per pass together, the better one alone 2.20. Too little for its time and memory |
| ⬜ F8 | **A drafter on the CPU**, which has nothing to do for 12 ms while the card checks. The state of the latest words is only ready when a pass ends, so it would work ahead from the pass before and from the text. Suggested by the owner. | At most what a much larger drafter gains. See first if a wider one helps |
| ⬜ F9 | **Draft while the large model works.** Suggested by the owner. | At most +2%: drafting takes 1% of a pass, and the CPU's work between passes another 1% |
| ⬜ F10 | **Several conversations at once.** 64 texts in one pass gave 700 words per second in total, without any guesses, against 210 for one conversation. Suggested by the owner. | Outside the score, which counts one conversation. Compare with llama.cpp doing the same |

## Lossy: needs the owner's approval

⏸ Everything in section E of the Mac backlog.
