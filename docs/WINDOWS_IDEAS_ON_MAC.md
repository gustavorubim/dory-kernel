# What the Windows ideas are worth on the Mac

Every idea that was merged on the RTX 4070, and what it did on the M4 MacBook Air. "Gain" is the change of the whole score, measured by each machine's judge against the engine just before it. Date: 2026-12-29.

**In short:** three merges came out of this review: 021 (+8.8%), 023 (+2.3%) and 027 (+7.2%). Together they make the Mac's score **1.19 times** what it was. Ideas about *what to compute* carried over almost one to one. Ideas about *how the GPU waits* mostly did not.

## Where the Mac stands now

One run of each engine after 027, side by side (`bench/run.py holdout`):

| | llama.cpp | Ours | |
|---|---|---|---|
| Writing, benchmark prompts | 15.4 tok/s | **56.8** | 3.7x |
| Writing, holdout prompts | 14.9 tok/s | **42.2** | 2.8x |
| Reading prompts, benchmark | 190 tok/s | 227 | 1.19x |
| Reading prompts, holdout | 181 tok/s | 218 | 1.20x |
| Memory | 5.39 GB | **2.71** | half |
| Score, benchmark and holdout | 1 | 5.45 and 4.16 | |

The holdout prompts were never used for tuning.

**Don't compare these with the numbers from the morning.** The Mac itself was about 5% slower in the evening: the engine from the morning (after 018) reached 51.7 tok/s and read prompts at 237 tok/s then, and 49.1 and 225 now. So here are both engines at 21:05, taking turns on every prompt (medians of 3 rounds, 2 for the holdout):

| tok/s | Morning engine (018) | Now (027) | |
|---|---|---|---|
| Writing, benchmark | 49.1 | **57.3** | x1.17 |
| Writing, holdout | 35.8 | **42.8** | x1.20 |
| Reading prompts, benchmark | 225.0 | 226.4 | x1.01 |
| Reading prompts, holdout | 214.6 | 215.0 | x1.00 |

Nothing in this review made reading prompts faster. By prompt, writing now runs at 42 (chat), 82 (code), 57 (maths) and 61 (long text).

## Idea by idea

| Windows | Idea | Gain on Windows | On the Mac | Gain on the Mac |
|---|---|---|---|---|
| 001 | First engine from scratch | +0.2% over llama.cpp | 001 | -9% against llama.cpp |
| 002 | One launch per pass | +11.8% | 015, fewer waits | +7.4% |
| 003 | Tensor cores for prompts | +36.8% | The M4 has none. 005 and 013 made a matrix kernel for its ordinary cores | +14.1% and +7.5% |
| 004 | Ask for everything before waiting | +8.5% | Lab only: 0.8 µs less per small matrix | about 0.2% of a pass, no branch |
| 005 | Keep the threads in step | +3.7% | In the prompt kernel since 005, which needs it to share its tiles | not measured separately |
| 006 | Guess by copying from the text | +28.2% | 010 | **+32.0%** |
| 007 | Learn to guess | +22.0% | 014, 016 and 018, in three steps | +12.1%, +6.9%, +10.6% |
| 008 | Skip zeros | +11.0% | 006 | **+13.0%** |
| 009 | Even shares of the work | +14.1% | 024 | +1.8% |
| 011 | Half of the prompt sums in 16 bits | +3.6% | Lab, in 005: 16 bits are not faster on this GPU | 0 |
| 012 | 5-bit head, and a cache that grows | +7.4% | 017 and 026 | +5.9% and +3.8% (2.2% of it is memory, the rest luck) |
| 013 | No gaps between arrays | +5.0% | Metal leaves no gaps. Two arrays share a place in 026 instead | part of 026 |
| 014 | Small kernels for prompts | +5.0% | 025, the recurrent state only | +1.4%, uncertain |
| 015 | A larger guesser, trained on the PC | +7.9% | 021, with the same weights | **+8.8%** |
| 017 | Leaner kernels, print later | +3.9% | Lab only: cheaper sums x1.01 slower, printing costs 0.05% of a pass | 0 |
| 019 | Unpack weights with shifts | +1.7% | 023 | **+2.3%** |
| 021 | 018 and 020 together | +5.0% | 027: 022, 024, 025 and 026 together | **+7.2%** |

Not merged on Windows by themselves: 010 (the 5-bit head, +3.0%, here 017), 018 (a guesser that remembers, +2.1%, here 022 with +2.7%), 020 (inputs within reach, decode +2.7%, here in 024) and 016 (ask for the next weights early, no gain, not tried here).

## Why some gains didn't travel

- **Waiting for memory.** A read takes about 1,000 cycles on the 4070, so Windows gained a lot by asking earlier (004, 014) and by launching less often (002). On the M4 the same changes save little.
- **Adding up across threads.** That took 80 function calls on Windows (017). Apple's GPU does it in one instruction.
- **Dividing the work.** On Windows every core has a fixed list of pieces (009). Metal hands the next piece to whichever core is free, so only one kernel had the problem: 12 pieces for 10 cores (024).
- **Prompts.** The prompt kernels that were slow on Windows are 2% of the time here, or already run beside something else (025).

## DFlash, DSpark and DPara

None of them was merged on Windows, so there is nothing to bring over, except the lesson. Windows trained each design for the same 3,000 steps and counted the words per pass. That count doesn't depend on the machine:

| Design of the guesser | Words per pass |
|---|---|
| Small network without attention | 2.203 |
| Twice as wide | 2.220 |
| DFlash: a block of guesses at once | 2.089 |
| DFlash 2 | 2.237 |
| DSpark | 2.263 |
| DSpark, two layers | 2.284 |
| **One word at a time, with attention over earlier words** | **2.326** |

The winner, fully trained, reaches 2.616. It is what the Mac has now, with the same file of weights (022, merged in 027). DSpark's way of training and its confidence score gave nothing extra, and guessing during the check (DPara) was 9% slower in a simulation. Large blocks of guesses only pay if more than about 80% of the guesses are right. Here it is far fewer.
