# An agentic speed test

1 January 2027, RTX 4070. How fast are our engines when the model works with tools, one call after the other? The judge can't tell: its longest prompt has 1,024 tokens, and every question stands alone.

![Writing speed and total time](results/agentic.png)

## The test

The tasks are the multi-turn tasks of the [Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html) (Apache 2.0, [fixed commit](fetch.py)). The model gets a request, calls simulated tools (files, tickets, messages, travel, trading, a car), reads the results and decides the next step.

1. `play.py` lets the model do 12 tasks, evenly spread over the 175 that don't need the math tool, and records all requests. It thinks before every step, always takes the most likely word, and has 8,192 tokens of context, our engine's limit. A question counts as right by BFCL's rule: the tools end in the same state, and all expected results were seen. The form of each tool's result is left out of its description, so these scores can't be compared with the public leaderboard.
2. `replay.py` sends the same requests to every engine, in the same order, and asks for just as many words.

The tools run in memory only. Berkeley's runner uses `eval` on the model's text; `tools.py` only calls listed tools with plain values. `check.py` found all 170 prompts identical to what llama.cpp makes from the model's own template.

## Results

**The model:** 8 of 12 tasks fully right, 43 of 52 questions.

**The same 36 requests** (tasks 33, 121 and 154), 4,376 tokens of prompt and 210 words of reply on average:

| | Writing, tokens/s | First word after | All 36 requests | Memory |
|---|---:|---:|---:|---:|
| llama.cpp, reads everything again | 64.1 | 1.34 s | 165.8 s | 5.57 GB |
| llama.cpp, normal mode (remembers) | 64.1 | **0.21 s** | 125.2 s | 6.19 GB |
| C++ 061 (`main`) | 201.2 | 1.80 s | 102.4 s | 3.13 GB |
| **C++ 063** | **202.9** | 1.80 s | **102.1 s** | 3.13 GB |
| Assembly D029 | 196.7 | 1.84 s | 104.4 s | 3.13 GB |
| **Assembly with 063's kernels and drafter** | **202.9** | 1.81 s | 102.2 s | 3.13 GB |

One run each. Our four engines write the same replies. llama.cpp's were compared on another task: 9 of 9 the same in its normal mode, 8 of 9 when it reads everything again.

**All 12 tasks** with C++ 063, 170 requests: writing 199.3 tokens per second, reading 2,417. Reading takes 336 of 502 seconds.

| Kind of text | Words | Tokens/s | Words per pass | ms per pass |
|---|---:|---:|---:|---:|
| Thinking | 24,004 | 196.6 | 2.19 | 11.13 |
| Answers | 5,830 | 201.2 | 2.24 | 11.14 |
| Tool calls | 3,228 | 218.0 | 2.37 | 10.88 |

**Reading by prompt length**, tokens per second, median of three:

| Tokens | 32 | 128 | 256 | 512 | 1,024 | 2,048 | 4,096 | 7,168 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp | 472 | 1,411 | 2,087 | 2,683 | 2,875 | 3,099 | 3,214 | **3,239** |
| C++ 063 | **1,455** | **2,478** | **2,662** | 2,663 | 2,639 | 2,584 | 2,477 | 2,335 |

## What it shows

1. **Our engine forgets everything between requests.** 92% of all prompt tokens had been read for the request before. llama.cpp keeps them and starts writing after 0.2 s, we after 1.8 s. So we write 3.2 times as fast, but finish only 1.23 times as fast.
2. **From about 512 tokens on, llama.cpp reads faster**, 39% at 7,168. It reads 512 tokens in a pass, we 256, and our passes get slower as the context grows. The judge hides this.
3. **Writing is about a third slower than on the judge's questions** (203 against 317). On 48 other questions a pass took 9.5 to 9.6 ms and brought 2.50 to 2.65 words; here it takes 11.1 ms and brings 2.2. The drafter has seen questions and answers, but no tool calls.

## What remembering would bring

Estimated from the recorded requests, at the measured reading speed; nothing of this is built:

| The same 36 requests | Seconds | Against llama.cpp's normal mode |
|---|---:|---:|
| C++ 063 now | 102 | 1.2 times as fast |
| Go on when a request only adds to the text | 61 | 2.0 times |
| Also go back to where the last question began | 43 | 2.9 times |

The second step is needed because the template removes the thoughts about earlier questions when a new one arrives.

## Run it

From this folder, with nothing else on the GPU:

```powershell
python fetch.py
uv run --with "tokenizers>=0.22,<1" --with numpy python play.py twelve 12 --engine windows/build/dory.exe
uv run --with "tokenizers>=0.22,<1" --with numpy python replay.py twelve 2,7,9 llama.cpp llama.cpp+cache "C++ main=windows/build/dory.exe"
python analyse.py twelve
```

Engine paths start at the main checkout. The first run with 12 tasks takes about 8 minutes, and every engine in the replay about 2 to 3.
