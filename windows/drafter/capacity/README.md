# A better drafter: attention, more text, more size

31 December 2026, afternoon. The drafter's three guesses take 0.17 ms of a pass of 9.9 ms, so a drafter that guesses better may cost much more than today's. This study asks what makes it guess better: a cheaper attention whose savings buy something else (the owner's idea), more text, or more numbers.

The trainer stays in C++/CUDA. A drafter counts as better only if **both** engines get faster with it: the C++ one and the assembly one.

## Predictions, written before the long runs

| Run | Change | Prediction |
|---|---|---|
| `more_data` | Today's shape, 12,000 steps at seven guesses from the finished three-guess network, with 7,803 new questions by real people (42% more text) | +3 to +4% tokens per second over today's drafter, most of it on real people's questions. The same steps on the old text gave +1.7% |
| `size_1x` | 31 million numbers, 6,000 steps from nothing on all text | 2.17 words per pass, 0.5% more than on the old text |
| `size_2x` | 72 million: 1,024 wide, 2 layers | +1.5% words. It needs +5.3% to pay for itself |
| `size_5x` | 154 million: 1,536 wide, 3 layers | +3% words. It needs +18.4% |
| `deep4_gqa` | Four layers, paid for with GQA, otherwise like `more_data` | +1.5% words over `more_data`, of which 0.6% pay for the layers |

## Which attention?

Two published ways to make attention cheaper. **GQA** ([Ainslie and others, 2023](https://arxiv.org/abs/2305.13245)) lets several heads share one key and value. **MLA**, from [DeepSeek-V2](https://arxiv.org/abs/2405.04434), stores one short summary of each word and makes every head's keys and values from it. Each run: 6,000 steps from nothing, the same texts, words and seed. The score is words per pass, minus the drafter's time and memory.

![Training curves and scores of five attentions](plots/attention.png)

| Run | Words per pass | Loss | Share of a pass | Score |
|---|---:|---:|---:|---:|
| Today: 8 heads, each with its own keys | 2.156 | 1.776 | 3.08% | 1.840 |
| GQA, 2 keys for 8 heads | 2.140 | 1.826 | 2.47% | 1.838 (−0.1%) |
| MLA, 128 numbers per word, shared by the layers | 2.101 | 1.910 | 2.37% | 1.808 (−1.7%) |
| MLA, 256 numbers per word, 16 heads | 2.140 | 1.825 | 2.78% | 1.832 (−0.4%) |
| **GQA, and a third layer from what it saves** | **2.164** | **1.762** | 3.08% | **1.847 (+0.4%)** |

Cheaper attention alone makes the drafter worse, and it saves little, because all the drafting takes 3% of a pass. Spending the saving on a third layer gives the only version that beats today's. The gain is smaller than the 0.5% that luck can give.

## What did not help, in simulation

The seven-guess recordings of today's drafter say how each rule would have done with the engine's measured times.

- **Knowing in advance how many guesses are right** would give +12.3%. That is the most any better rule could bring.
- **A learned estimate** ([SpecDec++](https://arxiv.org/abs/2405.19715) does it with a small network, `surer.py` with a logistic model that also sees the earlier guesses and the last passes) is a little better than today's table for the first five guesses and a little worse for the last two. The engine would still get 0.4 to 1.0% slower with it.
- **Kernels for 5, 6 and 7 tokens** would give +0.4 to +0.8%, because a pass over eight tokens is only used 18% of the time.
