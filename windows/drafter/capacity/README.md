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

