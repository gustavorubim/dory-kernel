# D032 · Share the final prompt jobs across warps

## Prediction before implementation

Parent 2479326, accepted D029, original 055 host, original seven_all weights. The previous unjudged [port of 061](https://github.com/gustavorubim/dory-kernel/blob/6a5d181/windows/asm/derived/experiments/port-061.md) combined four prompt kernels compiled from the local 062 source with a different drafter. It measured +6.0% prefill against D029, and +1.4% score in both orders. The drafter alone had little effect on that set. Keep D029's host and weights fixed here. If the four functions give 5–6% prefill and decode stays flat, the score factor is 1.05^0.25 to 1.06^0.25, or +1.23 to +1.47%. Expect a measurable prefill gain, little change to decode, and a possible speed merge.

Only the four tile routines, their PTX symbols at the call sites and the scope of their existing 8,320-byte shared buffer change. Idle warps split the columns of the remaining prompt jobs. Whole cache lines arrive before the tensor instructions need the weights. The new tile functions were compiled by nvcc from this repository's [062 kernels](https://github.com/gustavorubim/dory-kernel/blob/561ff84/windows/src/kernels.cu), then linked into D029 PTX by the local port script. No host patch or drafter from the proposal enters this experiment. The 063 column-range version requires a host schedule change and is outside the D-series rules.

Check all frozen inputs, exact greedy outputs, 4,096-token behavior and quality gates. The split uses a different order to sum partial products, so inspect unrounded logits on varied development lengths before release. Keep the judge and historical records intact.
