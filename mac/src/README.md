# Mac Inference · Metal

The [Objective-C++ host](dory.mm) loads the model and schedules the [Metal kernels](kernels.metal). The host and GPU share [data layouts](shared.h). The [drafter](guesser.h) uses the embedded [proposal weights](guesser.bin) to suggest tokens that the full model verifies.

Follow the [Mac build instructions](../../REPRODUCING.md#mac--metal) to build `mac/build/dory` with `make -C mac` from the repository root. See the [inference chart](../experiments/chart.html), [experiment notes](../experiments/) and [weight provenance](../../docs/PROVENANCE.md#proposal-networks-distributed-with-the-engines).
