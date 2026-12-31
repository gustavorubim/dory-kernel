# 041. Specialize resumed drafting and its scratch for one row

**Branch** `win/041-one-row-scratch`

## Before coding

**Idea A7.** [040](040-resume-drafter.md) gained 0.85% by running the resumed steps in their own kernel. All draft steps after the first query handle exactly one accepted row. They still carry loops and memory strides for eight. Use a single 512-thread row throughout those steps. Keep the head's eight input rows and initial notes. Compact the partial sums, attention summaries, output and probability buffers to one row per core.

**Prediction.** On [037 timings](../drafter/coupled/p037.json) three guesses plus occasional extension cost .222 + .168 × .242 = .263 ms. Saving 25% recovers .066 ms per 10.06 ms pass, or +0.66%. Seven unused copies of 46 × (512 + 66) floats alone occupy .74 MB. Expect decode ×1.0066, unchanged prefill and about 0.7 MB less memory, score +0.68%. Check exact generated outputs and full context. Keep the synchronization and vocabulary reduction from 040.

**Sources.** Windows [026](026-draft-one-row.md), 040 and the 037 timing sweep.
