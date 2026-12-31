# D016 · Share NVFP4 byte rearrangement between eight-row input groups

## Prediction before coding

Parent a92c41f. The one- and four-row loops in D015 benefited from paired half expansion. In the eight-row loop one read of eight packed nibbles feeds two groups of four inputs. Name a pair of prepared words for each row so that only their extraction is repeated in the second group. Use the D015 proof and PRE value, with exact per-input products and unaltered summation order. Inspect the assembler stack before measuring.

A development request ran three wide passes of 32.2M cycles in about 1,750M decode cycles. If these 5.5% gain as much as the D015 effect of 0.3%, predict +0.017% overall decode and score, flat prefill and memory. Expect the shorter shared implementation to meet the tie rule if the extra live words do not harm spills. Source is D015 and 055 matrix() with STEP=4.
