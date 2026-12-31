# D028 · Check the token count before loading the norm parameters

## Prediction before coding

Parent 938bdde. On a four-token pass only four of 46 blocks run the normalization loop, but all 46 first load at least one 3072-float parameter vector for each of 80 norms. Move the existing block predicate in front of all parameter reads, keeping the exact token count selected from Pass and the branch to the original grid wait. Do this only for the one-, four- and eight-input bodies. A four-row pass can avoid 42 × 3072 × 4 × 80 = 41.3 MB of logical reads even without the shift and mix vectors. Much of this is cache traffic. A 15% reduction in the 531,000 normalization cycles out of 24,534,000 predicts 1 / (1 - .15 × 531 / 24534) = 1.0033× decode and flat prompt speed. Earlier arrivals may instead prolong counter polling. Sources include Windows 004, the 055 norm function, D025 profile and the small-operations recommendation.
