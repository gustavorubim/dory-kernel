# D029 · Use predicated loads for the optional norm parameters

## Prediction before coding

Parent 89d7e78. The D028 profile now measures 427k cycles for 80 normalizations at width four, down from 531k before. In body_4 each of six fragments has the same optional shift and mixing vectors. The PTX has different branch paths for each combination, including repeated jumps around individual loads. Fetch each mandatory parameter once and predicate the optional loads on their pointers. Preserve exact positive zeros, the active block check, token loop and all arithmetic. The old paths have identical load addresses on active blocks. Saving another 10% of the 427k cycles out of 24,440k would improve decode by 0.175%. The main opportunity is reducing duplicated code. Sources are D028, the four-token development profile and 055 norm.
