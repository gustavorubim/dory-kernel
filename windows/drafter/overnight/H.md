# H · Average small networks before packing them

## Prediction before implementation

The [capacity study](../capacity/README.md) found about +0.5% relative to the mean of six separately trained drafters when averaging weights. Here the starting point and order of tokens in the shortlist are identical across the three full-turn runs D4, D5 and F4. D4 and D5 differ by seed. F4 adds ordinary text. Average all three in full precision with equal weights. The result, H4, still uses 30 MB and the same number of operations per guess. For ordinary text, train an exact E4 repeat as E5 with seed 5, then compare the equal-weight E4/E5 average H5 to its two parents.

Predict +0.1 to +0.5% on the calibrated ordinary policy relative to the parents' average and no reduction greater than 1% on agent-task emitted tokens per pass for H4 versus D4. Averaging can smooth fluctuations but could also combine incompatible hidden features. Never average the header, word IDs, odds or int8 exports. Recompute the calibration with zero training steps, the same 458 calibration windows and no final-report pass. Compare the packed networks on development, keeping all reporting prompts out of this choice. Verify that averaging identical inputs leaves the network identical and that every ID and matrix is in the original order. Use the same export and conditional extension as R.

This applies the method already implemented in [soup.py](../capacity/soup.py) for this repository. The original note credits Wortsman and colleagues, Model soups, 2022.

## Initial results

[H4](H4.json) took 7.4 seconds for the trainer's zero-update calibration. Its estimated rate was 274.36 tokens/s, +0.38% above the mean of its parents. [Live](live-H4.json), it cut verification passes from D4's 9,956 to 9,880 and raised emitted tokens per pass from 3.310 to 3.335. Instrumented decode was 313.52 tok/s. Against R, reasoning and direct rates changed −0.39% and +0.67%. The file size is identical to D4's. These small changes call for a clean paired comparison before drawing conclusions.

The full-precision [E4/E5 average](H5.json) gave an estimated 275.67 tokens/s (+0.46% over the average of E4 and E5). It needed 42,237 verification passes, against 42,450, 42,439 and 42,146 for E4, E5 and U5 respectively. The 30,085,560-byte H5 is 33,024,000 bytes smaller than either position-specific drafter.

[H5's live trace](live-H5.json) reached 253.63 tokens/s on the tool tasks, 263.66 on reasoning and 214.92 on direct replies. Emissions improved by about one percent on the tool traces. The [frozen ordinary comparison](selection-second.json) selected U5 at +0.66% on the predeclared geometric mean, ahead of H5 (+0.18%) and E5 (−0.11%). These are development measurements, with an estimated component and one timing run per network.
