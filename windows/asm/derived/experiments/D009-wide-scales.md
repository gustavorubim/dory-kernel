# D009 · Read four adjacent NVFP4 scales at once during prefill

## Prediction before coding

Parent aa57d6f. In the row-major NVFP4 tensor loop, load two aligned 32-bit words for the two rows instead of eight separate scale bytes. The scale stride is cols / 16, a multiple of four. Each iteration starts at b divisible by four, on a 256-byte aligned arena. Permute one byte into positions 0 and 2, clear 1 and 3, then shift left by seven to reproduce byte times 0x00800080. Check every byte and position. Keep the residual and high tensor paths intact.

The large NVFP4 up projection alone costs 12% of prefill and other row-major matrices use this helper too. Estimate 30% affected and 6% time saved locally, around 1.8% more prefill, +0.45% score and flat decode and memory. The wide load removes six issued reads but the extraction could add pressure. Sources include kernels.cu Nvfp4Tile, the 256-token profile, D005 and D007.

## Result

**REJECT** at cfeef305e, attempt 1. The paired score changed by 0.308% with 4/5 wins. The one-batch speed threshold was 1.000%. Decision basis was insufficient evidence. The weighted score was 6.812730.

| Median | Incumbent | Trial |
|---|---:|---:|
| Decode tokens/s | 306.680 | 307.361 |
| Prefill tokens/s | 2185.602 | 2194.085 |
| Counted GB | 2.867859 | 2.868027 |

Paired ratios 1.003079, 0.998738, 1.001643, 1.003713, 1.003477. The change from the frozen D000 control score was 4.923%. Use the same-session comparison for the verdict.

Quality gave mean KL 8.24700e-8, top-1 100.00% and token gap 0. Matched 240 greedy outputs and 128 more at full context. Across 13 samples the process reached 2876313600 dedicated bytes and 81788928 shared bytes, with at least 7976 MiB free. See [the ledger](ledger.jsonl).

Reversed starting order also tested. Trial/parent ratios 0.998701, 1.004712, 0.996267, 0.999186, 1.003722. Median -0.081%, 2/5 wins.

All 256 byte values in each of four positions produced exactly the original duplicated scale bits. The prompt image had six fewer LD.E operations, unchanged total instruction slots and the same HMMA counts. Opening the first batch with a slightly faster decode result overstated the combined effect of a prompt-only edit.

## Lesson

Prefill rose 0.39% and 0.43% in the two orders, a fraction of the predicted 1.8%. The score crossed below parity on reversal, so there is insufficient evidence for a promotion. Test the arithmetic inside every packed weight next.
