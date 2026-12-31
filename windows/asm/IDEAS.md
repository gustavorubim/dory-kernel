# Assembly backlog

A000's 256-token development profile showed that four-row passes spent about 74.5% of cycles in matrix groups with 3072 input columns. The 12288-row up projections alone accounted for 24.2%. The rough head and initial draft projection accounted for another 11.4%. During prefill, the NVFP4 down projection alone cost 20.3%.

1. Specialize the dense inner loop by weight format. Keep the same lane mapping and summation order.
2. Look for repeated address calculations and global loads in the dense decode loop.
3. Test reusing the packed head weights across verified rows.
4. Examine sparse down-projection activation reuse. Preserve column order and all nonzero entries.
5. Inspect the tensor tile conversion and loads for redundant operations before changing prefill.

Use development data for profiling. Re-profile after a material change and reorder this list as the measurements warrant.

A001 improved the paired score by 6.76% with zero static spills. The weighted score is still about 5.1% of 055. Preserve this result and shift the performance target to an independent 055-derived assembly line, per owner direction.
