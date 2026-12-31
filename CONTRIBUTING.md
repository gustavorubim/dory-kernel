# Contributing

Please include the hardware, operating system, toolchain and Git revision with benchmark reports. For a performance claim, link the raw measurements, describe the workload and report output checks. A measured rejection with a good explanation is useful.

Start with the [team guide to main](docs/ENGINES.md) to find the three accepted engines, trainer status, build commands and handoff checks.

## Documentation and analysis

Use a separate branch. Run the [CPU checks](REPRODUCING.md#verify-the-record-without-a-gpu) and keep historical observations tied to their original revision. To correct a result, add a dated explanation with evidence. Preserve existing ledger rows and candidate commits.

## Engine experiments

Coordinate with the maintainer before starting an official climb. Read the [research workflow](AGENTS.md) and the [Windows instructions](windows/AGENTS.md) on the PC. The [ASM experiments](windows/asm/derived/SPEC.md) and [trainer](windows/drafter/coupled/README.md) each have their own work area, decisions and records. Coordinate exclusive access to the GPU and the primary checkout before measuring or integrating.

- Predict a measurable effect before changing the engine. Record the arithmetic, controls and sources.
- Isolate one idea, compare it with the incumbent and report failed attempts. Keep benchmark prompts out of training and tuning logic.
- Let the judge write the ledger. Keep the exact judged commit available. Coordinate note-only commits with the maintainer. Document the tested hash separately from the merge tip and check for any intervening change to the engine.
- Retain the rejected branch and record why it fell short. Publish the candidate ref alongside the result when cleared for distribution.

Protocol changes need a separate owner review and a versioned comparison plan. Avoid changing thresholds halfway through a series.

## Before a public release

Verify the [asset terms and provenance](docs/PROVENANCE.md), contributor contact preferences in Git history, and availability of all judged commits. Run the strict history check from a fresh clone. Repeat the speed and reserved workloads on each target machine at the release revision. Publish run logs and uncertainty alongside the snapshot. Tag the reviewed commit only after these checks.

For an approved public repository, configure [GitHub Pages to use Actions](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages) and dispatch **Publish inference charts** from `main`. It requires full candidate history. It uploads only the generated Metal, CUDA and assembly chart pages and their index. Verify all three deployed pages before adding hosted links to the README.
