# Optional Windows assembly engines

## D029 for performance

[Windows 055 with edited GPU assembly](derived/README.md) · [Direct comparison with 055](derived/experiments/review-D030.md) · [Chart](derived/experiments/chart.html)

The optional D029 engine uses the 055 x64 C++ host, CUDA runtime, original seven_all weights and edited PTX. The standard Windows build produces [CUDA 057](../experiments/057-stream-weights.md). See the [team guide](../../docs/ENGINES.md) for the accepted versions. From the repository root, using Python with NumPy and the pinned local Windows toolchain, run

    python -B windows\asm\derived\export.py
    python -B windows\asm\derived\launch.py

Export rebuilds and verifies the x64 code, native GPU module and PTX against D029. The launcher verifies the local model, executable and `seven_all` before reading token JSON lines. Use `--chat 1` for chat. Keep the benchmark and future experiments in the separate win-asm worktrees.

## Handwritten implementation for study

[A001 accepted study](experiments/001-dense-format.md) · [Assembly chart](experiments/chart.html) · [A000 benchmark](experiments/A000.md) · [Parity](experiments/PARITY.md) · [Design and gates](SPEC.md) · [Rules](RULES.md)

Build from this directory with `build.cmd`. It uses the installed Visual Studio 2022 Community x64 tools, the CUDA 13.0 toolkit and Python for literal macro expansion. Set ASM_PYTHON to the local interpreter path if needed. The executable uses only the Windows and NVIDIA driver imports. It requires sm_89, 46 SMs, cooperative launch support, the original model directory and the deployed file in ../src/guesser.bin. Keep build/dory.exe, build/pipeline.cubin and build/prepare.cubin together.

    build\dory.exe --model C:\path\to\Dory2.0-4B-NVFP4 --loops 2 --ctx 4096

Use the same token JSON lines as Windows 055. The optional `--chat 1` enables chat_v1. Setting DORY_PROFILE prints per-pass device cycle groups to stderr. The one active block per SM cooperates across the graph. The host checks residency, divides the graph into at most 48 operations per launch and waits for completion before the host consumes results.

## Read the implementation

1. src/host/main.asm is the PE entry point. files.asm, model.asm and conditioning.asm parse and prepare weights. memory.asm manages mapped and device buffers.
2. ops.asm and layers.asm record the model. pass.asm, device.asm and generate.asm coordinate paging, grouping, verification, rollback and replay.
3. src/gpu/pipeline.ptx reads the descriptors. common.ptx defines the barriers and math. matrices.ptx, tiles.ptx and sparse.ptx implement the projection paths. recurrent.ptx, attention.ptx and basic.ptx implement the remaining body.
4. prepare.ptx and head.ptx build and use a bounded rough head. select.asm and verify.asm score potential winners against the original weights. drafter.ptx, draft_steps.ptx, seven.asm and draft.asm handle the seven_all network and copy policy. They cannot emit a token.
5. NVIDIA ptxas produces native SASS. Inspect it with cuobjdump -sass. The PTX files and macro definitions contain the authored instructions. No CUDA C++ translation is linked into the standalone executable.

## Verification and experiments

Use the repository's win-asm worktrees and the cached NumPy interpreter with -B. Set PYTHONUTF8=1. The lab checks the code and data identities, desktop utilization, free memory and cooldown. Run only one GPU command at a time.

- `build.cmd tests` also builds diagnostic executables. `tests/trace.py --ptx`, `tests/protocol.py`, `tests/generation.py`, `tests/replay.py` and `tests/profile.py` exercise the authored path. The local reference trace and development tokens live under the main checkout's ignored build directory.
- The separate host-isolation diagnostics and `tests/policy.py` also need the unmodified control kernel module in build/dory.2.sm_89.cubin, extracted locally with cuobjdump -xelf from the pinned Windows 055 dory.exe. The qualifier only stages the production executable, two authored modules and original seven_all weights.
- The frozen assembly evaluator runs from the clean win-asm/best worktree. Run `evaluation/climb.py NNN-slug --idea "one change"` there after committing the prediction and the implementation separately. Only this evaluator can promote a candidate. It imports the unchanged Windows judge functions, records its own outcomes and never writes the Windows ledger. `evaluation/chart.py` refreshes the assembly chart. The one-time A000 baseline command is closed once the ledger exists.
