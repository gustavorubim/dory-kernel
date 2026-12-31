# Reproduce the inference benchmark

Start at the root of a full Git checkout containing the [team snapshot](docs/ENGINES.md). Metal needs a Mac. C++/CUDA and ASM use the Windows PC. Both platforms can verify the records, trainer selection and all three charts without downloading model weights.

## Verify the record without a GPU

Use Git and Python 3.11 or newer. On macOS substitute `python3` for `python`.

```sh
python scripts/check_benchmark.py
python -m unittest discover -s tests -p "test_benchmark.py"
```

The checker recalculates Mac and CUDA scores from the last preceding baseline, checks frozen prompt IDs, and compares the two interactive HTML payloads with their ledgers. It regenerates the ASM snapshot in temporary storage and checks the three README rows and SVGs, deployed weight hashes, trainer decisions, selected configuration, active timing profile and local Markdown paths. The README pins a full Git hash. A shallow clone or a remote checkout can lack the local snapshot or rejected branches.

```sh
python scripts/check_benchmark.py --strict-history
```

The strict check also requires the recorded Mac and CUDA candidates and parents and the D-series revisions to be locally available and unambiguous. See [known history gaps](docs/EXPERIMENTS.md#history-and-exceptions). Use `--base <commit>` to check that the three inference ledgers and coupled trainer ledger preserve their earlier lines. The optional [chat tests](scripts/CHAT.md) require the Python tokenizers package.

## Prepare a measurement machine

Use a clean clone on the default `main` branch. Record `git rev-parse HEAD` before testing. The result describes that checkout. To reproduce the exact README snapshot, first keep the current checkout for the verification scripts and prepare a separate measurement clone from it:

```sh
git clone --no-checkout . ../dory-snapshot
git -C ../dory-snapshot switch -C main 59d1493de582a920c9cce3e510ae135ecfbf7339
```

Run setup and timing commands inside the measurement clone. For a historical clone, run the model hash check from the current checkout with `--models ../dory-snapshot/models`.

Both machines need Git, Python 3.11+, uv, the Hugging Face CLI (`hf`) and CMake. The judge and reference use NumPy via uv. The historical Python dependency versions were not fully recorded. Save the Python, NumPy, OS, driver and compiler versions for new results. Allow space for about 3.52 GB of model files, a 4.64 GB GGUF, build products and model caches. Review [input provenance](docs/PROVENANCE.md) before downloading.

### Mac · Metal

The recorded machine was a fanless M4 MacBook Air with a 10-core GPU, 32 GB unified memory, macOS 27.2 and Apple Clang 21. Use Command Line Tools with C++23 and `#embed` support, Make, Homebrew and OpenSSL 3. The host embeds the Metal source and trained binary. Shaders compile at runtime.

```sh
bash scripts/fetch_model.sh
bash scripts/setup_baseline.sh
make -C mac
```

The baseline script configures the pinned fork for Metal. If you only want to compare the engines, skip its suggestion to record a new baseline.

### Windows · CUDA

The recorded machine ran Windows 11 with an RTX 4070 (12 GB), Core i7-13700F and 96 GB RAM. The [build script](windows/build.cmd) targets `sm_89` and expects CUDA 13.0 and Visual Studio 2022 Community with C++ tools in their default locations. The [baseline build](windows/tools/build_baseline.cmd) also uses Ninja from Visual Studio. Check that `nvidia-smi` works.

In PowerShell, run these commands in a fresh clone. Stop if a download, checkout or build fails.

```powershell
$env:PYTHONUTF8 = "1"
hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4 --revision c742a9b455dc13e157115dbffad89115a73572c4 --local-dir models/Dory2.0-4B-NVFP4
hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4-GGUF NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4.gguf --revision dcf982a8d9ff3153f8c3e4c1e6978a66cdda3e2e --local-dir models/baseline
git clone --filter=blob:none --branch nemotron-academia https://github.com/shan18/llama.cpp.git third_party/llama.cpp-dory
git -C third_party/llama.cpp-dory checkout --detach 98738892f86939ae07284cf42bee617f5e3fa748
.\windows\tools\build_baseline.cmd
.\windows\build.cmd
```

The compiled engine expects `windows/src/guesser.bin` relative to its build directory. Keep the checkout layout intact.

### Windows · ASM

Use the same RTX 4070, CUDA 13.0, Visual Studio 2022 and local Dory model as CUDA. Use a Python interpreter with NumPy and a full Git checkout with the original 055 sources at `1022f21`. From the repository root in PowerShell, export the accepted D-series build and start it when the GPU is free.

```powershell
$env:PYTHONUTF8 = "1"
python -B windows/asm/derived/export.py
python -B windows/asm/derived/launch.py
```

The [exporter](windows/asm/derived/export.py) restores the original host inputs in ignored build storage and verifies the x64, PTX and cubin identities. The [launcher](windows/asm/derived/launch.py) checks the exact Dory shards, configuration, exported executable and `seven_all` before starting the token JSON stream. Use `--chat 1` for chat. The qualified settings are two loops and a 4,096-token context. The handwritten study in `windows/asm/` has a different target.

## Check inputs and reference output

```sh
python scripts/check_benchmark.py --models models
```

This hashes the two model shards, tokenizer and GGUF. The full GGUF SHA-256 was measured on the original Windows copy. The historical Mac setup checks its first 12 hex digits.

For an independent CPU reference check in the current checkout, choose one command matching the machine. This may take time and substantial RAM.

```sh
uv run scripts/verify_reference.py mac
uv run scripts/verify_reference.py windows
```

The helper generates logits in temporary storage and compares their digest with the tracked platform checksum. Floating-point rounding can vary across CPUs and NumPy builds. Record any mismatch and investigate it before judging. This helper checks the CPU reference only. It discards the generated logits and leaves the judge’s working files unchanged. The original reference generation commands write a new checksum alongside their logits. Do not use them to replace an expected digest during verification.

To inspect the current engine layer by layer, run `uv run tools/reference.py trace`, then `uv run tools/compare_trace.py` on Mac or `uv run tools/compare_trace.py windows/build/dory.exe` on Windows. The trace is a diagnostic on one short sequence. The official candidate quality checks are separate.

## Measure generation

Keep port 8099 free, connect the Mac to power and let the machine cool. Run one judge at a time. On Windows keep the UTF-8 setting above. If the GPU is busy, wait for an idle period.

| Machine | Command |
| --- | --- |
| Mac | `uv run bench/run.py holdout` |
| Windows C++/CUDA | `uv run windows/bench/run.py holdout` |

These two commands cover the platform judges. The [D-series evaluator](windows/asm/derived/README.md#research-checkouts-only) has a separate research checkout and pinned 055 control. See the [D029 five-pair comparison](windows/asm/derived/experiments/review-D030.md) for its latest direct measurement.

Each platform command builds the local engine and prints four results, running llama.cpp and the custom engine on the speed set and then on the reserved set. It leaves the ledgers alone. It does not run a five-round duel or regenerate quality measurements. For a single run, divide the engine's decode rate by llama.cpp's rate **in the same run and on the same set**. For the [Windows #055 comparison](windows/experiments/holdout-20261231.json), group the three runs by prompt set, take the median decode rate for each engine, then divide those medians before rounding. The main results table uses the ledger baseline instead. Record all runs, including slower ones. Report the number of repetitions and variation separately for each set.

Use the [snapshot results](README.md#inference-results) as a reference for scale. Different clocks, thermal conditions and prompts affect absolute rates. The [protocol](docs/METHODOLOGY.md) explains the timing, memory and acceptance rules. The commands `baseline`, `noise` and `judge` can change research records. They belong to the [maintainer workflow](AGENTS.md).

## View the interactive charts

Run `python scripts/prepare_pages.py` and open `build/inference-pages/index.html` in a browser. The index links to Metal, CUDA and ASM. All three pages share navigation. The first two embed their current ledgers. The ASM page includes direct comparisons and the D-series attempt table at the pinned snapshot. No server is required.

## Regenerate charts separately

The committed interactive HTML files follow the local ledgers. Generate copies under an existing scratch directory to avoid overwriting them. The SVGs in the README use a pinned Git revision. The following commands leave tracked files untouched.

```sh
python -c "from pathlib import Path; Path('build/previews').mkdir(parents=True, exist_ok=True)"
python bench/chart.py --out build/previews/mac.html
python bench/chart.py --ledger windows/experiments/ledger.jsonl --out build/previews/windows.html
python docs/plot_hill_climbs.py --ref 59d1493de582a920c9cce3e510ae135ecfbf7339 --out build/previews
python docs/snapshot_assembly.py 59d1493de582a920c9cce3e510ae135ecfbf7339 --out build/previews
```

To refresh the README snapshot in a documentation checkout, pin one commit containing all the result records. Update the README hash and table and the pinned commands here. Run both `docs/` commands above with that commit and omit `--out` to regenerate the tracked previews. After regenerating the Mac and CUDA HTML, run `python scripts/prepare_pages.py --refresh-charts` in a separate documentation checkout. This applies the platform titles, metric labels and decode multipliers to both tracked charts. Check the embedded records with `python scripts/check_benchmark.py --strict-history` before publishing.
