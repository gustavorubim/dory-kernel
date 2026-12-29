# SPEC: the Windows climb

The goal, score, gates and merge rule are those of [the main SPEC](../SPEC.md), and so are the prompts. This page lists only what differs. The Mac and Windows engines share no kernels.

## The machine

| | |
|---|---|
| GPU | GeForce RTX 4070: 46 cores, 12 GB of its own memory at a nominal 504 GB/s, 200 W |
| CPU | Core i7-13700F, 96 GB RAM, Windows 11 |
| Toolchain | Visual Studio 2022 and CUDA 13.0, both already installed |
| Baseline | the same llama.cpp fork and GGUF as on the Mac, built and started as NVIDIA's model card says for CUDA, with a 4,096-token context |

The desktop and other programs use this GPU too, so the judge refuses to start when they keep it more than 15% busy.

## The bandwidth wall

Measured with real kernels: **446 GB/s**, 4.5 times the Mac. At K=2 a token reads 3.69 GB, so the limit is about **120 tok/s** one token at a time. The baseline reads 5.50 GB per token: 81 tok/s.

Reading takes only 8 ms per token here. **Overheads the Mac could ignore matter now**: a pass has about 660 operations, and a few microseconds between them add up to milliseconds.

## Which GPU language

C++ on the host, as on the Mac. For the kernels, `windows/tools/backends/run.cmd` times the same work three ways (best of 7):

| | Matrix-vector | Each small kernel in a chain |
|---|---|---|
| CUDA, one launch per kernel | 411 to 434 GB/s | 5.4 to 8.5 µs |
| Direct3D 12, commands recorded once | 352 to 362 GB/s | 1.5 to 2.2 µs |
| **CUDA, one launch for everything** | **446 GB/s** | **1.2 µs** |

Windows makes each CUDA launch expensive. Direct3D 12 avoids that by sending a recorded list. The third way avoids it better: one kernel stays on all cores, works through a recorded list by itself, and the cores wait for each other through a counter in GPU memory. So the engine records a pass as a list of operations, and CUDA is only the compiler and the launcher.

CUDA is a choice, not a rule. Vulkan is untested, because its shader compiler is not installed.

**From scratch means:** allowed are the CUDA runtime, Direct3D 12, the Windows and C/C++ standard libraries, and intrinsics. Not allowed in the engine are cuBLAS, cuDNN, CUTLASS, TensorRT, ggml/llama.cpp and PyTorch.

## Memory

```
memory = GPU memory of the process (on the card, and borrowed from RAM) + its pages in RAM
```

Windows counts both, from outside. After a warm-up, the judge pushes all of the process's pages out of RAM. The ones it really uses come back. The Mac judge does the same by evicting the model files. Without this, the baseline would be charged 4.5 GB for a file it has already copied to the GPU.

An engine must not hide memory from this count, for example by trimming itself or freeing buffers just before it is measured.

## Golden logits

`windows/tools/golden.py` makes them with the shared NumPy reference. Another CPU rounds the last bits differently, so the checksum differs from the Mac's.

## Checks before measuring

There is no battery or thermal limit to worry about. The judge waits until the GPU is below 60 °C.
