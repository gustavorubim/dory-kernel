// Structs used by both the C++ host and the Metal kernels, so the two can never disagree.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

enum : uint {
    WIDTH = 3072,        // model width
    FFN = 12288,         // MLP width
    VHEADS = 96,         // GDP value heads
    VDIM = 32,           // size of a value head
    KHEADS = 8,          // GDP key heads
    KDIM = 64,           // size of a key head
    STEPS = 3,           // GDP updates per token
    CONV = 11264,        // GDP convolution channels: 3*3072 (v) + 3*512 (k) + 512 (q)
    QHEADS = 24,         // attention query heads
    KVHEADS = 8,         // attention key/value heads
    HDIM = 128,          // attention head size
    ROWS = 4,            // matrix rows a SIMD group shares when there is one token
    NORM_THREADS = 1024, // 32 SIMD groups of 32, so one partial sum per lane
    DRAFT = 4,           // most tokens in a pass that checks guesses
    RING = 8,            // past convolution inputs kept: the 3 it needs, plus room for DRAFT unconfirmed ones
    SKIP_ROWS = 256,     // the zero-skipping kernel: rows per threadgroup, and SIMD groups sharing the columns
    SKIP_GROUPS = 32,
    SPARSE_ROWS = 32,    // the many-token zero-skipping kernel's tile of weights
    SPARSE_COLS = 256,
    TILE_ROWS = 32,      // the prompt kernel's tile of weights
    TILE_COLS = 64,
    TILE_TOKENS = 16,    // tokens per SIMD group in that kernel
};

struct MatArgs {
    uint rows;           // output width
    uint cols;           // input width
    uint in_stride;      // floats between tokens in the input
    uint out_stride;     // floats between tokens in the output
    float scale2;        // NVFP4 per-tensor scale
};

struct RunArgs {
    uint tokens;         // tokens in this chunk
    uint pos;            // position of the first one
    uint ctx;            // KV cache length
    uint keep;           // save the recurrent state? Not while checking guesses
};
