// Dory2.0 kernels. The maths is in docs/MODEL.md.
// A block of up to 1024 threads (32 warps of 32) runs on every GPU core. For each operation, a warp takes every n-th share of
// the work, so all kinds of operations are divided the same way.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include "shared.h"

#define FN __device__ __forceinline__
#define UNROLL _Pragma("unroll")

FN int lane() { return threadIdx.x % 32; }
FN int warp() { return threadIdx.x / 32; }
FN int warps() { return blockDim.x / 32; }
FN float sum_lanes(float v, int lanes = 32) {       // adds up groups of 2, 4, 8, 16 or 32 neighbouring lanes
    for (int k = lanes / 2; k; k /= 2) v += __shfl_xor_sync(~0u, v, k);
    return v;
}
FN float sigmoid(float x) { return 1 / (1 + expf(-x)); }

// Calls work(i) for this warp's share of n pieces.
template <typename F> FN void share(int n, F work) {
    for (int i = blockIdx.x + gridDim.x * warp(); i < n; i += gridDim.x * warps()) work(i);
}

// ---------- number formats ----------
// Each reads N weights at a time, and unpacks four of them. Small floats become a 32-bit float by moving their bits into
// place. That gives the right value times a power of two, even for zero and the smallest numbers, because the GPU
// handles 32-bit floats below 2^-126 at full speed. The inputs are multiplied by PRE first, to stay clear of that range
// in the sums, and POST puts the size right at the end.

FN float place(uint32_t bits) { return __uint_as_float(bits); }

struct Nvfp4 {
    enum { N = 16 };
    static constexpr float PRE = 0x1p100f, POST = 0x1p26f;
    uint2 bits;
    float scale;
    FN Nvfp4() {}
    FN Nvfp4(const void *w, const void *s, size_t i) : bits(((const uint2 *)w)[i]), scale(place(uint32_t(((const uint8_t *)s)[i]) << 20) * 0x1p120f) {}
    FN float4 four(int j) const {
        const uint32_t q = (j < 2 ? bits.x : bits.y) >> (j % 2 * 16);
        return {place((q & 7) << 22 | (q & 8) << 28), place((q & 0x70) << 18 | (q & 0x80) << 24),
                place((q & 0x700) << 14 | (q & 0x800) << 20), place((q & 0x7000) << 10 | (q & 0x8000) << 16)};
    }
};

struct Mxfp8 {
    enum { N = 8 };
    static constexpr float PRE = 0x1p100f, POST = 0x1p20f;
    uint2 bits;
    float scale;
    FN Mxfp8() {}
    FN Mxfp8(const void *w, const void *s, size_t i) : bits(((const uint2 *)w)[i]), scale(place(uint32_t(((const uint8_t *)s)[i / 4]) << 23)) {}
    FN float4 four(int j) const {
        const uint32_t q = j ? bits.y : bits.x;
        return {place((q & 0x7f) << 20 | (q & 0x80) << 24), place((q & 0x7f00) << 12 | (q & 0x8000) << 16),
                place((q & 0x7f0000) << 4 | (q & 0x800000) << 8), place((q >> 4 & 0x7f00000) | (q & 0x80000000))};
    }
};

struct Bf16 {
    enum { N = 8 };
    static constexpr float PRE = 1, POST = 1;
    static constexpr float scale = 1;
    uint4 bits;
    FN Bf16() {}
    FN Bf16(const void *w, const void *, size_t i) : bits(((const uint4 *)w)[i]) {}
    FN float4 four(int j) const {
        const uint32_t a = j ? bits.z : bits.x, b = j ? bits.w : bits.y;
        return {place(a << 16), place(a & 0xffff0000), place(b << 16), place(b & 0xffff0000)};
    }
};

// ---------- matrix multiply ----------
// y[token][row] = act(W[row] . x[token]) * mul[row] + add[token][row]
// A warp takes ROWS rows and NT tokens. Its lanes split the columns, so they read neighbouring bytes.

template <typename F, int NT> FN void rows_times(const Op &op, const float *x, int row, int token, int tokens) {
    float acc[ROWS][NT];
    UNROLL for (int r = 0; r < ROWS; r++)
        UNROLL for (int t = 0; t < NT; t++) acc[r][t] = 0;
    x += token * op.in_stride;
    for (int i = lane(); i < op.cols / F::N; i += 32) {
        F piece[ROWS];
        UNROLL for (int r = 0; r < ROWS; r++) piece[r] = F(op.w, op.s, size_t(row + r) * (op.cols / F::N) + i);
        UNROLL for (int j = 0; j < F::N / 4; j++) {     // unpack late: the inputs of four tokens take many registers
            float4 in[NT];
            UNROLL for (int t = 0; t < NT; t++) in[t] = ((const float4 *)(x + t * op.in_stride))[i * (F::N / 4) + j];
            UNROLL for (int r = 0; r < ROWS; r++) {
                const float4 v = piece[r].four(j);
                UNROLL for (int t = 0; t < NT; t++)
                    acc[r][t] += (v.x * (in[t].x * F::PRE) + v.y * (in[t].y * F::PRE) + v.z * (in[t].z * F::PRE) + v.w * (in[t].w * F::PRE)) * piece[r].scale;
            }
        }
    }
    UNROLL for (int r = 0; r < ROWS; r++)
        UNROLL for (int t = 0; t < NT; t++) {
            float o = sum_lanes(acc[r][t]) * (F::POST * op.scale);
            if (lane() || token + t >= tokens) continue;
            const int at = (token + t) * op.out_stride + row + r;
            if (op.relu2) { o = fmaxf(o, 0); o *= o; }
            if (op.mul) o *= op.mul[row + r];
            if (op.add) o += op.add[at];
            ((float *)op.out)[at] = o;
        }
}

template <typename F, int NT> FN void matrix(const Op &op, const float *x, int tokens) {
    const int groups = op.rows / ROWS;
    share(groups * ((tokens + NT - 1) / NT), [&](int i) { rows_times<F, NT>(op, x, i % groups * ROWS, i / groups * NT, tokens); });
}

// ---------- the small kernels ----------

// y = x / rms(x) * mul + add + in2 * mix. A whole block per token.
FN void norm(const Op &op, const float *x, int tokens, float *shared) {
    for (int t = blockIdx.x; t < tokens; t += gridDim.x) {
        const float *in = x + t * WIDTH;
        float sum = 0;
        for (int i = threadIdx.x; i < WIDTH; i += blockDim.x) sum += in[i] * in[i];
        sum = sum_lanes(sum);
        __syncthreads();
        if (lane() == 0) shared[warp()] = sum;
        __syncthreads();
        const float inv = rsqrtf(sum_lanes(lane() < warps() ? shared[lane()] : 0) / WIDTH + 1e-5f);
        for (int i = threadIdx.x; i < WIDTH; i += blockDim.x) {
            float y = in[i] * inv * op.mul[i];
            if (op.add) y += op.add[i];
            if (op.mix) y += op.in2[t * WIDTH + i] * op.mix[i];
            ((float *)op.out)[t * WIDTH + i] = y;
        }
    }
}

// Causal convolution over the last 4 tokens, then SiLU, in place. A thread per channel walks through time.
FN void convolve(const Op &op, const Pass &p) {
    float *x = (float *)op.out, *hist = (float *)op.state;
    share(CONV / 32, [&](int i) {
        const int c = i * 32 + lane();
        float a = hist[(p.pos + RING - 3) % RING * CONV + c], b = hist[(p.pos + RING - 2) % RING * CONV + c];
        float d = hist[(p.pos + RING - 1) % RING * CONV + c];
        const float4 k = ((const float4 *)op.w)[c];
        for (int t = 0; t < p.tokens; t++) {
            const float now = x[t * CONV + c], y = k.x * a + k.y * b + k.z * d + k.w * now;
            x[t * CONV + c] = y * sigmoid(y);
            a = b; b = d; d = now;
            if (t + RING >= p.tokens) hist[(p.pos + t) % RING * CONV + c] = now;
        }
    });
}

// The recurrent state, 96 heads of 32 x 64. A warp takes 4 rows of a head, and 8 lanes share the 64 columns of each.
FN void gdp(const Op &op, const Pass &p) {
    enum { PER_HEAD = VDIM / 4 };
    share(VHEADS * PER_HEAD, [&](int i) {
        const int head = i / PER_HEAD, row = i % PER_HEAD * 4 + lane() / 8, part = lane() % 8, khead = head / (VHEADS / KHEADS);
        float *state = (float *)op.state + (head * VDIM + row) * KDIM + part * 8;
        float S[8];
        UNROLL for (int j = 0; j < 8; j++) S[j] = state[j];
        for (int t = 0; t < p.tokens; t++) {
            const float *x = op.in + t * CONV;
            const float z = op.in2[t * VHEADS + head] + op.add[head];
            const float decay = expf(-op.mul[head] * (fmaxf(z, 0) + log1pf(expf(-fabsf(z)))));
            UNROLL for (int j = 0; j < 8; j++) S[j] *= decay;
            // Returns S . k / |k|, and leaves 1 / |k| in inv.
            float inv, k[8];
            auto along = [&](const float *from) {
                float kk = 0, sk = 0;
                UNROLL for (int j = 0; j < 8; j++) { k[j] = from[khead * KDIM + part * 8 + j]; kk += k[j] * k[j]; sk += S[j] * k[j]; }
                inv = rsqrtf(sum_lanes(kk, 8) + 1e-6f);
                return sum_lanes(sk, 8) * inv;
            };
            for (int m = 0; m < STEPS; m++) {
                const float have = along(x + 9216 + m * 512), v = x[m * WIDTH + head * VDIM + row];
                const float step = (v - have) * inv * sigmoid(op.in3[t * STEPS * VHEADS + m * VHEADS + head]);
                UNROLL for (int j = 0; j < 8; j++) S[j] += step * k[j];
            }
            const float o = along(x + 10752) * 0.125f;
            if (part == 0) ((float *)op.out)[t * WIDTH + head * VDIM + row] = o;
        }
        UNROLL for (int j = 0; j < 8; j++) state[j] = S[j];
    });
}

// o * silu(z), then an RMS norm over each of 8 groups of 384.
FN void gate(const Op &op, int tokens) {
    share(tokens * 8, [&](int i) {
        const int at = i / 8 * WIDTH + i % 8 * 384 + lane(), w = i % 8 * 384 + lane();
        float *o = (float *)op.out, v[12], sum = 0;
        UNROLL for (int j = 0; j < 12; j++) {
            const float z = op.in[at + j * 32];
            v[j] = o[at + j * 32] * z * sigmoid(z);
            sum += v[j] * v[j];
        }
        const float inv = rsqrtf(sum_lanes(sum) / 384 + 1e-5f);
        UNROLL for (int j = 0; j < 12; j++) o[at + j * 32] = v[j] * inv * op.mul[w + j * 32];
    });
}

// Half precision, one strip of memory per head: [head][position][128].
FN void kv_store(const Op &op, const Pass &p) {
    share(p.tokens * KVHEADS * HDIM / 32, [&](int i) {
        const int c = i % (KVHEADS * HDIM / 32) * 32 + lane(), t = i / (KVHEADS * HDIM / 32);
        ((__half *)op.out)[(size_t(c / HDIM) * p.ctx + p.pos + t) * HDIM + c % HDIM] = __float2half(op.in[t * KVHEADS * HDIM + c]);
    });
}

// A block per query head and token. Its warps share the past tokens; inside one, each lane holds 4 of the 128 dimensions.
// Each warp keeps a running softmax that is rescaled when it meets a larger score. The warps are combined at the end.
FN void attention(const Op &op, const Pass &p, float *shared) {
    float4 *part = (float4 *)shared;
    float2 *stat = (float2 *)(part + blockDim.x);
    auto half4 = [](const void *at) { const ushort4 v = *(const ushort4 *)at;
        return float4{__half2float(*(__half *)&v.x), __half2float(*(__half *)&v.y), __half2float(*(__half *)&v.z), __half2float(*(__half *)&v.w)}; };
    for (int i = blockIdx.x; i < p.tokens * QHEADS; i += gridDim.x) {
        const int token = i / QHEADS, head = i % QHEADS, n = p.pos + token + 1, at = (token * QHEADS + head) * 32 + lane();
        float4 q = ((const float4 *)op.in)[at];
        const float s = 1 / sqrtf(HDIM);
        q = {q.x * s, q.y * s, q.z * s, q.w * s};
        const ushort4 *kc = (const ushort4 *)op.w + size_t(head / (QHEADS / KVHEADS)) * p.ctx * 32 + lane();
        const ushort4 *vc = (const ushort4 *)op.s + size_t(head / (QHEADS / KVHEADS)) * p.ctx * 32 + lane();
        float4 acc = {};
        float top = -1e30f, sum = 0;
        for (int j = warp(); j < n; j += warps()) {
            const float4 k = half4(kc + j * 32), v = half4(vc + j * 32);
            const float score = sum_lanes(q.x * k.x + q.y * k.y + q.z * k.z + q.w * k.w), new_top = fmaxf(top, score);
            const float keep = expf(top - new_top), e = expf(score - new_top);
            sum = sum * keep + e;
            acc = {acc.x * keep + e * v.x, acc.y * keep + e * v.y, acc.z * keep + e * v.z, acc.w * keep + e * v.w};
            top = new_top;
        }
        __syncthreads();
        part[threadIdx.x] = acc;
        if (lane() == 0) stat[warp()] = {top, sum};
        __syncthreads();
        if (warp() == 0) {
            for (int j = 0; j < warps(); j++) top = fmaxf(top, stat[j].x);
            float4 total = {};
            sum = 0;
            for (int j = 0; j < warps(); j++) {
                const float share = expf(stat[j].x - top);
                const float4 a = part[j * 32 + lane()];
                total = {total.x + a.x * share, total.y + a.y * share, total.z + a.z * share, total.w + a.w * share};
                sum += stat[j].y * share;
            }
            ((float4 *)op.out)[at] = {total.x / sum, total.y / sum, total.z / sum, total.w / sum};
        }
        __syncthreads();
    }
}

// state += gate * sigmoid(W u + bias) * alpha * (x - state), where mul holds gate * alpha.
FN void update(const Op &op, int tokens) {
    share(tokens * WIDTH / 32, [&](int i) {
        const int at = i * 32 + lane(), c = at % WIDTH;
        float *state = (float *)op.out;
        state[at] += op.mul[c] * sigmoid(op.in2[at] + op.add[c]) * (op.in[at] - state[at]);
    });
}

// The highest score: first per warp, then over all warps.
FN void best(const Op &op, int tokens) {
    const int all = gridDim.x * warps(), me = blockIdx.x * warps() + warp();
    for (int t = 0; t < tokens; t++) {
        const float *score = op.in + size_t(t) * VOCAB;
        Best b = {-1e30f, 0};
        for (int i = me * 32 + lane(); i < VOCAB; i += all * 32)
            if (score[i] > b.score) b = {score[i], i};
        for (int k = 16; k; k /= 2) {
            const Best o = {__shfl_xor_sync(~0u, b.score, k), __shfl_xor_sync(~0u, b.token, k)};
            if (o.score > b.score || (o.score == b.score && o.token < b.token)) b = o;
        }
        if (lane() == 0) ((Best *)op.out)[t * all + me] = b;
    }
}
FN void pick(const Op &op, int tokens) {
    const int all = gridDim.x * warps();
    if (blockIdx.x || threadIdx.x >= tokens) return;
    const Best *part = (const Best *)op.in + threadIdx.x * all;
    Best b = part[0];
    for (int i = 1; i < all; i++)
        if (part[i].score > b.score || (part[i].score == b.score && part[i].token < b.token)) b = part[i];
    ((volatile int *)op.out)[threadIdx.x] = b.token;
}

// ---------- running a list of operations ----------
// One launch works through the whole list, because launching is slow on Windows. A block stays on every core, and after
// an operation that others depend on, the blocks wait for each other. All of them must be on the GPU at once, so there
// can never be more blocks than cores.

// Every block adds 1 to the counter and waits until all have. The acquire also empties the core's L1 cache, which does
// not notice what other cores write.
FN void meet(uint32_t *counter, uint32_t &target) {
    target += gridDim.x;
    __syncthreads();
    if (threadIdx.x == 0) {
        __nv_atomic_fetch_add(counter, 1u, __NV_ATOMIC_ACQ_REL, __NV_THREAD_SCOPE_DEVICE);
        while (int(__nv_atomic_load_n(counter, __NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_DEVICE) - target) < 0) {}
    }
    __syncthreads();
}

// The registers of a core are shared by its threads: 1024 of them get 64 each, 512 get 128. Launch bounds make the
// compiler keep to that. Unpacking weights for four tokens at once needs the larger share.
template <int NT> constexpr int threads = NT == 1 ? 1024 : 512;

template <int NT> __global__ void __launch_bounds__(threads<NT>, 1) run(const Op *ops, int first, int last, Pass p, uint32_t *counter, uint32_t count) {
    const bool timing = p.times && !blockIdx.x && !threadIdx.x;
    if (timing) p.times[first] = clock64();
    __shared__ float shared[threads<NT> * 4 + threads<NT> / 32 * 2];
    for (int n = first; n < last; n++) {
        const Op &op = ops[n];
        const int tokens = op.scoring ? p.scored : p.tokens;
        switch (op.kind) {
        case EMBED: share(tokens * WIDTH / 32, [&](int i) {
            const int at = i * 32 + lane();
            ((float *)op.out)[at] = place(uint32_t(((const uint16_t *)op.in)[at]) << 16); }); break;
        case MAT:
            if (op.format == NVFP4) matrix<Nvfp4, NT>(op, op.in, tokens);
            else if (op.format == MXFP8) matrix<Mxfp8, NT>(op, op.in, tokens);
            else matrix<Bf16, NT>(op, op.in, tokens);
            break;
        case NORM: norm(op, op.in + (op.scoring ? p.score_from * WIDTH : 0), tokens, shared); break;
        case ADD: share(tokens * WIDTH / 32, [&](int i) {
            const int at = i * 32 + lane();
            ((float *)op.out)[at] = op.in[at] + (op.in2 ? op.in2[at] : 0); }); break;
        case UPDATE: update(op, tokens); break;
        case CONVOLVE: convolve(op, p); break;
        case GDP: gdp(op, p); break;
        case GATE: gate(op, tokens); break;
        case KV_STORE: kv_store(op, p); break;
        case ATTENTION: attention(op, p, shared); break;
        case BEST: best(op, tokens); break;
        case PICK: pick(op, tokens); break;
        }
        if (op.wait && n + 1 < last) meet(counter, count);
        if (timing) p.times[n + 1] = clock64();
    }
}

static void check(cudaError_t e) {
    if (e == cudaSuccess) return;
    fprintf(stderr, "dory: %s\n", cudaGetErrorString(e));
    exit(1);
}

void launch(const Op *on_gpu, const Op *ops, int first, int last, const Pass &p, bool finish) {
    static const int cores = [] { int n; check(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0)); return n; }();
    static uint32_t *const counter = [] { uint32_t *c; check(cudaMalloc(&c, 4)); check(cudaMemset(c, 0, 4)); return c; }();
    static uint32_t count = 0;      // what the counter will be when this launch starts
    if (p.tokens == 1) run<1><<<cores, (threads<1>)>>>(on_gpu, first, last, p, counter, count);
    else run<4><<<cores, (threads<4>)>>>(on_gpu, first, last, p, counter, count);
    for (int n = first; n + 1 < last; n++) count += ops[n].wait * cores;
    check(cudaGetLastError());
    if (finish) check(cudaDeviceSynchronize());
}
