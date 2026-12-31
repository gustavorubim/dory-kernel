// Dory2.0 kernels. The maths is in docs/MODEL.md.
// A block of up to 1024 threads (32 warps of 32) runs on every GPU core. For each operation, a warp takes every n-th share of
// the work, so all kinds of operations are divided the same way.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include "shared.h"
#include <type_traits>

#define FN __device__ __forceinline__
#define UNROLL _Pragma("unroll")

FN int lane() { return threadIdx.x % 32; }
FN int warp() { return threadIdx.x / 32; }
FN int warps() { return blockDim.x / 32; }
FN float sum_lanes(float v, int lanes = 32) {       // adds up groups of 2, 4, 8, 16 or 32 neighbouring lanes
    for (int k = lanes / 2; k; k /= 2) v += __shfl_xor_sync(~0u, v, k);
    return v;
}
// Adds up N different sums at once. Lane l gets sum number l / (32 / N). At first every lane holds a part of all sums, and
// with each exchange it passes on the half that it won't get. That's 16 exchanges for 16 sums, where one by one takes 80.
template <int N, int STEP = 16> FN float sums_of_lanes(float *v) {
    const bool second = lane() & STEP;
    UNROLL for (int i = 0; i < (N + 1) / 2; i++) {
        const float keep = N > 1 && second ? v[i + N / 2] : v[i], give = N > 1 && !second ? v[i + N / 2] : v[i];
        v[i] = keep + __shfl_xor_sync(~0u, give, STEP);
    }
    if constexpr (STEP > 1) return sums_of_lanes<(N + 1) / 2, STEP / 2>(v); else return v[0];
}
FN void prefetch(const void *at) { asm volatile("prefetch.global.L1 [%0];" :: "l"(at)); }
FN float sigmoid(float x) { return 1 / (1 + expf(-x)); }

// The registers of a core are shared by its threads: 1024 of them get 64 each, 512 get 128. Launch bounds make the
// compiler keep to that. Unpacking weights for four tokens at once needs the larger share.
// Eight body tokens need extra registers. The drafter still needs one thread per feature.
template <int NT, bool CHOOSE = false> constexpr int threads = NT == 1 ? 1024 : NT == 8 && !CHOOSE ? 384 : 512;

// Calls work(i) for this warp's share of n pieces.
template <typename F> FN void share(int n, F work) {
    for (int i = blockIdx.x + gridDim.x * warp(); i < n; i += gridDim.x * warps()) work(i);
}

// ---------- number formats ----------
// Each reads N weights at a time. Small floats become a 32-bit float by moving their bits into place: up until the sign is
// in the top bit, and down again until the size is where it belongs, which fills the gap with copies of the sign. That gives
// the right value times a power of two, even for zero and the smallest numbers, because the GPU handles 32-bit floats below
// 2^-126 at full speed. PRE keeps the sums clear of that range, and POST puts the size right at the end.

FN float place(uint32_t bits) { return __uint_as_float(bits); }

// Reads weights without storing them in the core's L1 cache. A short pass reads them only once, and they would push out the
// inputs, which it reads again for every row.
FN uint2 stream_weight(const uint2 *p) {
    uint2 q;
    asm("ld.global.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(q.x), "=r"(q.y) : "l"(p));
    return q;
}
FN uint4 stream_weight(const uint4 *p) {
    uint4 q;
    asm("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w) : "l"(p));
    return q;
}
FN unsigned stream_weight(const unsigned *p) {
    unsigned q;
    asm("ld.global.L1::no_allocate.u32 %0, [%1];" : "=r"(q) : "l"(p));
    return q;
}
FN unsigned stream_weight(const unsigned char *p) {
    unsigned q;
    asm("ld.global.L1::no_allocate.u8 %0, [%1];" : "=r"(q) : "l"(p));
    return q;
}
template <typename T> FN T matrix_weight(const void *w, int i, bool reuse) {
    const T *p = static_cast<const T *>(w) + i;
    return reuse ? *p : stream_weight(p);
}

struct Nvfp4 {
    enum { N = 16, SHARE = 16 };        // weights per read, and columns per scale
    static constexpr float PRE = 0x1p100f, POST = 0x1p26f;
    uint2 bits;
    float scale;
    FN void load_unit(const void *w, int i) { bits.x = ((const uint32_t *)w)[i]; }
    FN Nvfp4() {}
    FN Nvfp4(const void *w, const void *s, int i, bool reuse) : bits(matrix_weight<uint2>(w, i, reuse)), scale(size(((const uint8_t *)s)[i])) {}
    FN static float size(uint32_t b) { return place(b << 20) * 0x1p120f; }
    FN float weight(int j) const { return place(int((j < 8 ? bits.x : bits.y) << (7 - j % 8) * 4) >> 6 & 0x81c00000); }
};

struct Mxfp8 {
    enum { N = 8, SHARE = 32 };
    static constexpr float PRE = 0x1p100f, POST = 0x1p20f;
    uint2 bits;
    float scale;
    FN void load_unit(const void *w, int i) { bits = ((const uint2 *)w)[i]; }
    FN Mxfp8() {}
    FN Mxfp8(const void *w, const void *s, int i, bool reuse) : bits(matrix_weight<uint2>(w, i, reuse)), scale(size(((const uint8_t *)s)[i / 4])) {}
    FN static float size(uint32_t b) { return place(b << 23); }
    FN float weight(int j) const { return place(int((j < 4 ? bits.x : bits.y) << (3 - j % 4) * 8) >> 4 & 0x87f00000); }
};

struct Bf16 {
    enum { N = 8 };
    static constexpr float PRE = 1, POST = 1;
    static constexpr float scale = 1;
    uint4 bits;
    FN Bf16() {}
    FN Bf16(const void *w, const void *, int i, bool reuse) : bits(matrix_weight<uint4>(w, i, reuse)) {}
    FN float weight(int j) const { return place((&bits.x)[j / 2] << (1 - j % 2) * 16 & 0xffff0000); }
};

// ---------- matrix multiply ----------
// y[token][row] = act(W[row] . x[token]) * mul[row] + add[token][row]

FN float finish(const Op &op, float o, int row, int at) {
    if (op.relu2) { o = fmaxf(o, 0); o *= o; }
    if (op.mul) o *= op.mul[row];
    if (op.add) o += op.add[at];
    return ((float *)op.out)[at] = o;
}

// The first of `jobs` equal jobs in a part that a core takes.
FN int first_job(const Part &p, int jobs, int core) { return int(fminf(jobs, fmaxf(0, ceilf((p.all * core / gridDim.x - p.before) / p.work * jobs)))); }

// A job is R rows times NT tokens. It is cut into pieces of 32 reads, one for each lane, so that lanes read neighbouring
// bytes. Every warp of a core takes the same number of consecutive pieces. Whole jobs would not do: there are only a few
// more or fewer than there are warps, and then most warps have nothing to do in the last round.
// If several warps share a job, they leave their sums in shared memory and one of them adds up, always in the same order.
template <typename F, int PASS> FN void matrix(const Op &op, int tokens, float *shared) {
    constexpr int NT = PASS == CHUNK ? 4 : PASS, R = PASS == 8 ? 8 : 4;  // decode always fits in one token group
    enum { WARPS = threads<NT> / 32, HALVES = (R * NT + 31) / 32, SUMS = R * NT / HALVES, EACH = 32 / SUMS, APART = SUMS / R };      // known to the compiler, or else it has to do real divisions
    const int reads = op.cols / F::N, across = (reads + 31) / 32, groups = op.rows / R;
    const int all = PASS == CHUNK ? groups * ((tokens + NT - 1) / NT) : groups;
    const Part part = PASS == CHUNK ? Part{} : op.part;
    const int top = first_job(part, all, blockIdx.x), pieces = (first_job(part, all, blockIdx.x + 1) - top) * across;
    if (!pieces) return;
    auto start = [&](int w) { return pieces < WARPS ? min(w, pieces) : pieces * w / WARPS; };
    const int from = start(warp()), to = start(warp() + 1);

    // A warp has at most two unfinished sums, those of its first job and of its last. A lane has one row of one token.
    const int r = lane() / EACH % R, t = lane() / EACH / R;
    const bool speaks = lane() % EACH == 0;     // the others have the same sum
    auto unfinished = [&](int w, bool begins, int h) -> float & { return shared[((w * 2 + begins) * HALVES + h) * SUMS + lane() / EACH]; };
    auto first_row = [&](int job) { return (PASS == CHUNK ? (top + job) % groups : top + job) * R; };
    auto first_token = [&](int job) { return PASS == CHUNK ? (top + job) / groups * NT : 0; };
    auto store = [&](int job, const float *sums) {
        const int row = first_row(job) + r;
        uint32_t rows = 0;
        UNROLL for (int h = 0; h < HALVES; h++) {
            float o = sums[h];
            const int token = first_token(job) + t + h * APART;
            const bool real = speaks && token < tokens;
            if (real) o = finish(op, o * (F::POST * op.scale), row, token * op.out_stride + row);
            if (op.live) rows |= __reduce_or_sync(~0u, real && o != 0 ? 1u << r : 0u);
        }
        if (op.live && lane() < R / 4) op.live[(row - r) / 4 + lane()] = rows >> lane() * 4 & 15;
    };

    float acc[NT][R] = {};
    for (int n = from; n < to; n++) {
        const int job = n / across, row = first_row(job);
        const int read = (n - job * across) * 32 + lane(), i = min(read, reads - 1);
        const float *x = op.in + first_token(job) * op.in_stride;
        const float pre = read < reads ? F::PRE : 0;
        constexpr int STEP = NT > 4 ? 4 : F::N;  // limit live inputs to four per token on wide passes
        F piece[R];
        UNROLL for (int r = 0; r < R; r++) piece[r] = F(op.w, op.s, (row + r) * reads + i, PASS == CHUNK);
        UNROLL for (int g = 0; g < F::N; g += STEP) {
            float in[NT][STEP];
            UNROLL for (int t = 0; t < NT; t++)
                UNROLL for (int j = 0; j < STEP; j += 4) *(float4 *)&in[t][j] = *(const float4 *)(x + t * op.in_stride + i * F::N + g + j);
            UNROLL for (int r = 0; r < R; r++) {
                const float scale = piece[r].scale * pre;
                UNROLL for (int j = 0; j < STEP; j++) {
                    const float exact = piece[r].weight(g + j) * scale;
                    UNROLL for (int t = 0; t < NT; t++) acc[t][r] += exact * in[t][j];
                }
            }
        }
        if (n + 1 < to && n + 1 < (job + 1) * across) continue;
        float mine[HALVES];
        UNROLL for (int h = 0; h < HALVES; h++) mine[h] = sums_of_lanes<SUMS>(acc[h * APART]);
        UNROLL for (int t = 0; t < NT; t++)
            UNROLL for (int r = 0; r < R; r++) acc[t][r] = 0;
        const bool begins = from <= job * across;
        if (begins && (job + 1) * across <= to) store(job, mine);
        else if (speaks) UNROLL for (int h = 0; h < HALVES; h++) unfinished(warp(), begins, h) = mine[h];
    }
    __syncthreads();
    // The second warp of a shared job adds up.
    const int job = from / across;
    if (from % across && start(warp() - 1) <= job * across) {
        float o[HALVES] = {};
        for (int w = warp() - 1; w < WARPS && start(w) < (job + 1) * across; w++)
            UNROLL for (int h = 0; h < HALVES; h++) o[h] += unfinished(w, w == warp() - 1, h);
        store(job, o);
    }
    __syncthreads();        // the next operation may use the shared memory too
}

// ---------- skipping zeros ----------
// Most inputs of the MLP's second matrix are exactly zero, and a zero makes a whole column of weights irrelevant. The
// matrix is stored by column, so those columns are never read. Each core takes its share of the other columns, with all
// their rows, and gather() adds up what the cores found. Dividing the rows instead would save that step, but then every
// core needs all of the inputs and a small piece of every column, and the way from the L2 cache to the cores is too slow.

// The row of entry m of unit u, in the order that turn() stores them. A unit is 8 rows.
FN int turned_row(int u, int m) { return u / 2 * 16 + u % 2 * 4 + m / 2 + m % 2 * 8; }

enum { NEAR = 176 };             // where they are in shared memory. The list before them has room for 288 of the 12288 columns
template <int NT> FN int list_columns(const Op &op, int tokens, float *shared) {
    enum { EACH = FFN / threads<NT> };
    int *count = (int *)shared;
    uint16_t *list = (uint16_t *)(count + 32);          // the columns that this core takes
    float *near = shared + NEAR;                        // and their inputs, all tokens of a column together

    // Number all columns that matter, and list those from lo to hi. A thread looks at EACH / 4 bytes, so EACH columns.
    auto place_of = [&](int j) { return warp() * 32 * (EACH / 4) + j * 32 + lane(); };
    uint32_t own = 0, live[EACH];
    UNROLL for (int j = 0; j < EACH / 4; j++) own |= uint32_t(op.live[place_of(j)]) << j * 4;
    int found = 0;
    UNROLL for (int j = 0; j < EACH; j++) { live[j] = __ballot_sync(~0u, own >> j & 1); found += __popc(live[j]); }
    if (lane() == 0) count[warp()] = found;
    __syncthreads();
    int at = 0, total = 0;
    for (int k = 0; k < warps(); k++) { if (k < warp()) at += count[k]; total += count[k]; }
    const int lo = total * blockIdx.x / gridDim.x, n = total * (blockIdx.x + 1) / gridDim.x - lo;
    UNROLL for (int j = 0; j < EACH; j++) {
        const int number = at + __popc(live[j] & ((1u << lane()) - 1)) - lo;
        if ((own >> j & 1) && number >= 0 && number < n) list[number] = place_of(j / 4) * 4 + j % 4;
        at += __popc(live[j]);
    }
    __syncthreads();
    for (int j = threadIdx.x; j < n * NT; j += threads<NT>) near[j] = j % NT < tokens ? op.in[j % NT * op.in_stride + list[j / NT]] : 0;
    __syncthreads();
    return n;
}

template <typename F, int NT> FN void skip_zeros(const Op &op, float *shared, int n) {
    enum { UNITS = WIDTH / 8, SPAN = UNITS / 32, SETS = threads<NT> / 32 / SPAN, AHEAD = NT == 1 ? 2 : NT == 4 ? 6 : 4, FOURS = (NT + 3) / 4 };
    const uint16_t *list = (const uint16_t *)((const int *)shared + 32);
    const float *near = shared + NEAR;
    // SPAN warps cover all rows, 8 per lane. With 1024 threads there are two such sets, which share the columns.
    const int set = warp() / SPAN, u = threadIdx.x % UNITS;
    float acc[NT][8];
    UNROLL for (int t = 0; t < NT; t++)
        UNROLL for (int m = 0; m < 8; m++) acc[t][m] = 0;
    if (set < SETS)
        for (int k = set; k < n; k += SETS * AHEAD) {
            F piece[AHEAD];
            uint2 s[AHEAD];
            float4 x[AHEAD][FOURS];
            UNROLL for (int a = 0; a < AHEAD; a++) {
                const int at = k + a * SETS, c = list[at < n ? at : k];
                piece[a].load_unit(op.w, c * UNITS + u);
                s[a] = ((const uint2 *)op.s)[c / F::SHARE * UNITS + u];
                UNROLL for (int q = 0; q < FOURS; q++) x[a][q] = at >= n ? float4{} : NT == 1 ? float4{near[at]} : ((const float4 *)near)[at * FOURS + q];
            }
            UNROLL for (int a = 0; a < AHEAD; a++)
                UNROLL for (int m = 0; m < 8; m++) {
                    const float exact = piece[a].weight(m) * F::size((m < 4 ? s[a].x : s[a].y) >> m % 4 * 8 & 255) * F::PRE;
                    UNROLL for (int t = 0; t < NT; t++) acc[t][m] += exact * (&x[a][t / 4].x)[t % 4];
                }
        }
    if (SETS > 1) {
        __syncthreads();    // reuse the list for partial sums
        if (set == 1) UNROLL for (int m = 0; m < 8; m++) shared[u * 8 + m] = acc[0][m];
        __syncthreads();
        if (set == 0) UNROLL for (int m = 0; m < 8; m++) acc[0][m] += shared[u * 8 + m];
    }
    // The barrier before gather protects shared memory.
    // Neighbouring lanes write neighbouring numbers. If each lane wrote its 8 in a row, this would take 7 times as long.
    float *mine = (float *)op.state + blockIdx.x * SCORED * WIDTH + warp() % SPAN * 256 + lane();
    if (set == 0)
        UNROLL for (int t = 0; t < NT; t++)
            UNROLL for (int m = 0; m < 8; m++) mine[t * WIDTH + m * 32] = acc[t][m] * (F::POST * op.scale);
}

// Adds up the results of all cores.
FN void gather(const Op &op, int tokens) {
    enum { AHEAD = 16 };
    share(tokens * WIDTH / 32, [&](int i) {
        const int n = (i * 32 + lane()) % WIDTH, t = i / (WIDTH / 32), row = turned_row(n / 256 * 32 + lane(), n / 32 % 8);
        float sum = 0;
        for (int from = 0; from < gridDim.x; from += AHEAD) {
            float v[AHEAD];
            UNROLL for (int j = 0; j < AHEAD; j++) v[j] = from + j < gridDim.x ? op.in[((from + j) * SCORED + t) * WIDTH + n] : 0;
            UNROLL for (int j = 0; j < AHEAD; j++) sum += v[j];
        }
        finish(op, sum, row, t * op.out_stride + row);
    });
}

// ---------- many tokens: tensor cores ----------
// One instruction multiplies 16 rows x 16 columns by 16 columns x 8 tokens, in 16-bit floats, and adds up in 32 bits.
// The weights fit in 16 bits exactly, even times their block's scale. The inputs are split in two halves, the rounded value
// and what rounding lost, so nothing that matters is lost. A lane holds rows i and i + 8, columns 2j, 2j + 1, 2j + 8 and
// 2j + 9, and token i or tokens 2j and 2j + 1, where i = lane / 4 and j = lane % 4.

struct alignas(16) Halves { uint2 value, lost; };      // a lane's share of 8 tokens x 16 columns, read in one piece

// What rounding lost is multiplied by this, to keep small numbers in range. It is as large as it can be: a scaled input is
// below 2^15, so rounding it loses at most 8, and the weights stay below 28. After BATCH tiles, which are 64 columns, the
// 16-bit sums are at most 64 * 8 * LOST * 28 = 57,344, and they can hold 65,504.
constexpr float LOST = 4;

FN void multiply(float4 &sum, const uint4 &w, const uint2 &x) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(sum.x), "+f"(sum.y), "+f"(sum.z), "+f"(sum.w) : "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w), "r"(x.x), "r"(x.y));
}
// The same, but it adds up in 16 bits, which takes half as long. That is good enough for what rounding lost.
FN void multiply(uint2 &sum, const uint4 &w, const uint2 &x) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(sum.x), "+r"(sum.y) : "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w), "r"(x.x), "r"(x.y));
}
FN float2 widen(uint32_t v) { return __half22float2(*(const __half2 *)&v); }
FN uint32_t times(uint32_t a, uint32_t b) {
    const __half2 v = __hmul2(*(const __half2 *)&a, *(const __half2 *)&b);
    return *(const uint32_t *)&v;
}

// Splits the inputs. A block takes 8 tokens. Each token is first scaled by a power of two that puts its largest value
// near the top of the 16-bit range. The factors that undo this are stored behind the halves.
static_assert(sizeof(Halves) == 16 && alignof(Halves) == 16);
FN int half_index(const Op &op, int group, int tile = 0) { return (group * (op.cols / 16) + tile) * 32; }
FN void split(const Op &op, int tokens, float *shared) {
    enum { AHEAD = 16, TILES = 4 };      // how many numbers, or groups of 16 columns, a lane asks for before it waits
    float *undo = (float *)((Halves *)op.out + half_index(op, CHUNK / 8));
    for (int g = blockIdx.x; g < (tokens + 7) / 8; g += gridDim.x) {
        // Each warp looks for the largest value in its part of one token.
        const float *whole = op.in + size_t(g * 8 + warp() % 8) * op.in_stride;
        float most = 0;
        for (int from = warp() / 8 * 32 + lane(); g * 8 + warp() % 8 < tokens && from < op.cols; from += warps() * 4 * AHEAD) {
            float v[AHEAD];
            UNROLL for (int k = 0; k < AHEAD; k++) { const int c = from + k * warps() * 4; v[k] = c < op.cols ? whole[c] : 0; }
            UNROLL for (int k = 0; k < AHEAD; k++) most = fmaxf(most, fabsf(v[k]));
        }
        for (int k = 16; k; k /= 2) most = fmaxf(most, __shfl_xor_sync(~0u, most, k));
        __syncthreads();
        if (lane() == 0) shared[warp()] = most;
        __syncthreads();
        const int i = lane() / 4, j = lane() % 4, token = g * 8 + i;
        const float *x = op.in + size_t(token) * op.in_stride;
        const bool real = token < tokens;
        most = 0;
        for (int k = i; k < warps(); k += 8) most = fmaxf(most, shared[k]);
        const int up = most > 0 ? 14 - ilogbf(most) : 0;
        const float scale = ldexpf(1, up);
        if (warp() == 0 && j == 0) undo[token] = ldexpf(1, -up);
        for (int from = warp(); from < op.cols / 16; from += warps() * TILES) {
            float2 v[TILES][2];
            UNROLL for (int n = 0; n < TILES; n++)
                UNROLL for (int k = 0; k < 2; k++)
                    v[n][k] = real && from + n * warps() < op.cols / 16 ? *(const float2 *)&x[(from + n * warps()) * 16 + k * 8 + j * 2] : float2{0, 0};
            UNROLL for (int n = 0; n < TILES; n++) {
                if (from + n * warps() >= op.cols / 16) break;
                __half2 value[2], lost[2];
                UNROLL for (int k = 0; k < 2; k++) {
                    const float2 a = {v[n][k].x * scale, v[n][k].y * scale};
                    value[k] = __floats2half2_rn(a.x, a.y);
                    const float2 back = __half22float2(value[k]);
                    lost[k] = __floats2half2_rn((a.x - back.x) * LOST, (a.y - back.y) * LOST);
                }
                ((Halves *)op.out)[half_index(op, g, from + n * warps()) + lane()] = {{*(uint32_t *)&value[0], *(uint32_t *)&value[1]}, {*(uint32_t *)&lost[0], *(uint32_t *)&lost[1]}};
            }
        }
        __syncthreads();
    }
}

// How a lane loads its 2 x 4 weights of a 16 x 16 tile, and unpacks them into 16-bit floats, again by moving their bits.
// `row` and row + 8 are its rows. There are two versions: for matrices stored by row, and by column.
// `size` makes two copies of a block's scale, as a power of two that is right for 16 bits, and `post` corrects for it.
// FP8 scales are measured from the largest one, `top`. Nothing is lost if none is more than 2^11 times smaller.
struct Nvfp4Tile {
    FN static float post(const Op &op) { return 0x1p7f * op.scale; }
    FN static uint32_t size(const Op &op, uint32_t b) { return times(b * 0x00800080u, 0x78007800u); }
    FN static uint32_t two(uint32_t b) { return (b & 7) << 9 | (b & 8) << 12 | (b & 0x70) << 21 | (b & 0x80) << 24; }
    FN static uint4 load(const Op &op, int row, int b, int j) {
        const uint2 *q = (const uint2 *)op.w + row * (op.cols / 16) + b, u = q[0], v = q[8 * (op.cols / 16)];
        return {u.x >> j * 8, v.x >> j * 8, u.y >> j * 8, v.y >> j * 8};
    }
    FN static uint4 unpack(uint4 q) { return {two(q.x), two(q.y), two(q.z), two(q.w)}; }
    FN static uint2 scales(const Op &op, int row, int b) {
        const uint8_t *s = (const uint8_t *)op.s + row * (op.cols / 16) + b;
        return {s[0], s[8 * (op.cols / 16)]};
    }
};
struct Mxfp8Tile {
    FN static float post(const Op &op) { return ldexpf(1, op.top - 123); }
    FN static uint32_t size(const Op &op, uint32_t b) { return (b + 19 - op.top) * 0x04000400u; }
    FN static uint32_t two(uint32_t b) { return (b & 0x7f) << 7 | (b & 0x80) << 8 | (b & 0x7f00) << 15 | (b & 0x8000) << 16; }
    FN static uint4 load(const Op &op, int row, int b, int j) {
        const uint16_t *q = (const uint16_t *)op.w + row * (op.cols / 2) + b * 8 + j, *v = q + 8 * (op.cols / 2);
        return {q[0], v[0], q[4], v[4]};
    }
    FN static uint4 unpack(uint4 q) { return {two(q.x), two(q.y), two(q.z), two(q.w)}; }
    FN static uint2 scales(const Op &op, int row, int b) {
        const uint8_t *s = (const uint8_t *)op.s + row * (op.cols / 32) + b / 2;
        return {s[0], s[8 * (op.cols / 32)]};
    }
};
// By column, one read holds both rows of a column.
template <typename F> FN uint2 turned_scales(const Op &op, int row, int b) {
    const uint32_t s = ((const uint16_t *)op.s)[(b * 16 / F::SHARE) * (op.rows / 2) + row / 16 * 8 + row % 16];
    return {s & 255, s >> 8};
}
template <typename T> FN uint4 turned_load(const Op &op, int row, int b, int j) {
    const T *q = (const T *)op.w + (b * 16 + j * 2) * (op.rows / 2) + row / 16 * 8 + row % 16;
    return {q[0], q[op.rows / 2], q[8 * (op.rows / 2)], q[9 * (op.rows / 2)]};
}
struct Nvfp4Turned : Nvfp4Tile {
    FN static uint4 load(const Op &op, int row, int b, int j) { return turned_load<uint8_t>(op, row, b, j); }
    FN static uint4 unpack(uint4 q) { return {two((q.x & 15) | q.y << 4), two(q.x >> 4 | (q.y & 240)), two((q.z & 15) | q.w << 4), two(q.z >> 4 | (q.w & 240))}; }
    FN static uint2 scales(const Op &op, int row, int b) { return turned_scales<Nvfp4>(op, row, b); }
};
struct Mxfp8Turned : Mxfp8Tile {
    FN static uint4 load(const Op &op, int row, int b, int j) { return turned_load<uint16_t>(op, row, b, j); }
    FN static uint4 unpack(uint4 q) { return {two((q.x & 255) | q.y << 8), two(q.x >> 8 | (q.y & 0xff00)), two((q.z & 255) | q.w << 8), two(q.z >> 8 | (q.w & 0xff00))}; }
    FN static uint2 scales(const Op &op, int row, int b) { return turned_scales<Mxfp8>(op, row, b); }
};

// A warp takes 16 rows and 8 * GROUPS tokens. It asks for BATCH tiles before it computes, because it would otherwise spend
// most of its time waiting for memory. The warps of a block take different rows and the same tokens, so that one read of
// the inputs from the L2 cache serves them all. They only find it in the L1 cache if they come by soon enough, so they
// wait for each other every STEP tiles. Otherwise they drift apart, and a large matrix can take 1.5 times as long.
// It is compiled as a function of its own. Inside the big kernel, any change elsewhere could make it a third slower.
template <typename F> __device__ __noinline__ void tiles(const Op &op, int tokens) {
    enum { GROUPS = 4, BATCH = 4, STEP = 128 };
    const int parts = (tokens + 8 * GROUPS - 1) / (8 * GROUPS), i = lane() / 4, j = lane() % 4;
    const Halves *x = (const Halves *)op.halves;
    const float *undo = (const float *)(x + half_index(op, CHUNK / 8));
    const int strips = op.rows / 16, all = strips * parts;
    const int end = all * (blockIdx.x + 1) / gridDim.x;
    for (int from = all * blockIdx.x / gridDim.x; from < end; from += warps()) {
        const int n = from + warp();
        const bool idle = n >= end;
        const int row = n % strips * 16 + i, group = n / strips * GROUPS;
        float4 acc[GROUPS];
        UNROLL for (int g = 0; g < GROUPS; g++) acc[g] = {0, 0, 0, 0};
        for (int b = 0; b < op.cols / 16; b += BATCH) {
            if (b % STEP == 0) __syncthreads();
            if (idle) continue;
            uint4 q[BATCH];
            uint2 s[BATCH];
            Halves h[BATCH][GROUPS];
            UNROLL for (int k = 0; k < BATCH; k++) {
                q[k] = F::load(op, row, b + k, j);
                s[k] = F::scales(op, row, b + k);
                UNROLL for (int g = 0; g < GROUPS; g++) h[k][g] = x[half_index(op, group + g, b + k) + lane()];
            }
            uint2 low[GROUPS];
            UNROLL for (int g = 0; g < GROUPS; g++) low[g] = {0, 0};
            UNROLL for (int k = 0; k < BATCH; k++) {
                const uint4 v = F::unpack(q[k]);
                const uint32_t top = F::size(op, s[k].x), bottom = F::size(op, s[k].y);
                const uint4 w = {times(v.x, top), times(v.y, bottom), times(v.z, top), times(v.w, bottom)};
                UNROLL for (int g = 0; g < GROUPS; g++) multiply(low[g], w, h[k][g].lost);
                UNROLL for (int g = 0; g < GROUPS; g++) multiply(acc[g], w, h[k][g].value);
            }
            UNROLL for (int g = 0; g < GROUPS; g++) {
                const float2 a = widen(low[g].x), b = widen(low[g].y);
                acc[g] = {acc[g].x + a.x * (1 / LOST), acc[g].y + a.y * (1 / LOST), acc[g].z + b.x * (1 / LOST), acc[g].w + b.y * (1 / LOST)};
            }
        }
        UNROLL for (int g = 0; g < GROUPS; g++)
            UNROLL for (int k = 0; k < 4; k++) {
                const int token = (group + g) * 8 + j * 2 + k % 2, r = row + k / 2 * 8;
                if (token >= tokens || idle) continue;
                const float o = (k == 0 ? acc[g].x : k == 1 ? acc[g].y : k == 2 ? acc[g].z : acc[g].w) * F::post(op) * undo[token];
                finish(op, o, r, token * op.out_stride + r);
            }
    }
}

// ---------- five to eight tokens: tensor cores as well ----------
// With eight tokens, ordinary arithmetic takes longer than reading 4-bit weights. But few tokens don't pay for an operation of
// its own that splits the inputs, because all cores would have to wait for it. So each core looks for the largest value of
// a token itself, and each warp splits the inputs as it reads them.
// A piece is 16 rows x 512 columns. The lanes read 256 neighbouring bytes of a row at once, as matrix() does: memory delivers
// 64 or more, and with 8 rows per instruction it took twice as long. But a tensor core wants 8 pairs of rows in the 8 groups
// of 4 lanes. So the groups then swap their weights, like a matrix is turned: 3 exchanges, each with half of the weights.
// After that a lane has 8 x 16 columns of rows i and i + 8, and uses 4 of them per instruction. That is not their order in
// memory, but it is the same for weights and inputs, and that's enough. So a pair can be two weights whose bits are 16 places
// apart, and one shift moves both to where they belong: columns c and c + 4.
FN uint32_t pair_of(uint32_t q, int n) { return ((n < 3 ? q << (9 - 4 * n) : q >> 3) & 0x0e000e00) | (q << (12 - 4 * n) & 0x80008000); }

template <int NT> FN void wide_matrix(const Op &op, int tokens, float *shared) {
    enum { WARPS = threads<NT> / 32, COLS = 512, ACROSS = WIDTH / COLS, LINE = WIDTH / 2, SCALES = WIDTH / 16 };
    // A core takes a number of rows that is a multiple of 4. Its last strip of 16 may have fewer.
    const int lo = first_job(op.part, op.rows / 4, blockIdx.x) * 4, hi = first_job(op.part, op.rows / 4, blockIdx.x + 1) * 4;
    if (lo == hi) return;
    const int i = lane() / 4, j = lane() % 4;
    const char *weights = (const char *)op.w + lane() * 8, *scales = (const char *)op.s;     // or else they are read again for each piece
    const float *in = op.in + min(i, NT - 1) * op.in_stride + j * 16;

    // The size of each token: a warp looks at every WARPS-th group of 128 columns of all of them.
    uint32_t *sizes = (uint32_t *)shared, most[NT];
    UNROLL for (int t = 0; t < NT; t++) most[t] = 0;
    for (int c = warp() * 128 + lane() * 4; c < WIDTH; c += WARPS * 128) {
        float4 v[NT];
        UNROLL for (int t = 0; t < NT; t++) v[t] = *(const float4 *)(op.in + t * op.in_stride + c);
        UNROLL for (int t = 0; t < NT; t++) most[t] = max(most[t], uint32_t(__float_as_int(fmaxf(fmaxf(fabsf(v[t].x), fabsf(v[t].y)), fmaxf(fabsf(v[t].z), fabsf(v[t].w))))));
    }
    UNROLL for (int t = 0; t < NT; t++) most[t] = __reduce_max_sync(~0u, most[t]);
    if (lane() < NT) sizes[warp() * 8 + lane()] = most[lane()];
    __syncthreads();
    // 2^up puts the largest value between 2^14 and 2^15.
    auto up = [&](int t) { uint32_t m = 0; UNROLL for (int w = 0; w < WARPS; w++) m = max(m, sizes[w * 8 + min(t, NT - 1)]); return m ? 14 + 127 - int(m >> 23) : 0; };
    const float scale = place((127 + up(i)) << 23), undo[2] = {place((127 - up(j * 2)) << 23), place((127 - up(j * 2 + 1)) << 23)};
    __syncthreads();

    const int pieces = (hi - lo + 15) / 16 * ACROSS;
    auto start = [&](int w) { return pieces < WARPS ? min(w, pieces) : pieces * w / WARPS; };
    const int from = start(warp()), to = start(warp() + 1);
    // A warp has at most two unfinished sums, those of its first strip and of its last. See matrix().
    auto unfinished = [&](int w, bool begins) -> float4 & { return ((float4 *)shared)[(w * 2 + begins) * 32 + lane()]; };
    // A lane has rows i and i + 8 of tokens 2j and 2j + 1.
    auto store = [&](int strip, const float4 &sum) {
        uint32_t rows = 0;
        UNROLL for (int k = 0; k < 4; k++) {
            const int token = j * 2 + k % 2, r = i + k / 2 * 8, row = lo + strip * 16 + r;
            if (token >= tokens || row >= hi) continue;
            if (finish(op, (&sum.x)[k] * Nvfp4Tile::post(op) * undo[k % 2], row, token * op.out_stride + row) != 0) rows |= 1u << r;
        }
        if (!op.live) return;
        rows = __reduce_or_sync(~0u, rows);
        if (lane() < 4 && lo + strip * 16 + lane() * 4 < hi) op.live[lo / 4 + strip * 4 + lane()] = rows >> lane() * 4 & 15;
    };

    float4 acc = {};
    for (int n = from; n < to; n++) {
        const int strip = n / ACROSS, first = lo + strip * 16, left = n % ACROSS * COLS;
        const char *w = weights + size_t(first) * LINE + left / 2, *s = scales + (first + i) * SCALES + left / 16;
        uint2 raw[16];
        uint4 size[2][2];               // 32 scales for each of the two rows
        UNROLL for (int r = 0; r < 16; r += 4)
            if (first + r < hi) UNROLL for (int k = 0; k < 4; k++) raw[r + k] = stream_weight((const uint2 *)(w + (r + k) * LINE));
            else UNROLL for (int k = 0; k < 4; k++) raw[r + k] = {0, 0};
        UNROLL for (int h = 0; h < 2; h++) UNROLL for (int k = 0; k < 2; k++)
            size[h][k] = first + i + h * 8 < hi ? *(const uint4 *)(s + h * 8 * SCALES + k * 16) : uint4{0, 0, 0, 0};
        UNROLL for (int b = 4; b; b /= 2) {
            const bool second = i & b;
            UNROLL for (int r = 0; r < 16; r++) {
                if (r & b) continue;
                const uint2 give = second ? raw[r] : raw[r + b];
                const uint2 got = {__shfl_xor_sync(~0u, give.x, b * 4), __shfl_xor_sync(~0u, give.y, b * 4)};
                if (second) raw[r] = got; else raw[r + b] = got;
            }
        }
        uint2 low = {0, 0};             // what rounding lost, times the weights
        const float4 *x = (const float4 *)(in + left);
        UNROLL for (int k = 0; k < 8; k++) {        // 64 columns each
            float4 v[4];
            UNROLL for (int m = 0; m < 4; m++) v[m] = x[k * 16 + m];
            const uint32_t top = Nvfp4Tile::size(op, (&size[0][k / 4].x)[k % 4] >> j * 8 & 255), bottom = Nvfp4Tile::size(op, (&size[1][k / 4].x)[k % 4] >> j * 8 & 255);
            uint32_t value[2], lost[2];
            uint4 q;
            UNROLL for (int p = 0; p < 8; p++) {
                const int c = p / 4 * 8 + p % 4;
                const float a = (&v[0].x)[c] * scale, b = (&v[0].x)[c + 4] * scale;
                const __half2 near = __floats2half2_rn(a, b);
                const float2 back = __half22float2(near);
                const __half2 rest = __floats2half2_rn(a - back.x, b - back.y);
                value[p % 2] = *(const uint32_t *)&near;
                lost[p % 2] = *(const uint32_t *)&rest;
                (&q.x)[p % 2 * 2] = times(pair_of(p < 4 ? raw[k].x : raw[k].y, p % 4), top);
                (&q.x)[p % 2 * 2 + 1] = times(pair_of(p < 4 ? raw[k + 8].x : raw[k + 8].y, p % 4), bottom);
                if (p % 2 == 0) continue;
                multiply(low, q, {lost[0], lost[1]});
                multiply(acc, q, {value[0], value[1]});
            }
            if (k % 4 < 3) continue;    // more than 256 columns might not fit in 16 bits
            const float2 e = widen(low.x), f = widen(low.y);
            acc = {acc.x + e.x, acc.y + e.y, acc.z + f.x, acc.w + f.y};
            low = {0, 0};
        }
        if (n + 1 < to && n + 1 < (strip + 1) * ACROSS) continue;
        const bool begins = from <= strip * ACROSS;
        if (begins && (strip + 1) * ACROSS <= to) store(strip, acc);
        else unfinished(warp(), begins) = acc;
        acc = {};
    }
    __syncthreads();
    const int strip = from / ACROSS;        // the second warp of a shared strip adds up
    if (from % ACROSS && start(warp() - 1) <= strip * ACROSS) {
        float4 sum = {};
        for (int w = warp() - 1; w < WARPS && start(w) < (strip + 1) * ACROSS; w++) {
            const float4 a = unfinished(w, w == warp() - 1);
            sum = {sum.x + a.x, sum.y + a.y, sum.z + a.z, sum.w + a.w};
        }
        store(strip, sum);
    }
    __syncthreads();
}

// ---------- the small kernels ----------

// A read takes about 1,000 cycles, but a thread can have many on their way. So these all read everything first.

// The output head gives each lane 32 consecutive columns, which it reads 4 at a time. In the normal order the lanes would
// read from 32 different cache lines, and that takes longer than reading the weights. So it gets a copy in which column
// 32 b + 4 j + m is next to that of the next block: [b / 32][j][b % 32][m].
FN int spread(int c) { return c / 1024 * 1024 + c / 4 % 8 * 128 + c / 32 % 32 * 4 + c % 4; }

// y = x / rms(x) * mul + add + in2 * mix. A whole block per token.
template <int THREADS> FN void norm(const Op &op, const float *x, int tokens, float *shared) {
    enum { EACH = WIDTH / THREADS };
    float mul[EACH], add[EACH], mix[EACH], in[EACH], in2[EACH];
    UNROLL for (int j = 0; j < EACH; j++) {
        const int i = threadIdx.x + j * THREADS;
        mul[j] = op.mul[i]; add[j] = op.add ? op.add[i] : 0; mix[j] = op.mix ? op.mix[i] : 0;
    }
    for (int t = blockIdx.x; t < tokens; t += gridDim.x) {
        const int at = t * WIDTH + threadIdx.x;
        float sum = 0;
        UNROLL for (int j = 0; j < EACH; j++) { in[j] = x[at + j * THREADS]; in2[j] = op.mix ? op.in2[at + j * THREADS] : 0; }
        UNROLL for (int j = 0; j < EACH; j++) sum += in[j] * in[j];
        sum = sum_lanes(sum);
        __syncthreads();
        if (lane() == 0) shared[warp()] = sum;
        __syncthreads();
        const float inv = rsqrtf(sum_lanes(lane() < warps() ? shared[lane()] : 0) / WIDTH + 1e-5f);
        UNROLL for (int j = 0; j < EACH; j++) ((float *)op.out)[at + j * THREADS] = in[j] = in[j] * inv * mul[j] + add[j] + in2[j] * mix[j];
        if (op.state)           // for the output head
            UNROLL for (int j = 0; j < EACH; j++) ((float *)op.state)[t * WIDTH + spread(threadIdx.x + j * THREADS)] = in[j];
    }
}

// Causal convolution over the last 4 tokens, then SiLU, in place. A thread per channel walks through time.
template <int AHEAD> FN void convolve(const Op &op, const Pass &p) {
    float *x = (float *)op.out, *hist = (float *)op.state;
    share(CONV / 32, [&](int i) {
        const int c = i * 32 + lane();
        float a = hist[(p.pos + RING - 3) % RING * CONV + c], b = hist[(p.pos + RING - 2) % RING * CONV + c];
        float d = hist[(p.pos + RING - 1) % RING * CONV + c];
        const float4 k = ((const float4 *)op.w)[c];
        for (int from = 0; from < p.tokens; from += AHEAD) {
            float now[AHEAD];
            UNROLL for (int n = 0; n < AHEAD; n++) now[n] = from + n < p.tokens ? x[(from + n) * CONV + c] : 0;
            UNROLL for (int n = 0; n < AHEAD; n++) {
                const int t = from + n;
                if (t >= p.tokens) break;
                const float y = k.x * a + k.y * b + k.z * d + k.w * now[n];
                x[t * CONV + c] = y * sigmoid(y);
                a = b; b = d; d = now[n];
                if (t + RING >= p.tokens) hist[(p.pos + t) % RING * CONV + c] = now[n];
            }
        }
    });
}

// The recurrent state, 96 heads of 32 x 64. A warp takes 4 rows of a head, and 8 lanes share the 64 columns of each. With half
// as many warps, each takes 8 rows, because the steps depend on each other: a second turn would take as long as the first.
template <int NT> FN void gdp(const Op &op, const Pass &p) {
    enum { SETS = 1024 / threads<NT>, PER_HEAD = VDIM / 4 / SETS };
    share(VHEADS * PER_HEAD, [&](int i) {
        const int head = i / PER_HEAD, row = i % PER_HEAD * 4 * SETS + lane() / 8, part = lane() % 8, khead = head / (VHEADS / KHEADS);
        float *state = (float *)op.state + (head * VDIM + row) * KDIM + part * 8;
        const float bias = op.add[head], rate = op.mul[head];
        float S[SETS][8];
        UNROLL for (int n = 0; n < SETS; n++) UNROLL for (int j = 0; j < 8; j++) S[n][j] = state[n * 4 * KDIM + j];
        // Takes in token t of x. What the state then answers to its query ends up in have.
        float have[SETS];
        auto step = [&](const float *x, const float *decays, const float *opens, int t) {
            x += t * CONV;
            const float *key = x + 9216 + khead * KDIM + part * 8;
            float k[STEPS + 1][8], v[SETS][STEPS], open[STEPS];       // the last key is the query
            UNROLL for (int m = 0; m <= STEPS; m++)
                UNROLL for (int j = 0; j < 8; j++) k[m][j] = key[m * KHEADS * KDIM + j];
            UNROLL for (int n = 0; n < SETS; n++) UNROLL for (int m = 0; m < STEPS; m++) v[n][m] = x[m * WIDTH + head * VDIM + row + n * 4];
            UNROLL for (int m = 0; m < STEPS; m++) { open[m] = opens[(t * STEPS + m) * VHEADS + head]; }
            const float z = decays[t * VHEADS + head] + bias;
            const float decay = expf(-rate * (fmaxf(z, 0) + log1pf(expf(-fabsf(z)))));
            UNROLL for (int n = 0; n < SETS; n++) UNROLL for (int j = 0; j < 8; j++) S[n][j] *= decay;
            // have = S . k / |k|, and inv = 1 / |k|.
            float inv;
            auto along = [&](const float *k) {
                float kk = 0, sk[SETS] = {};
                UNROLL for (int j = 0; j < 8; j++) { kk += k[j] * k[j]; UNROLL for (int n = 0; n < SETS; n++) sk[n] += S[n][j] * k[j]; }
                inv = rsqrtf(sum_lanes(kk, 8) + 1e-6f);
                UNROLL for (int n = 0; n < SETS; n++) have[n] = sum_lanes(sk[n], 8) * inv;
            };
            UNROLL for (int m = 0; m < STEPS; m++) {
                along(k[m]);
                const float gate = sigmoid(open[m]);
                UNROLL for (int n = 0; n < SETS; n++) {
                    const float step = (v[n][m] - have[n]) * inv * gate;
                    UNROLL for (int j = 0; j < 8; j++) S[n][j] += step * k[m][j];
                }
            }
            along(k[STEPS]);
        };
        const float *kept = (const float *)op.kept;
        for (int t = 1; t <= p.replayed; t++) step(kept, kept + FEW * CONV, kept + FEW * (CONV + VHEADS), t);
        for (int t = 0; t < p.tokens; t++) {
            step(op.in, op.in2, op.in3, t);
            if (part == 0) UNROLL for (int n = 0; n < SETS; n++) ((float *)op.out)[t * WIDTH + head * VDIM + row + n * 4] = have[n] * 0.125f;
            if (t + 1 == p.stored) UNROLL for (int n = 0; n < SETS; n++) UNROLL for (int j = 0; j < 8; j++) state[n * 4 * KDIM + j] = S[n][j];
        }
    });
}

// Keeps the inputs of the recurrent state for the next pass.
FN void keep(const Op &op, int tokens) {
    float *to = (float *)op.out;
    share(tokens * CONV / 32, [&](int i) { to[i * 32 + lane()] = op.in[i * 32 + lane()]; });
    share(tokens * VHEADS / 32, [&](int i) { to[FEW * CONV + i * 32 + lane()] = op.in2[i * 32 + lane()]; });
    share(tokens * STEPS * VHEADS / 32, [&](int i) { to[FEW * (CONV + VHEADS) + i * 32 + lane()] = op.in3[i * 32 + lane()]; });
}

// o * silu(z), then an RMS norm over each of 8 groups of 384.
FN void gate(const Op &op, int tokens) {
    share(tokens * 8, [&](int i) {
        const int at = i / 8 * WIDTH + i % 8 * 384 + lane(), w = i % 8 * 384 + lane();
        float *o = (float *)op.out, v[12], z[12], mul[12], sum = 0;
        UNROLL for (int j = 0; j < 12; j++) { v[j] = o[at + j * 32]; z[j] = op.in[at + j * 32]; mul[j] = op.mul[w + j * 32]; }
        UNROLL for (int j = 0; j < 12; j++) { v[j] *= z[j] * sigmoid(z[j]); sum += v[j] * v[j]; }
        const float inv = rsqrtf(sum_lanes(sum) / 384 + 1e-5f);
        UNROLL for (int j = 0; j < 12; j++) o[at + j * 32] = v[j] * inv * mul[j];
    });
}

// Half precision, one strip of memory per head: [head][position][128].
FN void kv_store(const Op &op, const Pass &p) {
    share(p.tokens * KVHEADS * HDIM / 32, [&](int i) {
        const int c = i % (KVHEADS * HDIM / 32) * 32 + lane(), t = i / (KVHEADS * HDIM / 32);
        const int at = p.pos + t;
        ((__half *)(p.past[at / PAST] + op.keys))[(c / HDIM * PAST + at % PAST) * HDIM + c % HDIM] = __float2half(op.in[t * KVHEADS * HDIM + c]);
    });
}

// What the rows of the recurrent state have in common, worked out once for all of them: for each token and key head, the
// products of the 4 keys with each other, and for each token and value head, the decay and the 3 gates.
struct Related { float k01, k02, k03, inv0, k12, k13, inv1, inv2, k23, inv3, none[2]; };
FN void relate(const Op &op, const Pass &p) {
    share(p.tokens * KHEADS, [&](int i) {
        const float *key = op.in + size_t(i / KHEADS) * CONV + 9216 + i % KHEADS * KDIM + lane();
        float k[STEPS + 1][2];
        UNROLL for (int m = 0; m <= STEPS; m++) UNROLL for (int j = 0; j < 2; j++) k[m][j] = key[m * KHEADS * KDIM + j * 32];
        auto dot = [&](int a, int b) { return sum_lanes(k[a][0] * k[b][0] + k[a][1] * k[b][1]); };
        auto inv = [&](int a) { return rsqrtf(dot(a, a) + 1e-6f); };
        const Related r = {dot(0, 1), dot(0, 2), dot(0, 3), inv(0), dot(1, 2), dot(1, 3), inv(1), inv(2), dot(2, 3), inv(3)};
        if (lane() == 0) ((Related *)op.out)[i] = r;
    });
    float4 *gates = (float4 *)((Related *)op.out + CHUNK * KHEADS);
    share(p.tokens * VHEADS / 32, [&](int i) {
        const int at = i * 32 + lane(), head = at % VHEADS, t = at / VHEADS;
        const float z = op.in2[at] + op.add[head];
        const float *open = op.in3 + size_t(t) * STEPS * VHEADS + head;
        const float a = open[0], b = open[VHEADS], c = open[2 * VHEADS];
        gates[at] = {expf(-op.mul[head] * (fmaxf(z, 0) + log1pf(expf(-fabsf(z))))), sigmoid(a), sigmoid(b), sigmoid(c)};
    });
}
// The recurrent state for many tokens. A warp takes 8 rows of a head, so there is a warp for every piece of work. A lane
// holds 4 x 4 of the 64 columns, and reads 4 at a time.
FN void gdp_many(const Op &op, const Pass &p) {
    enum { C = 4, LANES = 16 / C, PER_HEAD = VDIM / (2 * C) };
    share(VHEADS * PER_HEAD, [&](int i) {
        const int head = i / PER_HEAD, row = i % PER_HEAD * 2 * C + lane() / LANES, part = lane() % LANES, khead = head / (VHEADS / KHEADS);
        float4 *state = (float4 *)((float *)op.state + (head * VDIM + row) * KDIM) + part;
        float4 S[C];
        UNROLL for (int c = 0; c < C; c++) S[c] = state[c * LANES];
        struct In { float4 k[STEPS + 1][C], r0, r1, gate; float2 r2; float v[STEPS]; };
        auto load = [&](int t) {
            In n;
            const float *x = op.in + size_t(t) * CONV;
            const float4 *key = (const float4 *)(x + 9216 + khead * KDIM) + part;
            UNROLL for (int m = 0; m <= STEPS; m++) UNROLL for (int c = 0; c < C; c++) n.k[m][c] = key[m * KHEADS * KDIM / 4 + c * LANES];
            UNROLL for (int m = 0; m < STEPS; m++) n.v[m] = x[m * WIDTH + head * VDIM + row];
            const float4 *r = (const float4 *)((const Related *)op.halves + t * KHEADS + khead);
            n.r0 = r[0]; n.r1 = r[1]; n.r2 = *(const float2 *)&r[2];
            n.gate = ((const float4 *)((const Related *)op.halves + CHUNK * KHEADS))[t * VHEADS + head];
            return n;
        };
        for (int t = 0; t < p.tokens; t++) {
            const In n = load(t);
            // How much of each key the state answers with, had it only decayed.
            float d[STEPS + 1];
            UNROLL for (int c = 0; c < C; c++) S[c] = {S[c].x * n.gate.x, S[c].y * n.gate.x, S[c].z * n.gate.x, S[c].w * n.gate.x};
            UNROLL for (int m = 0; m <= STEPS; m++) {
                float sum = 0;
                UNROLL for (int c = 0; c < C; c++) sum += S[c].x * n.k[m][c].x + S[c].y * n.k[m][c].y + S[c].z * n.k[m][c].z + S[c].w * n.k[m][c].w;
                d[m] = sum_lanes(sum, LANES);
            }
            // Each step adds a multiple of its key, which changes the answers to the later keys by known amounts.
            const float s0 = (n.v[0] - d[0] * n.r0.w) * n.r0.w * n.gate.y;
            const float s1 = (n.v[1] - (d[1] + s0 * n.r0.x) * n.r1.z) * n.r1.z * n.gate.z;
            const float s2 = (n.v[2] - (d[2] + s0 * n.r0.y + s1 * n.r1.x) * n.r1.w) * n.r1.w * n.gate.w;
            const float o = (d[3] + s0 * n.r0.z + s1 * n.r1.y + s2 * n.r2.x) * n.r2.y * 0.125f;
            UNROLL for (int c = 0; c < C; c++) {
                S[c].x += s0 * n.k[0][c].x + s1 * n.k[1][c].x + s2 * n.k[2][c].x;
                S[c].y += s0 * n.k[0][c].y + s1 * n.k[1][c].y + s2 * n.k[2][c].y;
                S[c].z += s0 * n.k[0][c].z + s1 * n.k[1][c].z + s2 * n.k[2][c].z;
                S[c].w += s0 * n.k[0][c].w + s1 * n.k[1][c].w + s2 * n.k[2][c].w;
            }
            if (part == 0) ((float *)op.out)[t * WIDTH + head * VDIM + row] = o;
            if (t + 1 == p.stored) UNROLL for (int c = 0; c < C; c++) state[c * LANES] = S[c];
        }
    });
}

// One block per query head and group of tokens. A lane holds four dimensions for every query.
// The warps share the history. Each warp fetches several keys and values before computing their scores.
template <int QUERIES, int AHEAD = 4> FN void attention(const Op &op, const Pass &p, float *shared) {
    constexpr int LANES = 32 / QUERIES;
    float4 *part = (float4 *)shared;
    float2 *stat = (float2 *)(part + blockDim.x);
    auto half4 = [](const ushort4 &v) {
        const float2 a = __half22float2(*(const __half2 *)&v.x), b = __half22float2(*(const __half2 *)&v.z);
        return float4{a.x, a.y, b.x, b.y}; };
    const int l = lane(), own = l / LANES;
    const float unit = 1 / sqrtf(HDIM);
    for (int i = blockIdx.x; i < (p.tokens + QUERIES - 1) / QUERIES * QHEADS; i += gridDim.x) {
        const int first = i / QHEADS * QUERIES, head = i % QHEADS, last = first + QUERIES < p.tokens ? first + QUERIES : p.tokens;
        float4 q[QUERIES], acc[QUERIES];
        UNROLL for (int t = 0; t < QUERIES; t++) {
            q[t] = first + t < p.tokens ? ((const float4 *)op.in)[((first + t) * QHEADS + head) * 32 + l] : float4{0, 0, 0, 0};
            acc[t] = {0, 0, 0, 0};
        }
        UNROLL for (int t = 0; t < QUERIES; t++) q[t] = {q[t].x * unit, q[t].y * unit, q[t].z * unit, q[t].w * unit};
        float top = -1e30f, sum = 0;
        for (int from = 0; from < p.pos + last; from += PAST) {
            const ushort4 *block = (const ushort4 *)p.past[from / PAST] + head / (QHEADS / KVHEADS) * PAST * 32 + l;
            const ushort4 *kc = block + op.keys / 8, *vc = block + op.values / 8;
            const int count = min(PAST, p.pos + last - from);
            for (int j = warp(); j < count; j += warps() * AHEAD) {
                ushort4 ks[AHEAD], vs[AHEAD];
                UNROLL for (int a = 0; a < AHEAD; a++) {
                    const int at = min(j + a * warps(), count - 1) * 32;
                    ks[a] = kc[at];
                    vs[a] = vc[at];
                }
                UNROLL for (int a = 0; a < AHEAD; a++) {
                    if (j + a * warps() >= count) break;
                    const float4 k = half4(ks[a]), v = half4(vs[a]);
                    float s[QUERIES];
                    UNROLL for (int t = 0; t < QUERIES; t++) s[t] = q[t].x * k.x + q[t].y * k.y + q[t].z * k.z + q[t].w * k.w;
                    const float score = sums_of_lanes<QUERIES>(s);
                    const bool real = from + j + a * warps() <= p.pos + first + own;
                    if constexpr (QUERIES < 8) {
                        const float now = real ? fmaxf(top, score) : top;
                        const float keep = expf(top - now), e = real ? expf(score - now) : 0;
                        top = now;
                        sum = sum * keep + e;
                        UNROLL for (int t = 0; t < QUERIES; t++) {
                            const float f = __shfl_sync(~0u, keep, t * LANES), g = __shfl_sync(~0u, e, t * LANES);
                            const float4 x = acc[t];
                            acc[t] = {x.x * f + g * v.x, x.y * f + g * v.y, x.z * f + g * v.z, x.w * f + g * v.w};
                        }
                        continue;
                    }
                    if (__any_sync(~0u, real && score > top + 40)) {
                        const float now = real ? fmaxf(top, score) : top, keep = expf(top - now);
                        top = now;
                        sum *= keep;
                        UNROLL for (int t = 0; t < QUERIES; t++) {
                            const float f = __shfl_sync(~0u, keep, t * LANES);
                            acc[t] = {acc[t].x * f, acc[t].y * f, acc[t].z * f, acc[t].w * f};
                        }
                    }
                    const float e = real ? expf(score - top) : 0;
                    sum += e;
                    UNROLL for (int t = 0; t < QUERIES; t++) {
                        const float f = __shfl_sync(~0u, e, t * LANES);
                        acc[t] = {acc[t].x + f * v.x, acc[t].y + f * v.y, acc[t].z + f * v.z, acc[t].w + f * v.w};
                    }
                }
            }
        }
        UNROLL for (int t = 0; t < QUERIES; t++) {
            __syncthreads();
            part[threadIdx.x] = acc[t];
            if (l == t * LANES) stat[warp()] = {top, sum};
            __syncthreads();
            if (warp() == t && first + t < p.tokens) {
                float most = -1e30f, all = 0;
                float4 total = {};
                for (int j = 0; j < warps(); j++) most = fmaxf(most, stat[j].x);
                for (int j = 0; j < warps(); j++) {
                    const float share = expf(stat[j].x - most);
                    const float4 a = part[j * 32 + l];
                    total = {total.x + a.x * share, total.y + a.y * share, total.z + a.z * share, total.w + a.w * share};
                    all += stat[j].y * share;
                }
                ((float4 *)op.out)[((first + t) * QHEADS + head) * 32 + l] = {total.x / all, total.y / all, total.z / all, total.w / all};
            }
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

// Every block finds the highest of its scores, and the CPU picks the highest of those.
FN Best better(Best a, Best b) { return b.score > a.score || (b.score == a.score && b.token < a.token) ? b : a; }

// Scores every word with the rough copy of the head. Stores the highest score that each word could have, and passes on the
// word with the highest rough score. Halve the rows for eight tokens to keep at most 16 sums live.
template <int NT, int WARPS, int ROWS = (NT == 8 ? 2 : ::ROWS)> FN void head(const Op &op, int tokens, float *shared) {
    enum { BLOCKS = WIDTH / 32, EACH = BLOCKS * NT / WARPS, SUMS = ROWS * NT, APART = 32 / SUMS };
    const Rough &rough = *(const Rough *)op.w;
    // The sum of x and of x * x in each block of 32 columns.
    float *sums = shared, *squares = shared + BLOCKS * NT, v[EACH], length[NT];
    UNROLL for (int j = 0; j < EACH; j++) v[j] = op.in[(warp() + j * WARPS) * 32 + lane()];
    UNROLL for (int j = 0; j < EACH; j++) {
        const float sum = sum_lanes(v[j]), square = sum_lanes(v[j] * v[j]);
        if (lane() == 0) { sums[warp() + j * WARPS] = sum; squares[warp() + j * WARPS] = square; }
    }
    __syncthreads();
    UNROLL for (int t = 0; t < NT; t++) {
        const float *s = squares + t * BLOCKS + lane();
        length[t] = sqrtf(sum_lanes(s[0] + s[32] + s[64])) * 1.0001f;
    }

    Best mine = {-1e30f, 0};                            // a lane has one row for one token
    const int my_row = lane() / APART % ROWS, my_token = lane() / APART / ROWS;
    const bool speaks = lane() % APART == 0;            // the others have the same sum
    share(VOCAB / ROWS, [&](int i) {
        float score[NT][ROWS];
        UNROLL for (int t = 0; t < NT; t++)
            UNROLL for (int r = 0; r < ROWS; r++) score[t][r] = 0;
        UNROLL for (int part = 0; part < BLOCKS / 32; part++) {
            const int b = part * 32 + lane();
            uint4 high[ROWS];
            uint32_t low[ROWS], step[ROWS];
            UNROLL for (int r = 0; r < ROWS; r++) {
                const int at = (i * ROWS + r) * BLOCKS + b;
                high[r] = stream_weight(rough.high + at);
                low[r] = stream_weight(rough.low + at);
                step[r] = stream_weight(rough.steps + at);
            }
            float sum[ROWS][NT];
            UNROLL for (int r = 0; r < ROWS; r++)
                UNROLL for (int t = 0; t < NT; t++) sum[r][t] = 0;
            UNROLL for (int j = 0; j < 8; j++) {        // 4 weights at a time, to save registers
                float4 x[NT];
                UNROLL for (int t = 0; t < NT; t++) x[t] = ((const float4 *)(op.in2 + t * WIDTH))[part * 256 + j * 32 + lane()];
                UNROLL for (int r = 0; r < ROWS; r++) {
                    const uint32_t q = (j < 2 ? high[r].x : j < 4 ? high[r].y : j < 6 ? high[r].z : high[r].w) >> j % 2 * 16, l = low[r] >> j * 4;
                    // The 5 bits become the first digits of a number from 1 to 2.
                    const float4 w = {place((q & 15) << 19 | (l & 1) << 18 | 0x3f800000), place((q & 0xf0) << 15 | (l & 2) << 17 | 0x3f800000),
                                      place((q & 0xf00) << 11 | (l & 4) << 16 | 0x3f800000), place((q & 0xf000) << 7 | (l & 8) << 15 | 0x3f800000)};
                    UNROLL for (int t = 0; t < NT; t++) sum[r][t] += w.x * x[t].x + w.y * x[t].y + w.z * x[t].z + w.w * x[t].w;
                }
            }
            UNROLL for (int t = 0; t < NT; t++) {
                const float all = 47.5f * sums[t * BLOCKS + b];
                UNROLL for (int r = 0; r < ROWS; r++) score[t][r] += place((step[r] << 20) + (64 << 23)) * (32 * sum[r][t] - all);  // the weight is 32 * w - 47.5 steps
            }
        }
        const float o = sums_of_lanes<SUMS>(score[0]) * rough.scale;
        float far = 0;
        UNROLL for (int t = 0; t < NT; t++) if (my_token == t) far = length[t];
        if (speaks && my_token < min(tokens, int(NT))) {
            const int row = i * ROWS + my_row;
            far *= rough.lost[row];
            ((float *)op.out)[my_token * VOCAB + row] = o + far + SLACK;
            mine = better(mine, {o, row});
        }
    });
    auto of_lanes = [&](int from, int to = 1) { for (int k = from; k >= to; k /= 2) mine = better(mine, {__shfl_xor_sync(~0u, mine.score, k), __shfl_xor_sync(~0u, mine.token, k)}); };
    of_lanes(ROWS / 2 * APART, APART);
    Best *of_warp = (Best *)shared;
    __syncthreads();
    if (my_row == 0 && speaks) of_warp[my_token * WARPS + warp()] = mine;
    __syncthreads();
    if (warp() < tokens) {
        mine = of_warp[warp() * WARPS + lane() % WARPS];
        of_lanes(16);
        if (lane() == 0) ((Best *)op.state)[warp() * gridDim.x + blockIdx.x] = mine;
    }
    __syncthreads();
}

// Lists the words that could reach the bar, usually just a few, and copies x for the CPU. The bar is a score that the likely
// winner will almost surely reach. Errors add up like noise, to about 1/55 of the limit, so 1/8 is on the safe side.
FN void rivals(const Op &op, int tokens, int *count) {
    enum { AHEAD = 4 };
    const Best *best = (const Best *)op.state;
    share(tokens * WIDTH / 32, [&](int i) { ((float *)op.kept)[i * 32 + lane()] = op.in2[i * 32 + lane()]; });
    for (int t = 0; t < tokens; t++) {
        Best top = {-1e30f, 0};
        for (int c = lane(); c < gridDim.x; c += 32) top = better(top, best[t * gridDim.x + c]);
        for (int k = 16; k; k /= 2) top = better(top, {__shfl_xor_sync(~0u, top.score, k), __shfl_xor_sync(~0u, top.token, k)});
        const float bar = top.score - (op.in[t * VOCAB + top.token] - top.score) / 8;
        if (threadIdx.x == 0) *count = 0;
        __syncthreads();
        Rivals *out = (Rivals *)op.out + t * gridDim.x + blockIdx.x;
        share(VOCAB / 32 / AHEAD, [&](int i) {
            float most[AHEAD];
            UNROLL for (int j = 0; j < AHEAD; j++) most[j] = op.in[t * VOCAB + (i * AHEAD + j) * 32 + lane()];
            UNROLL for (int j = 0; j < AHEAD; j++)
                if (most[j] >= bar) {
                    const int n = atomicAdd(count, 1);
                    if (n < 15) out->word[n] = {most[j], (i * AHEAD + j) * 32 + lane()};
                }
        });
        __syncthreads();
        if (threadIdx.x == 0) { out->count = *count; out->bar = bar; }
        __syncthreads();
    }
}

// ---------- guessing the next words ----------
// All blocks share the matrices, and what is small is repeated by every block, because that is quicker than waiting for
// each other. A guess takes six steps, see guess(), and the blocks meet after each.

// a = V h. A block takes every n-th row, and its threads split the columns.
template <int NT> FN void read_mind(const Guesser &g, int tokens, float *shared) {
    enum { COLS = DEPTHS * WIDTH, EACH = COLS / threads<NT> };
    for (int t = 0; t < tokens; t++) {
        float x[EACH];
        UNROLL for (int j = 0; j < EACH; j++) {
            const int c = threadIdx.x + j * threads<NT>;
            x[j] = g.hidden[(c / WIDTH * SCORED + t) * WIDTH + c % WIDTH] * g.V.col[c];
        }
        for (int r = blockIdx.x, n = 0; r < RANK; r += gridDim.x, n++) {
            const signed char *q = g.V.q + r * COLS + threadIdx.x;
            float sum = 0;
            UNROLL for (int j = 0; j < EACH; j++) sum += q[j * threads<NT>] * x[j];
            sum = sum_lanes(sum);
            if (lane() == 0) shared[n * 32 + warp()] = sum;
        }
        __syncthreads();
        const int r = blockIdx.x + warp() * gridDim.x;
        if (r < RANK) {
            const float sum = sum_lanes(lane() < warps() ? shared[warp() * 32 + lane()] : 0);
            if (lane() == 0) g.a[t * RANK + r] = sum * g.V.row[r];
        }
        __syncthreads();
    }
}

enum { MOST_ROWS = THOUGHTS / 32 };      // most rows of C for a core, so there must be at least 32 cores
FN Odds merge(Odds a, Odds b) {
    const bool higher = b.top > a.top || (b.top == a.top && b.row < a.row);
    const float top = fmaxf(a.top, b.top);
    return {top, a.sum * expf(a.top - top) + b.sum * expf(b.top - top), higher ? b.row : a.row};
}
FN Odds merge_lanes(Odds o) {
    for (int k = 16; k; k /= 2) o = merge(o, {__shfl_xor_sync(~0u, o.top, k), __shfl_xor_sync(~0u, o.sum, k), __shfl_xor_sync(~0u, o.row, k)});
    return o;
}
FN Odds none() { return {-1e30f, 0, 1 << 30}; }

// The bytes of a row that belong to a lane, as numbers times x.
FN float times_bytes(uint4 q, const float *x) {
    const uint32_t part[4] = {q.x, q.y, q.z, q.w};
    float sum = 0;
    UNROLL for (int j = 0; j < 16; j++) sum += int8_t(part[j / 4] >> j % 4 * 8) * x[j];
    return sum;
}
// x = v / rms(v) for each token, where every thread below RANK holds one number of v.
template <int MOST> FN void normal(const float *v, float *x, float *more) {
    UNROLL for (int t = 0; t < MOST; t++) {
        const float sum = sum_lanes(threadIdx.x < RANK ? v[t] * v[t] : 0);
        if (lane() == 0) more[t * 32 + warp()] = sum;
    }
    __syncthreads();
    UNROLL for (int t = 0; t < MOST; t++) {
        const float sum = sum_lanes(lane() < warps() ? more[t * 32 + lane()] : 0);
        if (threadIdx.x < RANK) x[t * RANK + threadIdx.x] = v[t] * rsqrtf(sum / RANK + 1e-6f);
    }
    __syncthreads();
}

// This core's share of the rows of M x, for an x of RANK numbers per token in shared memory. Calls store(token, row, sum).
template <int MOST, typename S> FN void multiply_rows(const Bytes8 &m, const float *x, S store) {
    for (int r = blockIdx.x + warp() * gridDim.x; r < RANK; r += warps() * gridDim.x) {
        const uint4 q = ((const uint4 *)(m.q + r * RANK))[lane()];
        UNROLL for (int t = 0; t < MOST; t++) {
            const float sum = sum_lanes(times_bytes(q, x + t * RANK + lane() * 16)) * m.row[r];
            if (lane() == 0) store(t, r, sum);
        }
    }
}

// a + E[last word] for each token, where every thread below RANK holds one number.
// The word before the one to guess is what the model chose, or the previous guess.
template <int MOST> FN void begin(const Guesser &g, int which, int tokens, float *b) {
    UNROLL for (int t = 0; t < MOST; t++) {
        Odds o = none();
        for (int i = lane(); t < tokens && i < gridDim.x; i += 32)
            if (which == 0) { const Best b = g.best[t * gridDim.x + i]; o = merge(o, {b.score, 1, b.token}); }
            else o = merge(o, g.odds[(which - 1) * gridDim.x + i]);
        const int last = merge_lanes(o).row, w = which == 0 ? g.row_of[last % VOCAB] : last, i = threadIdx.x;
        b[t] = 0;
        if (i < RANK && t < tokens) b[t] = g.a[t * RANK + i] + (w >= 0 ? g.E.q[w * RANK + i] * g.E.row[w] : 0);
    }
}

// What a layer starts from: a + E[last word], or what the layer before made of it.
template <int MOST> FN void enter(const Guesser &g, int which, int l, int tokens, float *b) {
    if (l == 0) return begin<MOST>(g, which, tokens, b);
    UNROLL for (int t = 0; t < MOST; t++) b[t] = threadIdx.x < RANK && t < tokens ? g.z[t * RANK + threadIdx.x] : 0;
}

// The question to the notes, and with the first guess also the notes on the last word itself.
template <int NT> FN void ask(const Guesser &g, int which, int l, const Pass &p, int tokens, float *shared) {
    enum { MOST = NT == CHUNK ? 1 : NT };
    float b[MOST];
    enter<MOST>(g, which, l, tokens, b);
    normal<MOST>(b, shared, shared + MOST * RANK);
    multiply_rows<MOST>(g.layer[which][l].Q, shared, [&](int t, int r, float v) { if (t < tokens) g.q[t * RANK + r] = v; });
    if (which == 0 && l == 0) UNROLL for (int k = 0; k < DEEP; k++) {
        const Notes &m = g.notes[k];
        const int at = p.pos + p.score_from;
        multiply_rows<MOST>(m.K, shared, [&](int t, int r, float v) { if (t < tokens) m.keys[(at + t) % NOTES * RANK + r] = v; });
        multiply_rows<MOST>(m.X, shared, [&](int t, int r, float v) { if (t < tokens) m.values[(at + t) % NOTES * RANK + r] = v; });
    }
    __syncthreads();
}

// Each core looks through a part of the notes for one head. All warps work on the accepted row.
FN void look_back(const Guesser &g, const Notes &m, const Pass &p, float *shared) {
    enum { HEAD = RANK / HEADS, PER = HEAD / 32, AHEAD = 8 };
    const int parts = gridDim.x / HEADS, h = blockIdx.x % HEADS, part = blockIdx.x / HEADS;
    const int last = p.pos + p.score_from, first = max(p.noted, last - RECALL + 1), n = last - first + 1;
    const float slope = h < HEADS / 2 ? 0 : 1.f / (512 >> 2 * (h - HEADS / 2));
    float x[PER], sum[PER], top = -1e30f, all = 0;
    UNROLL for (int j = 0; j < PER; j++) { x[j] = g.q[h * HEAD + j * 32 + lane()] * (1 / sqrtf(HEAD)); sum[j] = 0; }
    const int from = first + n * part / parts, to = part < parts ? first + n * (part + 1) / parts : from;
    for (int s = from + warp(); s < to; s += warps() * AHEAD) {
        float k[AHEAD][PER], v[AHEAD][PER];
        UNROLL for (int a = 0; a < AHEAD; a++)
            UNROLL for (int j = 0; j < PER; j++) {
                const int at = min(s + a * warps(), to - 1) % NOTES * RANK + h * HEAD + j * 32 + lane();
                k[a][j] = m.keys[at]; v[a][j] = m.values[at];
            }
        UNROLL for (int a = 0; a < AHEAD; a++) {
            const int where = s + a * warps();
            float score = 0;
            UNROLL for (int j = 0; j < PER; j++) score += x[j] * k[a][j];
            score = where < to ? sum_lanes(score) - slope * (last - where) : -1e30f;
            const float higher = fmaxf(top, score), old = expf(top - higher), now = score > -1e29f ? expf(score - higher) : 0;
            top = higher; all = all * old + now;
            UNROLL for (int j = 0; j < PER; j++) sum[j] = sum[j] * old + v[a][j] * now;
        }
    }
    float *of = shared + warp() * (HEAD + 2);
    if (lane() == 0) { of[0] = top; of[1] = all; }
    UNROLL for (int j = 0; j < PER; j++) of[2 + j * 32 + lane()] = sum[j];
    __syncthreads();
    if (!warp()) {
        for (int w = 1; w < warps(); w++) {
            const float *from = shared + w * (HEAD + 2), higher = fmaxf(top, from[0]), old = expf(top - higher), now = expf(from[0] - higher);
            top = higher; all = all * old + from[1] * now;
            UNROLL for (int j = 0; j < PER; j++) sum[j] = sum[j] * old + from[2 + j * 32 + lane()] * now;
        }
        float *to = g.found + blockIdx.x * (HEAD + 2);
        if (lane() == 0) { to[0] = top; to[1] = all; }
        UNROLL for (int j = 0; j < PER; j++) to[2 + j * 32 + lane()] = sum[j];
    }
}

// Adds up what the cores found, and multiplies it by O.
FN void recall(const Guesser &g, const Bytes8 &O, float *shared) {
    enum { HEAD = RANK / HEADS };
    const int h = threadIdx.x / HEAD;
    float top = -1e30f, all = 0, sum = 0;
    for (int core = h; core < gridDim.x / HEADS * HEADS; core += HEADS) {
        const float *from = g.found + core * (HEAD + 2), higher = fmaxf(top, from[0]), old = expf(top - higher), now = expf(from[0] - higher);
        top = higher; all = all * old + from[1] * now; sum = sum * old + from[2 + threadIdx.x % HEAD] * now;
    }
    shared[threadIdx.x] = sum / all;
    __syncthreads();
    multiply_rows<1>(O, shared, [&](int, int r, float v) { g.o[r] = v; });
}

// While reading a prompt: a core's share of the tokens. It adds V h for one of the three hidden states, h = norm(x) * mul.
FN void show(const Op &op, const Pass &p, float *shared) {
    enum { MOST = 6, GROUPS = WIDTH / 512 };
    const Guesser &g = *(const Guesser *)op.w;
    const float *col = g.V.col + op.rows * WIDTH;
    float inv[MOST];
    UNROLL for (int k = 0; k < MOST; k++) {
        const int t = blockIdx.x + k * gridDim.x;
        float sum = 0;
        if (t < p.notes) UNROLL for (int j = 0; j < GROUPS; j++) { const float v = op.in[t * WIDTH + j * 512 + threadIdx.x]; sum += v * v; }
        sum = sum_lanes(sum);
        if (lane() == 0) shared[k * 32 + warp()] = sum;
    }
    __syncthreads();
    UNROLL for (int k = 0; k < MOST; k++) inv[k] = rsqrtf(sum_lanes(lane() < warps() ? shared[k * 32 + lane()] : 0) / WIDTH + 1e-5f);
    for (int r = warp(); r < RANK; r += warps()) {
        float acc[MOST];
        UNROLL for (int k = 0; k < MOST; k++) acc[k] = 0;
        for (int j = 0; j < GROUPS; j++) {
            const int c = j * 512 + lane() * 16;
            const uint4 q = *(const uint4 *)(g.V.q + size_t(r) * (DEPTHS * WIDTH) + op.rows * WIDTH + c);
            const uint32_t part[4] = {q.x, q.y, q.z, q.w};
            UNROLL for (int i = 0; i < 4; i++) {
                const float4 m = *(const float4 *)(col + c + i * 4), n = *(const float4 *)(op.mul + c + i * 4);
                const float4 v = {int8_t(part[i]) * m.x * n.x, int8_t(part[i] >> 8) * m.y * n.y, int8_t(part[i] >> 16) * m.z * n.z, int8_t(part[i] >> 24) * m.w * n.w};
                UNROLL for (int k = 0; k < MOST; k++) {
                    const int t = min(blockIdx.x + k * gridDim.x, CHUNK - 1);
                    const float4 x = *(const float4 *)(op.in + t * WIDTH + c + i * 4);
                    acc[k] += v.x * x.x + v.y * x.y + v.z * x.z + v.w * x.w;
                }
            }
        }
        UNROLL for (int k = 0; k < MOST; k++) {
            const int t = blockIdx.x + k * gridDim.x;
            const float sum = sum_lanes(acc[k]) * inv[k] * g.V.row[r];
            if (lane() == 0 && t < p.notes) { if (op.cols) g.early[t * RANK + r] = sum; else g.early[t * RANK + r] += sum; }
        }
    }
}
// The notes on the tokens of a prompt.
FN void note(const Op &op, const Pass &p, float *shared) {
    const Guesser &g = *(const Guesser *)op.w;
    for (int t = blockIdx.x; t < p.notes; t += gridDim.x) {
        const int w = g.row_of[p.next[t]], i = threadIdx.x, at = (p.pos + t) % NOTES * RANK;
        const float b = g.early[t * RANK + i] + (w >= 0 ? g.E.q[w * RANK + i] * g.E.row[w] : 0);
        normal<1>(&b, shared, shared + RANK);
        float x[16];
        UNROLL for (int j = 0; j < 16; j++) x[j] = shared[lane() * 16 + j];
        UNROLL for (int l = 0; l < DEEP; l++) {
            const Notes &m = g.notes[l];
            for (int r = warp(); r < RANK; r += warps()) {
                const float k = sum_lanes(times_bytes(((const uint4 *)(m.K.q + r * RANK))[lane()], x)), v = sum_lanes(times_bytes(((const uint4 *)(m.X.q + r * RANK))[lane()], x));
                if (lane() == 0) { m.keys[at + r] = k * m.K.row[r]; m.values[at + r] = v * m.X.row[r]; }
            }
        }
        __syncthreads();
    }
}

// This core's part of z: some rows r of C and the same columns of D. The first core also adds b.
FN void think(const Guesser &g, int which, int l, float *shared) {
    enum { AHEAD = 8 };
    float *x = shared, *more = shared + RANK, b;
    const Thinker &y = g.layer[which][l];
    enter<1>(g, which, l, 1, &b);
    b += g.o[threadIdx.x];
    normal<1>(&b, x, more);
    const int rows = (THOUGHTS - 1 - blockIdx.x) / gridDim.x + 1;      // at most MOST_ROWS
    for (int n = warp(); n < rows; n += warps()) {
        const int r = blockIdx.x + n * gridDim.x;
        const uint4 q = ((const uint4 *)(y.C.q + r * RANK))[lane()];
        const float v = fmaxf(sum_lanes(times_bytes(q, x + lane() * 16)) * y.C.row[r], 0);
        if (lane() == 0) more[n] = v * v * y.D.row[r];
    }
    __syncthreads();
    float sum = blockIdx.x ? 0 : b;
    for (int n = 0; n < rows; n += AHEAD) {
        int q[AHEAD];
        UNROLL for (int k = 0; k < AHEAD; k++) q[k] = n + k < rows ? y.D.q[(blockIdx.x + (n + k) * gridDim.x) * RANK + threadIdx.x] : 0;
        UNROLL for (int k = 0; k < AHEAD; k++) sum += q[k] * more[min(n + k, rows - 1)];
    }
    g.part[blockIdx.x * RANK + threadIdx.x] = sum;
}

// Adds up the parts of z.
FN void conclude(const Guesser &g) {
    enum { AHEAD = 16 };
    share(RANK / 32, [&](int i) {
        const int at = i * 32 + lane();
        float sum = 0;
        for (int c = 0; c < gridDim.x; c += AHEAD) {
            float v[AHEAD];
            UNROLL for (int k = 0; k < AHEAD; k++) v[k] = c + k < gridDim.x ? g.part[(c + k) * RANK + at] : 0;
            UNROLL for (int k = 0; k < AHEAD; k++) sum += v[k];
        }
        g.z[at] = sum;
    });
}

// The odds of this core's share of the words, and its share of A norm(z) for the next guess.
FN void choose(const Guesser &g, int which, float *shared) {
    enum { AHEAD = 4 };
    float x[16], z = g.z[threadIdx.x];
    normal<1>(&z, shared, shared + RANK);
    UNROLL for (int j = 0; j < 16; j++) x[j] = shared[lane() * 16 + j];
    if (which + 1 < GUESSES)
        for (int r = blockIdx.x + warp() * gridDim.x; r < RANK; r += warps() * gridDim.x) {
            const uint4 q = ((const uint4 *)(g.A[which].q + r * RANK))[lane()];
            const float sum = sum_lanes(times_bytes(q, x)) * g.A[which].row[r];
            if (lane() == 0) g.a[r] = sum;
        }
    Odds mine = none();
    share((g.vocab + AHEAD - 1) / AHEAD, [&](int n) {
        uint4 q[AHEAD];
        float scale[AHEAD];
        UNROLL for (int k = 0; k < AHEAD; k++) { q[k] = ((const uint4 *)g.U.q)[(n * AHEAD + k) * (RANK / 16) + lane()]; scale[k] = g.U.row[n * AHEAD + k]; }
        UNROLL for (int k = 0; k < AHEAD; k++) {
            const float sum = sum_lanes(times_bytes(q[k], x)) * scale[k];
            if (n * AHEAD + k < g.vocab) mine = merge(mine, {sum, 1, n * AHEAD + k});
        }
    });
    __syncthreads();
    Odds *of_warp = (Odds *)shared;
    if (lane() == 0) of_warp[warp()] = mine;
    __syncthreads();
    if (!warp()) {
        const Odds o = merge_lanes(lane() < warps() ? of_warp[lane()] : none());
        const int at = which * gridDim.x + blockIdx.x;
        if (lane() == 0) g.odds[at] = g.seen[at] = o;
    }
}

// In each layer, ask, look_back and recall are the attention, and think and conclude the hidden layer. Then choose finds the word.
FN void guess(const Guesser &g, int step, const Pass &p, float *shared) {
    enum { EACH = 5 * DEEP + 1 };
    const int which = (step - 1) / EACH, at = (step - 1) % EACH, l = at / 5;
    if (at == EACH - 1) return choose(g, which, shared);
    switch (at % 5) {
    case 0: return ask<1>(g, which, l, p, 1, shared);
    case 1: return look_back(g, g.notes[l], p, shared);
    case 2: return recall(g, g.layer[which][l].O, shared);
    case 3: return think(g, which, l, shared);
    default: conclude(g);
    }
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

// Only the first two steps use all verifier rows. Resume from the surviving row and walk consecutive steps.
__global__ void __launch_bounds__(RANK, 1) resume(const Guesser *views, int step, int first, int last, Pass p, uint32_t *counter, uint32_t count) {
    __shared__ __align__(16) float shared[RANK / 32 * (RANK / HEADS + 2)];
    const bool timing = p.times && !blockIdx.x && !threadIdx.x;
    if (timing) p.times[first] = clock64();
    const Guesser &g = views[p.score_from];
    for (int n = first; n < last; n++, step++) {
        guess(g, step, p, shared);
        if (n + 1 < last) meet(counter, count);
        if (timing) p.times[n + 1] = clock64();
    }
}

// NT is the number of tokens that share each read of a weight: 1, FEW, or CHUNK for the tensor cores.
//
// Choosing the next words has a kernel of its own, launched right after the other. The compiler hands out registers for a
// whole kernel at once, so in the same kernel the output head made skipping zeros 20% slower.
template <int NT, bool CHOOSE> __global__ void __launch_bounds__(threads<NT, CHOOSE>, 1) run(const Op *ops, int first, int last, Pass p, uint32_t *counter, uint32_t count) {
    const bool timing = p.times && !blockIdx.x && !threadIdx.x;
    if (timing) p.times[first] = clock64();
    __shared__ __align__(16) float shared[NT == 8 ? (CHOOSE ? 8 * (RANK + MOST_ROWS) : threads<8> * 8 + 64)
        : threads<NT> * 4 + (CHOOSE ? MOST_ROWS * 4 : threads<NT> / 32 * 2)];
    for (int n = first; n < last; n++) {
        const Op &op = ops[n];
        const int tokens = op.scoring ? p.scored : p.tokens;
        if (op.skipped(p.tokens)) continue;
        // Nobody read the next description since the last pass, so it takes a while to arrive. One warp asks for it now.
        if constexpr (NT <= FEW) if (warp() == 0) prefetch((const char *)&ops[n + 1] + lane() * 32);
        if constexpr (CHOOSE) switch (op.kind) {
        case NORM: norm<threads<NT, CHOOSE>>(op, op.in + p.score_from * WIDTH, tokens, shared); break;
        case HEAD: head<NT == CHUNK ? 1 : NT, threads<NT, CHOOSE> / 32>(op, tokens, shared); break;
        case RIVALS: rivals(op, tokens, (int *)shared); break;
        default:
            if (op.rows == 0) read_mind<NT == 8 ? 4 : NT>(*(const Guesser *)op.w, tokens, shared);
            else ask<NT>(*(const Guesser *)op.w, 0, 0, p, tokens, shared);
        } else switch (op.kind) {
        case EMBED: share(tokens * WIDTH / 32, [&](int i) {
            const int at = i * 32 + lane();
            ((float *)op.out)[at] = place(uint32_t(((const uint16_t *)op.in)[at]) << 16); }); break;
        case SPLIT: if constexpr (NT == CHUNK) split(op, tokens, shared); break;
        case MAT:
            if constexpr (NT == CHUNK)
                if (op.halves) {
                    if (op.turned && op.format == NVFP4) tiles<Nvfp4Turned>(op, tokens);
                    else if (op.turned) tiles<Mxfp8Turned>(op, tokens);
                    else if (op.format == NVFP4) tiles<Nvfp4Tile>(op, tokens);
                    else tiles<Mxfp8Tile>(op, tokens);
                    break;
                }
            if constexpr (NT <= FEW)
                if (op.turned) {
                    const int n = list_columns<NT>(op, tokens, shared);
                    if (op.format == NVFP4) skip_zeros<Nvfp4, NT>(op, shared, n);
                    else skip_zeros<Mxfp8, NT>(op, shared, n);
                    break;
                }
            if constexpr (NT == 8)
                if (op.format == NVFP4 && op.cols == WIDTH && op.rows > 256) {      // small ones are over before the arithmetic matters
                    wide_matrix<NT>(op, tokens, shared);
                    break;
                }
            if (op.format == NVFP4) matrix<Nvfp4, NT>(op, tokens, shared);
            else if (op.format == MXFP8) matrix<Mxfp8, NT>(op, tokens, shared);
            else matrix<Bf16, NT>(op, tokens, shared);
            break;
        case NORM: norm<threads<NT, CHOOSE>>(op, op.in + (op.scoring ? p.score_from * WIDTH : 0), tokens, shared); break;
        case ADD: share(tokens * WIDTH / 32, [&](int i) {
            const int at = i * 32 + lane();
            ((float *)op.out)[at] = op.in[at] + (op.in2 ? op.in2[at] : 0); }); break;
        case UPDATE: update(op, tokens); break;
        case CONVOLVE: convolve<NT == CHUNK ? 16 : 1>(op, p); break;
        case RELATE: if constexpr (NT == CHUNK) relate(op, p); break;
        case GDP: if constexpr (NT == CHUNK) gdp_many(op, p); else gdp<NT>(op, p); break;
        case GATE: gate(op, tokens); break;
        case KV_STORE: kv_store(op, p); break;
        case ATTENTION: attention<NT == CHUNK ? 8 : NT == 1 ? 1 : 2>(op, p, shared); break;
        case KEEP: keep(op, tokens); break;
        case GATHER: if constexpr (NT <= FEW) gather(op, tokens); break;
        case SHOW: if constexpr (NT == CHUNK) if (p.notes) show(op, p, shared); break;
        case NOTE: if constexpr (NT == CHUNK) if (p.notes) note(op, p, shared); break;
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

void launch(const Op *on_gpu, const Op *ops, int first, int last, const Pass &p, bool finish, bool choose) {
    static const int cores = [] { int n; check(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0)); return n; }();
    static uint32_t *const counter = [] { uint32_t *c; check(cudaMalloc(&c, 4)); check(cudaMemset(c, 0, 4)); return c; }();
    static uint32_t count = 0;      // what the counter will be when this launch starts
    auto start = [&](auto choose) {
        if (p.tokens == 1) run<1, choose><<<cores, (threads<1>)>>>(on_gpu, first, last, p, counter, count);
        else if (p.tokens <= 4) run<4, choose><<<cores, (threads<4>)>>>(on_gpu, first, last, p, counter, count);
        else if (p.tokens <= FEW) run<8, choose><<<cores, (threads<8, choose>)>>>(on_gpu, first, last, p, counter, count);
        else run<CHUNK, choose><<<cores, (threads<CHUNK>)>>>(on_gpu, first, last, p, counter, count);
    };
    if (choose && ops[first].kind == GUESS && ops[first].rows > 1)
        resume<<<cores, RANK>>>((const Guesser *)ops[first].w, ops[first].rows, first, last, p, counter, count);
    else if (choose) start(std::true_type{});
    else start(std::false_type{});
    for (int n = first; n + 1 < last; n++) count += (ops[n].wait && !ops[n].skipped(p.tokens)) * cores;
    check(cudaGetLastError());
    if (finish) check(cudaDeviceSynchronize());
}

// ---------- at load ----------

__global__ void turn_weights(Format format, int rows, int cols, const uint8_t *w, uint8_t *out, size_t bytes) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= bytes) return;
    if (format == NVFP4) {              // a byte holds rows r and r + 8
        const size_t c = i / (rows / 2), at = i % (rows / 2), r = at / 8 * 16 + at % 8;
        auto get = [&](size_t r) { return w[r * (cols / 2) + c / 2] >> c % 2 * 4 & 15; };
        out[i] = get(r) | get(r + 8) << 4;
    } else out[i] = w[size_t(turned_row(i % rows / 8, i % 8)) * cols + i / rows];
}

void turn(Format format, int rows, int cols, const void *w, const void *s, void *w_out, void *s_out) {
    const size_t weights = size_t(rows) * cols / (format == NVFP4 ? 2 : 1), blocks = cols / (format == NVFP4 ? Nvfp4::SHARE : Mxfp8::SHARE);
    turn_weights<<<int((weights + 255) / 256), 256>>>(format, rows, cols, (const uint8_t *)w, (uint8_t *)w_out, weights);
    turn_weights<<<int((rows * blocks + 255) / 256), 256>>>(MXFP8, rows, int(blocks), (const uint8_t *)s, (uint8_t *)s_out, rows * blocks);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
}

// A block's step is 1/16 of its largest weight. It has 3 digits like the weights, so it fits in a byte with 5 bits for its
// size. Blocks that are much smaller than the largest one get a larger step than they need. A thread rounds a whole row.
FN float exact_weight(uint32_t w, uint32_t s) { return place((w & 0x7f) << 20) * 0x1p120f * place(s << 23); }
FN int largest(const uint8_t *w, uint32_t s) {
    float most = 0;
    for (int c = 0; c < 32; c++) most = fmaxf(most, exact_weight(w[c], s));
    return __float_as_int(most) >> 20;
}
__global__ void largest_block(const uint8_t *w, const uint8_t *s, int *top) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    for (size_t b = size_t(row) * (WIDTH / 32), n = 0; n < WIDTH / 32; n++, b++) atomicMax(top, largest(w + b * 32, s[b]));
}
__global__ void round_rows(const uint8_t *w, const uint8_t *s, Rough rough, int least) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    float error = 0;
    for (size_t b = size_t(row) * (WIDTH / 32), n = 0; n < WIDTH / 32; n++, b++) {
        const int code = max(largest(w + b * 32, s[b]), least);
        const float step = place(uint32_t(code) << 20) / 16;
        uint32_t h[4] = {0, 0, 0, 0}, l = 0;
        for (int c = 0; c < 32; c++) {
            const uint32_t q = w[b * 32 + c];
            const float v = exact_weight(q, s[b]) * (q & 128 ? -1 : 1);
            const int k = min(max(int(floorf(v / step + 16)), 0), 31);
            const float e = v - (k - 15.5f) * step;
            error += e * e;
            h[c / 8] |= uint32_t(k >> 1) << c % 8 * 4;
            l |= uint32_t(k & 1) << c;
        }
        rough.high[b] = {h[0], h[1], h[2], h[3]};
        rough.low[b] = l;
        rough.steps[b] = code - least;
    }
    rough.lost[row] = sqrtf(error) * 1.001f;
}

void round_head(const void *w, const void *s, Rough &rough) {
    int *top, most;
    check(cudaMalloc(&top, 4));
    check(cudaMemset(top, 0, 4));
    largest_block<<<VOCAB / 256, 256>>>((const uint8_t *)w, (const uint8_t *)s, top);
    check(cudaGetLastError());
    check(cudaMemcpy(&most, top, 4, cudaMemcpyDeviceToHost));
    check(cudaFree(top));
    const int least = ((most >> 3) - 31) << 3;          // 32 sizes, up to the largest one
    rough.scale = ldexpf(1, (least >> 3) - 64 - 4);     // the kernel takes a step's size from 64 up, and a step is 1/16
    round_rows<<<VOCAB / 256, 256>>>((const uint8_t *)w, (const uint8_t *)s, rough, least);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
}
