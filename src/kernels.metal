// Dory2.0 kernels. The maths is in docs/MODEL.md. shared.h is pasted in front of this file at build time.
#include <metal_stdlib>
using namespace metal;

// ---------- number formats ----------

constant float E2M1[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6};

// Moving E4M3's exponent and mantissa into a half's position gives the right value divided by 2^8,
// because the two formats store exponents with different offsets (7 and 15).
inline float e4m3(uint b) {
    return 256.0f * float(as_type<half>(ushort((b & 0x7f) << 7 | (b & 0x80) << 8)));
}

// Neighbouring scales are much alike, so 16 of them are stored as a base and 16 differences of four bits (pack_scales
// in dory.mm). First come all n differences, then the bases, then an overflow list. If a group's scales differ too
// much, its base is 255, and its differences are replaced by the place in the list where its 16 scales are.
inline uint scale_at(device const uchar *s, uint n, uint i) {
    const uint base = s[n / 2 + i / 16];
    if (base == 255) return s[n / 2 + n / 16 + *(device const uint *)(s + i / 16 * 8) * 16 + i % 16];
    return base + (s[i / 2] >> (i % 2 * 4) & 15);
}
inline uint4 four_scales_at(device const uchar *s, uint n, uint i) {
    const uint base = s[n / 2 + i / 16];
    if (base == 255) return uint4(*(device const uchar4 *)(s + n / 2 + n / 16 + *(device const uint *)(s + i / 16 * 8) * 16 + i % 16));
    return base + (uint4(*(device const ushort *)(s + i / 2)) >> uint4(0, 4, 8, 12) & 15);
}

// Each format provides: N, how many weights to read at a time, and how to read the i-th such piece of a row. w is where
// the row starts; s holds the scales of the whole matrix: n of them, of which the row's start at `first`.
struct NVFP4 {
    enum { N = 16 };
    struct Block { uint2 bits; float scale; };
    static Block load(device const uchar *w, device const uchar *s, uint n, uint first, uint i) {
        return {((device const uint2 *)w)[i], e4m3(scale_at(s, n, first + i))};
    }
    static float4 four(Block b, uint j) {
        const uint q = b.bits[j / 2] >> (j % 2 * 16);
        return b.scale * float4(E2M1[q & 15], E2M1[q >> 4 & 15], E2M1[q >> 8 & 15], E2M1[q >> 12 & 15]);
    }
    static uint row_bytes(uint cols) { return cols / 2; }
    static uint row_scales(uint cols) { return cols / 16; }
};

struct MXFP8 {
    enum { N = 8 };
    struct Block { uchar4 bytes[2]; float scale; };
    static Block load(device const uchar *w, device const uchar *s, uint n, uint first, uint i) {
        device const uchar4 *p = (device const uchar4 *)(w + i * 8);
        return {{p[0], p[1]}, as_type<float>(scale_at(s, n, first + i / 4) << 23)};     // 2^(byte - 127) is just a float's exponent
    }
    static float4 four(Block v, uint j) {
        const uint4 b = uint4(v.bytes[j]);
        return v.scale * float4(e4m3(b.x), e4m3(b.y), e4m3(b.z), e4m3(b.w));
    }
    static uint row_bytes(uint cols) { return cols; }
    static uint row_scales(uint cols) { return cols / 32; }
};

struct BF16 {
    enum { N = 8 };
    struct Block { ushort4 half_floats[2]; };
    static Block load(device const uchar *w, device const uchar *, uint, uint, uint i) {
        device const ushort4 *p = (device const ushort4 *)(w + i * 16);
        return {{p[0], p[1]}};
    }
    static float4 four(Block b, uint j) { return as_type<float4>(uint4(b.half_floats[j]) << 16); }
    static uint row_bytes(uint cols) { return cols * 2; }
    static uint row_scales(uint) { return 0; }
};

// The rough copy of the output head (Head in dory.mm): 32 weights in 20 bytes, upper four bits first, then the lowest.
// The four weights of a group lie in four different bytes, so one shift and one mask on a uint unpack all four.
// It is read in halves: whole blocks for 4 rows and the inputs of 4 tokens do not fit in the registers.
struct FIVE {
    enum { N = 16 };
    struct Block { uint2 upper; uint lowest; float scale; };
    // Upper four bits: the exact block's scale. Lower four: how many eighths to add to 8 times that (Head::step).
    static float step(uint b) { return as_type<float>(((HEAD_SCALE + 3 + (b >> 4)) << 23) + ((b & 15) << 20)); }
    static Block load(device const uchar *w, device const uchar *s, uint, uint first, uint i) {
        device const uint *p = (device const uint *)(w + i / 2 * 20);
        const uint odd = i % 2;
        return {{p[odd * 2], p[odd * 2 + 1]}, p[4] >> (odd * 4), step(s[first + i / 2])};
    }
    static float4 four(Block b, uint j) {
        const uint upper = b.upper[j / 2] >> (j % 2 * 4) & 0x0F0F0F0F, lowest = b.lowest >> j & 0x01010101;
        return fma(float4(as_type<uchar4>(upper << 1 | lowest)), b.scale, -15.5f * b.scale);
    }
    static uint row_bytes(uint cols) { return cols / 32 * 20; }
    static uint row_scales(uint cols) { return cols / 32; }
};

template <typename F> void read(device const uchar *w, device const uchar *s, uint n, uint first, uint i, thread float4 *out) {
    const typename F::Block b = F::load(w, s, n, first, i);
    for (uint j = 0; j < F::N / 4; j++) out[j] = F::four(b, j);
}

// Formats stored by column: four(...) reads rows r to r+3 of column c, unscaled; scale(...) their scales.
struct NVFP4C {
    static float4 four(device const uchar *w, uint rows, uint r, uint c) {
        const uint q = *(device const ushort *)(w + c * (rows / 2) + r / 2);
        return float4(E2M1[q & 15], E2M1[q >> 4 & 15], E2M1[q >> 8 & 15], E2M1[q >> 12]);
    }
    static float4 scale(device const uchar *s, constant MatArgs &a, uint r, uint c) {
        const uint4 b = four_scales_at(s, a.rows * (a.cols / 16), c / 16 * a.rows + r);
        return float4(e4m3(b.x), e4m3(b.y), e4m3(b.z), e4m3(b.w));
    }
};

struct MXFP8C {
    static float4 four(device const uchar *w, uint rows, uint r, uint c) {
        const uint4 b = uint4(*(device const uchar4 *)(w + c * rows + r));
        return float4(e4m3(b.x), e4m3(b.y), e4m3(b.z), e4m3(b.w));
    }
    static float4 scale(device const uchar *s, constant MatArgs &a, uint r, uint c) {
        return as_type<float4>(four_scales_at(s, a.rows * (a.cols / 32), c / 32 * a.rows + r) << 23);
    }
};

// ---------- matrix multiply ----------
// y[token][row] = act(W[row] . x[token]) * mul[row] + add[token][row]

constant bool RELU2 [[function_constant(0)]];
constant bool HAS_MUL [[function_constant(1)]];
constant bool HAS_ADD [[function_constant(2)]];

#define MAT_ARGS \
    device const uchar *w [[buffer(0)]], \
    device const uchar *s [[buffer(1)]], \
    device const float *x [[buffer(2)]], \
    device float *y [[buffer(3)]], \
    constant MatArgs &a [[buffer(4)]], \
    device const float *mul [[buffer(5), function_constant(HAS_MUL)]], \
    device const float *add [[buffer(6), function_constant(HAS_ADD)]]

inline float finish(float o, uint row, uint at, device const float *mul, device const float *add) {
    if (RELU2) { o = max(o, 0.0f); o *= o; }
    if (HAS_MUL) o *= mul[row];
    if (HAS_ADD) o += add[at];
    return o;
}

// One to four tokens (NT). A SIMD group works on ROWS rows together and its lanes split the columns, so the lanes
// read neighbouring bytes and one wide memory request serves all 32. Each weight is read once for all tokens.
template <typename F, uint NT>
kernel void matvec(MAT_ARGS, uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = g * ROWS, wb = F::row_bytes(a.cols), sb = F::row_scales(a.cols);
    w += row * wb;
    float acc[ROWS][NT];
    for (uint r = 0; r < ROWS; r++)
        for (uint t = 0; t < NT; t++) acc[r][t] = 0;
    for (uint i = lane; i < a.cols / F::N; i += 32) {
        // Four columns at a time: holding a whole block of inputs for 4 tokens needs more registers than there are.
        typename F::Block block[ROWS];
        for (uint r = 0; r < ROWS; r++) block[r] = F::load(w + r * wb, s, a.rows * sb, (row + r) * sb, i);
        for (uint j = 0; j < F::N / 4; j++) {
            float4 in[NT];
            for (uint t = 0; t < NT; t++) in[t] = ((device const float4 *)(x + t * a.in_stride + i * F::N))[j];
            for (uint r = 0; r < ROWS; r++) {
                const float4 v = F::four(block[r], j);
                for (uint t = 0; t < NT; t++) acc[r][t] += dot(v, in[t]);
            }
        }
    }
    for (uint r = 0; r < ROWS; r++)
        for (uint t = 0; t < NT; t++) {
            const float o = simd_sum(acc[r][t]) * a.scale2;
            const uint at = t * a.out_stride + row + r;
            if (lane == 0) y[at] = finish(o, row + r, at, mul, add);
        }
}

// One token per threadgroup row, for inputs that are mostly exact zeros. The matrix is stored by column, so columns with a zero input are
// never read. A threadgroup owns SKIP_ROWS rows, its SIMD groups share the columns, and each lane keeps 8 rows.
template <typename F>
kernel void skip(MAT_ARGS,
                 threadgroup float4 *part [[threadgroup(0)]],
                 uint2 g [[threadgroup_position_in_grid]],
                 uint sg [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
    const uint row = g.x * SKIP_ROWS + lane * 8;
    x += g.y * a.in_stride;
    float4 lo = 0, hi = 0;
    for (uint c = sg * 16; c < a.cols; c += SKIP_GROUPS * 16) {
        const float4x4 in = *(device const float4x4 *)(x + c);
        uint todo = 0;      // one bit per non-zero input
        for (uint i = 0; i < 16; i++) todo |= uint(in[i / 4][i % 4] != 0) << i;
        if (!todo) continue;
        float4 l = 0, h = 0;
        for (; todo; todo &= todo - 1) {
            const uint i = ctz(todo);
            l += in[i / 4][i % 4] * F::four(w, a.rows, row, c + i);
            h += in[i / 4][i % 4] * F::four(w, a.rows, row + 4, c + i);
        }
        lo += l * F::scale(s, a, row, c);
        hi += h * F::scale(s, a, row + 4, c);
    }
    part[sg * 64 + lane * 2] = lo;
    part[sg * 64 + lane * 2 + 1] = hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= 2) return;
    const uint mine = sg * 32 + lane;       // 64 threads add up four rows each
    float4 sum = 0;
    for (uint i = 0; i < SKIP_GROUPS; i++) sum += part[i * 64 + mine];
    for (uint i = 0; i < 4; i++) {
        const uint r = g.x * SKIP_ROWS + mine * 4 + i, at = g.y * a.out_stride + r;
        y[at] = finish(sum[i] * a.scale2, r, at, mul, add);
    }
}

// Decodes this thread's share of a TILE_ROWS x TILE_COLS tile, for matrices stored by row and by column.
template <typename F>
struct ByRow {
    static void decode(device const uchar *w, device const uchar *s, constant MatArgs &a, uint row, uint c,
                       threadgroup float *tile, uint me, uint threads) {
        enum { PIECES = TILE_COLS / F::N };
        for (uint p = me; p < TILE_ROWS * PIECES; p += threads) {
            const uint r = p / PIECES, i = p % PIECES;
            float4 v[F::N / 4];
            const uint sb = F::row_scales(a.cols);
            read<F>(w + (row + r) * F::row_bytes(a.cols), s, a.rows * sb, (row + r) * sb, c / F::N + i, v);
            for (uint j = 0; j < F::N / 4; j++) ((threadgroup float4 *)(tile + r * TILE_COLS + i * F::N))[j] = v[j];
        }
    }
};

template <typename F>
struct ByColumn {
    static void decode(device const uchar *w, device const uchar *s, constant MatArgs &a, uint row, uint c,
                       threadgroup float *tile, uint me, uint threads) {
        for (uint p = me; p < TILE_ROWS / 4 * TILE_COLS; p += threads) {
            const uint r = p / TILE_COLS * 4, i = p % TILE_COLS;
            const float4 v = F::four(w, a.rows, row + r, c + i) * F::scale(s, a, row + r, c + i);
            for (uint j = 0; j < 4; j++) tile[(r + j) * TILE_COLS + i] = v[j];
        }
    }
};

// Without this, the compiler gives up on unrolling when a kernel holds many matrices. Its arrays then live in slow
// memory instead of registers, and it runs about three times slower.
#define UNROLL _Pragma("clang loop unroll(full)")

// Many tokens. A threadgroup owns TILE_ROWS rows and has one SIMD group per TILE_TOKENS tokens. Together they decode
// a tile of weights into threadgroup memory, then each multiplies it by its own tokens in 8x8 blocks.
template <typename Layout>
kernel void mat(MAT_ARGS,
                threadgroup float *tile [[threadgroup(0)]],
                threadgroup float *corner [[threadgroup(1)]],
                uint g [[threadgroup_position_in_grid]],
                uint sg [[simdgroup_index_in_threadgroup]],
                uint me [[thread_index_in_threadgroup]],
                uint threads [[threads_per_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
    enum { RB = TILE_ROWS / 8, TB = TILE_TOKENS / 8 };
    const uint row = g * TILE_ROWS, token = sg * TILE_TOKENS;
    x += token * a.in_stride;
    simdgroup_float8x8 acc[TB][RB];
    UNROLL for (uint t = 0; t < TB; t++)
        UNROLL for (uint r = 0; r < RB; r++) acc[t][r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint c = 0; c < a.cols; c += TILE_COLS) {
        Layout::decode(w, s, a, row, c, tile, me, threads);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < TILE_COLS; k += 8) {
            simdgroup_float8x8 mw[RB], mx[TB];
            UNROLL for (uint r = 0; r < RB; r++) simdgroup_load(mw[r], tile + r * 8 * TILE_COLS + k, TILE_COLS, ulong2(0), true);
            UNROLL for (uint t = 0; t < TB; t++) simdgroup_load(mx[t], x + t * 8 * a.in_stride + c + k, a.in_stride);
            UNROLL for (uint t = 0; t < TB; t++)
                UNROLL for (uint r = 0; r < RB; r++) simdgroup_multiply_accumulate(acc[t][r], mx[t], mw[r], acc[t][r]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    corner += sg * 64;
    UNROLL for (uint t = 0; t < TB; t++)
        UNROLL for (uint r = 0; r < RB; r++) {
            simdgroup_store(acc[t][r], corner, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint p = lane; p < 64; p += 32) {
                const uint to_row = row + r * 8 + p % 8, at = (token + t * 8 + p / 8) * a.out_stride + to_row;
                y[at] = finish(corner[p] * a.scale2, to_row, at, mul, add);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
}

typedef decltype(matvec<BF16, 1>) vec_t;
typedef decltype(skip<NVFP4C>) skip_t;
typedef decltype(mat<ByRow<BF16>>) mat_t;
template [[host_name("vec1_nvfp4")]] kernel vec_t matvec<NVFP4, 1>;
template [[host_name("vec2_nvfp4")]] kernel vec_t matvec<NVFP4, 2>;
template [[host_name("vec4_nvfp4")]] kernel vec_t matvec<NVFP4, 4>;
template [[host_name("vec1_mxfp8")]] kernel vec_t matvec<MXFP8, 1>;
template [[host_name("vec2_mxfp8")]] kernel vec_t matvec<MXFP8, 2>;
template [[host_name("vec4_mxfp8")]] kernel vec_t matvec<MXFP8, 4>;
template [[host_name("vec1_bf16")]] kernel vec_t matvec<BF16, 1>;
template [[host_name("vec2_bf16")]] kernel vec_t matvec<BF16, 2>;
template [[host_name("vec4_bf16")]] kernel vec_t matvec<BF16, 4>;
template [[host_name("vec1_five")]] kernel vec_t matvec<FIVE, 1>;
template [[host_name("vec2_five")]] kernel vec_t matvec<FIVE, 2>;
template [[host_name("vec4_five")]] kernel vec_t matvec<FIVE, 4>;
template [[host_name("skip_nvfp4")]] kernel skip_t skip<NVFP4C>;
template [[host_name("skip_mxfp8")]] kernel skip_t skip<MXFP8C>;
template [[host_name("mat_nvfp4")]] kernel mat_t mat<ByRow<NVFP4>>;
template [[host_name("mat_mxfp8")]] kernel mat_t mat<ByRow<MXFP8>>;
template [[host_name("mat_bf16")]] kernel mat_t mat<ByRow<BF16>>;
template [[host_name("matc_nvfp4")]] kernel mat_t mat<ByColumn<NVFP4C>>;
template [[host_name("matc_mxfp8")]] kernel mat_t mat<ByColumn<MXFP8C>>;

// ---------- norm ----------
// y = x / rms(x) * a + b + extra * m. One threadgroup of NORM_THREADS per token, so each thread owns 3 values.

constant bool HAS_B [[function_constant(3)]];
constant bool HAS_M [[function_constant(4)]];

kernel void norm(device const float *x [[buffer(0)]],
                 device float *y [[buffer(1)]],
                 device const float *a [[buffer(2)]],
                 device const float *b [[buffer(3), function_constant(HAS_B)]],
                 device const float *extra [[buffer(4), function_constant(HAS_M)]],
                 device const float *m [[buffer(5), function_constant(HAS_M)]],
                 threadgroup float *part [[threadgroup(0)]],
                 uint t [[threadgroup_position_in_grid]],
                 uint me [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
    x += t * WIDTH;
    y += t * WIDTH;
    float sum = 0;
    for (uint i = me; i < WIDTH; i += NORM_THREADS) sum += x[i] * x[i];
    sum = simd_sum(sum);
    if (lane == 0) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(simd_sum(part[lane]) / WIDTH + 1e-5f);
    for (uint i = me; i < WIDTH; i += NORM_THREADS) {
        float r = x[i] * inv * a[i];
        if (HAS_B) r += b[i];
        if (HAS_M) r += extra[t * WIDTH + i] * m[i];
        y[i] = r;
    }
}

// ---------- GDP ----------

// Causal convolution over the last 4 tokens, then SiLU, in place. One thread per channel walks through time.
kernel void conv(device float *x [[buffer(0)]],
                 device float *hist [[buffer(1)]],
                 device const float *w [[buffer(2)]],
                 constant RunArgs &r [[buffer(3)]],
                 uint c [[thread_position_in_grid]]) {
    float a = hist[(r.pos + RING - 3) % RING * CONV + c];
    float b = hist[(r.pos + RING - 2) % RING * CONV + c];
    float d = hist[(r.pos + RING - 1) % RING * CONV + c];
    const float4 k = float4(w[4 * c], w[4 * c + 1], w[4 * c + 2], w[4 * c + 3]);
    for (uint t = 0; t < r.tokens; t++) {
        const float now = x[t * CONV + c];
        const float y = dot(k, float4(a, b, d, now));
        x[t * CONV + c] = y / (1 + exp(-y));
        a = b; b = d; d = now;
        if (t + RING >= r.tokens) hist[(r.pos + t) % RING * CONV + c] = now;
    }
}

// The recurrent state. One SIMD group per value head; each lane keeps one 64-wide row of S in registers.
kernel void gdp(device const float *x [[buffer(0)]],
                device const float *ga [[buffer(1)]],
                device const float *gb [[buffer(2)]],
                device const float *rate [[buffer(3)]],      // exp(A_log)
                device const float *bias [[buffer(4)]],      // dt_bias
                device float4 *state [[buffer(5)]],
                device float *out [[buffer(6)]],
                constant RunArgs &r [[buffer(7)]],
                uint head [[threadgroup_position_in_grid]],
                uint lane [[thread_index_in_simdgroup]]) {
    state += (head * VDIM + lane) * (KDIM / 4);
    float4 S[KDIM / 4];
    for (uint i = 0; i < KDIM / 4; i++) S[i] = state[i];
    const uint khead = head / (VHEADS / KHEADS);
    for (uint t = 0; t < r.tokens; t++) {
        device const float *row = x + t * CONV;
        const float z = ga[t * VHEADS + head] + bias[head];
        const float softplus = max(z, 0.0f) + log(1 + exp(-abs(z)));
        const float decay = exp(-rate[head] * softplus);
        for (uint i = 0; i < KDIM / 4; i++) S[i] *= decay;
        for (uint m = 0; m < STEPS; m++) {
            device const float4 *k = (device const float4 *)(row + 9216 + m * 512 + khead * KDIM);
            float kk = 1e-6f, sk = 0;
            for (uint i = 0; i < KDIM / 4; i++) { kk += dot(k[i], k[i]); sk += dot(S[i], k[i]); }
            const float v = row[m * WIDTH + head * VDIM + lane];
            const float g = gb[t * STEPS * VHEADS + m * VHEADS + head];
            const float step = (v - sk * rsqrt(kk)) * rsqrt(kk) / (1 + exp(-g));
            for (uint i = 0; i < KDIM / 4; i++) S[i] += step * k[i];
        }
        device const float4 *q = (device const float4 *)(row + 10752 + khead * KDIM);
        float qq = 1e-6f, sq = 0;
        for (uint i = 0; i < KDIM / 4; i++) { qq += dot(q[i], q[i]); sq += dot(S[i], q[i]); }
        out[t * WIDTH + head * VDIM + lane] = sq * rsqrt(qq) * 0.125f;
    }
    if (r.keep)
        for (uint i = 0; i < KDIM / 4; i++) state[i] = S[i];
}

// o * silu(z), then an RMS norm over each of 8 groups of 384.
kernel void gdp_gate(device float *o [[buffer(0)]],
                     device const float *z [[buffer(1)]],
                     device const float *w [[buffer(2)]],
                     uint2 g [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint at = g.x * 384;
    o += g.y * WIDTH + at;
    z += g.y * WIDTH + at;
    float v[12], sum = 0;
    for (uint i = 0; i < 12; i++) {
        const uint j = i * 32 + lane;
        v[i] = o[j] * z[j] / (1 + exp(-z[j]));
        sum += v[i] * v[i];
    }
    const float inv = rsqrt(simd_sum(sum) / 384 + 1e-5f);
    for (uint i = 0; i < 12; i++) o[i * 32 + lane] = v[i] * inv * w[at + i * 32 + lane];
}

// ---------- attention ----------

kernel void kv_store(device const float *kv [[buffer(0)]],
                     device half *cache [[buffer(1)]],
                     constant RunArgs &r [[buffer(2)]],
                     uint2 g [[thread_position_in_grid]]) {
    cache[((g.x / HDIM) * r.ctx + r.pos + g.y) * HDIM + g.x % HDIM] = half(kv[g.y * KVHEADS * HDIM + g.x]);
}

// One threadgroup per query head and token. Its SIMD groups share the past tokens; inside one, each lane holds 4 of
// the 128 dimensions, so the lanes read neighbouring bytes. Each SIMD group keeps a running softmax that is rescaled
// whenever it meets a larger score, and the groups are combined at the end.
kernel void attention(device const float4 *q [[buffer(0)]],
                      device const half4 *kc [[buffer(1)]],
                      device const half4 *vc [[buffer(2)]],
                      device float4 *out [[buffer(3)]],
                      constant RunArgs &r [[buffer(4)]],
                      threadgroup float4 *part [[threadgroup(0)]],
                      threadgroup float2 *stat [[threadgroup(1)]],
                      uint2 g [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint groups [[simdgroups_per_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint kv = g.x / (QHEADS / KVHEADS), n = r.pos + g.y + 1, at = (g.y * QHEADS + g.x) * 32 + lane;
    const float4 mine = q[at] * rsqrt(float(HDIM));
    kc += kv * r.ctx * 32 + lane;
    vc += kv * r.ctx * 32 + lane;
    float4 acc = 0;
    float top = -1e30f, sum = 0;
    for (uint p = sg; p < n; p += groups) {
        const float score = simd_sum(dot(mine, float4(kc[p * 32])));
        const float new_top = max(top, score);
        const float keep = exp(top - new_top), e = exp(score - new_top);
        sum = sum * keep + e;
        acc = acc * keep + e * float4(vc[p * 32]);
        top = new_top;
    }
    part[sg * 32 + lane] = acc;
    if (lane == 0) stat[sg] = float2(top, sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    for (uint i = 0; i < groups; i++) top = max(top, stat[i].x);
    float4 total = 0;
    sum = 0;
    for (uint i = 0; i < groups; i++) {
        const float share = exp(stat[i].x - top);
        total += part[i * 32 + lane] * share;
        sum += stat[i].y * share;
    }
    out[at] = total / sum;
}

// ---------- the loop ----------

kernel void add(device const float *a [[buffer(0)]],
                device const float *b [[buffer(1)]],
                device float *y [[buffer(2)]],
                uint i [[thread_position_in_grid]]) {
    y[i] = a[i] + b[i];
}

// state += gate * sigmoid(W u + bias) * alpha * (x - state); gate * alpha is precomputed.
kernel void update(device float *state [[buffer(0)]],
                   device const float *x [[buffer(1)]],
                   device const float *wu [[buffer(2)]],
                   device const float *bias [[buffer(3)]],
                   device const float *gate_alpha [[buffer(4)]],
                   uint2 g [[thread_position_in_grid]]) {
    const uint i = g.y * WIDTH + g.x;
    state[i] += gate_alpha[g.x] / (1 + exp(-wu[i] - bias[g.x])) * (x[i] - state[i]);
}
