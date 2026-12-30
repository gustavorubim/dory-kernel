// Dory2.0 kernels. The maths is in docs/MODEL.md. shared.h is pasted in front of this file at build time.
#include <metal_stdlib>
using namespace metal;

// ---------- number formats ----------

// Small floats are laid out like a half, only with a narrower exponent that has another offset. So in the right position
// their bits are a half too: the value divided by 2^14 for E2M1, and by 2^8 for E4M3. The sign has to end up a few bits
// higher than the rest. Shifting signed numbers fills that gap with copies of it, which the masks clear.
inline half4 e2m1(ushort q) { return as_type<half4>(short4(ushort4(q) << ushort4(12, 8, 4, 0)) >> 3 & short(0x8E00)); }
inline half4 e4m3(char4 b) { return as_type<half4>(short4(b) << 7 & short(0xBF80)); }
constant float UP4 = 0x1p14f, UP8 = 0x1p8f;

// Each format provides: N, how many weights to read at a time, and how to read the i-th such piece of a row.
struct NVFP4 {
    enum { N = 16 };
    struct Block { uint2 bits; float scale; };
    static Block load(device const uchar *w, device const uchar *s, uint i) {
        return {((device const uint2 *)w)[i], e4m3(char4(s[i])).x * (UP4 * UP8)};
    }
    static float4 four(Block b, uint j) { return b.scale * float4(e2m1(as_type<ushort2>(b.bits[j / 2])[j % 2])); }
    static uint row_bytes(uint cols) { return cols / 2; }
    static uint row_scales(uint cols) { return cols / 16; }
};

struct MXFP8 {
    enum { N = 8 };
    struct Block { char4 bytes[2]; float scale; };
    static Block load(device const uchar *w, device const uchar *s, uint i) {
        device const char4 *p = (device const char4 *)(w + i * 8);
        return {{p[0], p[1]}, as_type<float>(uint(s[i / 4]) << 23) * UP8};     // 2^(byte - 127) is just a float's exponent
    }
    static float4 four(Block b, uint j) { return b.scale * float4(e4m3(b.bytes[j])); }
    static uint row_bytes(uint cols) { return cols; }
    static uint row_scales(uint cols) { return cols / 32; }
};

struct BF16 {
    enum { N = 8 };
    struct Block { ushort4 half_floats[2]; };
    static Block load(device const uchar *w, device const uchar *, uint i) {
        device const ushort4 *p = (device const ushort4 *)(w + i * 16);
        return {{p[0], p[1]}};
    }
    static float4 four(Block b, uint j) { return as_type<float4>(uint4(b.half_floats[j]) << 16); }
    static uint row_bytes(uint cols) { return cols * 2; }
    static uint row_scales(uint) { return 0; }
};

// The guesser's 8-bit numbers. Their scales are applied to the input and the output.
struct INT8 {
    enum { N = 8 };
    struct Block { char4 bytes[2]; };
    static Block load(device const uchar *w, device const uchar *, uint i) {
        device const char4 *p = (device const char4 *)(w + i * 8);
        return {{p[0], p[1]}};
    }
    static float4 four(Block b, uint j) { return float4(b.bytes[j]); }
    static uint row_bytes(uint cols) { return cols; }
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
    static Block load(device const uchar *w, device const uchar *s, uint i) {
        device const uint *p = (device const uint *)(w + i / 2 * 20);
        const uint odd = i % 2;
        return {{p[odd * 2], p[odd * 2 + 1]}, p[4] >> (odd * 4), step(s[i / 2])};
    }
    static float4 four(Block b, uint j) {
        const uint upper = b.upper[j / 2] >> (j % 2 * 4) & 0x0F0F0F0F, lowest = b.lowest >> j & 0x01010101;
        return fma(float4(as_type<uchar4>(upper << 1 | lowest)), b.scale, -15.5f * b.scale);
    }
    static uint row_bytes(uint cols) { return cols / 32 * 20; }
    static uint row_scales(uint cols) { return cols / 32; }
};

template <typename F> void read(device const uchar *w, device const uchar *s, uint i, thread float4 *out) {
    const typename F::Block b = F::load(w, s, i);
    for (uint j = 0; j < F::N / 4; j++) out[j] = F::four(b, j);
}

// Formats stored by column: four(...) reads rows r to r+3 of column c, still to be multiplied by scale(...).
struct NVFP4C {
    static float4 four(device const uchar *w, uint rows, uint r, uint c) {
        return float4(e2m1(*(device const ushort *)(w + c * (rows / 2) + r / 2)));
    }
    static float4 scale(device const uchar *s, uint rows, uint r, uint c) {
        return float4(e4m3(*(device const char4 *)(s + c / 16 * rows + r))) * (UP4 * UP8);
    }
};

struct MXFP8C {
    static float4 four(device const uchar *w, uint rows, uint r, uint c) {
        return float4(e4m3(*(device const char4 *)(w + c * rows + r)));
    }
    static float4 scale(device const uchar *s, uint rows, uint r, uint c) {
        return as_type<float4>(uint4(*(device const uchar4 *)(s + c / 32 * rows + r)) << 23) * UP8;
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

// Without this, the compiler gives up on unrolling when a kernel holds many matrices. Its arrays then live in slow
// memory instead of registers, and it runs about three times slower.
#define UNROLL _Pragma("clang loop unroll(full)")

// One to four tokens (NT). A SIMD group works on ROWS rows together and its lanes split the columns, so the lanes
// read neighbouring bytes and one wide memory request serves all 32. Each weight is read once for all tokens.
template <typename F, uint NT>
kernel void matvec(MAT_ARGS, uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = g * ROWS, wb = F::row_bytes(a.cols), sb = F::row_scales(a.cols);
    w += row * wb;
    s += row * sb;
    float acc[ROWS][NT];
    for (uint r = 0; r < ROWS; r++)
        for (uint t = 0; t < NT; t++) acc[r][t] = 0;
    for (uint i = lane; i < a.cols / F::N; i += 32) {
        // Four columns at a time: holding a whole block of inputs for 4 tokens needs more registers than there are.
        typename F::Block block[ROWS];
        for (uint r = 0; r < ROWS; r++) block[r] = F::load(w + r * wb, s + r * sb, i);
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

// The next two kernels multiply up to four tokens (NT) that are mostly exact zeros. A column of weights only matters if
// its input is not zero for at least one token. The first kernel lists those columns, with the inputs of all tokens.
template <uint NT> struct Inputs { typedef vec<float, NT> Of; };
template <> struct Inputs<1> { typedef float Of; };

template <uint NT>
kernel void list(device const float *x [[buffer(0)]],
                 device uint *count [[buffer(1)]],
                 device ushort *column [[buffer(2)]],
                 device typename Inputs<NT>::Of *input [[buffer(3)]],
                 constant MatArgs &a [[buffer(4)]],
                 constant uint &tokens [[buffer(5)]],
                 threadgroup uint *found [[threadgroup(0)]],
                 uint sg [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
    enum { EACH = 12 };     // columns per thread
    float v[EACH][NT];
    bool live[EACH];
    uint mine = 0, before = 0, all = 0;
    UNROLL for (uint j = 0; j < EACH; j++) {
        live[j] = false;
        UNROLL for (uint t = 0; t < NT; t++) {
            v[j][t] = t < tokens ? x[t * a.in_stride + (sg * EACH + j) * 32 + lane] : 0;
            live[j] |= v[j][t] != 0;
        }
        mine += live[j];
    }
    mine = simd_sum(mine);
    if (lane == 0) found[sg] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 32; i++) { if (i < sg) before += found[i]; all += found[i]; }
    UNROLL for (uint j = 0; j < EACH; j++) {
        const uint at = before + simd_prefix_exclusive_sum(uint(live[j]));
        if (live[j]) {
            column[at] = (sg * EACH + j) * 32 + lane;
            UNROLL for (uint t = 0; t < NT; t++) ((device float *)(input + at))[t] = v[j][t];
        }
        before += simd_sum(uint(live[j]));
    }
    if (sg == 0 && lane == 0) *count = all;
}

// The matrix is stored by column. A threadgroup takes an equal share of the listed columns, with all their rows, 8 per
// lane. It asks for AHEAD columns at once, because it would wait for each of them. gather() adds up the shares.
template <typename F, uint NT>
kernel void skip(device const uchar *w [[buffer(0)]],
                 device const uchar *s [[buffer(1)]],
                 device const typename Inputs<NT>::Of *input [[buffer(2)]],
                 device typename Inputs<NT>::Of *part [[buffer(3)]],
                 constant MatArgs &a [[buffer(4)]],
                 device const uint &count [[buffer(5)]],
                 device const ushort *column [[buffer(6)]],
                 uint g [[threadgroup_position_in_grid]],
                 uint me [[thread_position_in_threadgroup]]) {
    typedef typename Inputs<NT>::Of In;
    enum { AHEAD = 4 };
    const uint row = me * 8, from = count * g / SHARES, to = count * (g + 1) / SHARES;
    In acc[8];
    UNROLL for (uint r = 0; r < 8; r++) acc[r] = 0;
    for (uint k = from; k < to; k += AHEAD) {
        In in[AHEAD];
        float4 lo[AHEAD], hi[AHEAD];
        UNROLL for (uint j = 0; j < AHEAD; j++) {
            const uint at = k + j, c = column[at < to ? at : k];
            in[j] = at < to ? input[at] : In(0);
            lo[j] = F::four(w, a.rows, row, c) * F::scale(s, a.rows, row, c);
            hi[j] = F::four(w, a.rows, row + 4, c) * F::scale(s, a.rows, row + 4, c);
        }
        UNROLL for (uint j = 0; j < AHEAD; j++)
            UNROLL for (uint r = 0; r < 4; r++) { acc[r] += lo[j][r] * in[j]; acc[r + 4] += hi[j][r] * in[j]; }
    }
    UNROLL for (uint r = 0; r < 8; r++) part[g * WIDTH + (me % 32) + (me / 32 * 8 + r) * 32] = acc[r];
}

template <uint NT>
kernel void gather(device const typename Inputs<NT>::Of *part [[buffer(2)]],
                   device float *y [[buffer(3)]],
                   constant MatArgs &a [[buffer(4)]],
                   device const float *mul [[buffer(5), function_constant(HAS_MUL)]],
                   device const float *add [[buffer(6), function_constant(HAS_ADD)]],
                   constant uint &tokens [[buffer(7)]],
                   uint i [[thread_position_in_grid]]) {
    typename Inputs<NT>::Of sum = 0;
    UNROLL for (uint g = 0; g < SHARES; g++) sum += part[g * WIDTH + i];
    const uint row = i / 256 * 256 + i % 32 * 8 + i / 32 % 8;       // the order in which skip() writes them
    UNROLL for (uint t = 0; t < NT; t++) {
        const uint at = t * a.out_stride + row;
        if (t < tokens) y[at] = finish(((thread float *)&sum)[t] * a.scale2, row, at, mul, add);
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
            read<F>(w + (row + r) * F::row_bytes(a.cols), s + (row + r) * F::row_scales(a.cols), c / F::N + i, v);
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
            const float4 v = F::four(w, a.rows, row + r, c + i) * F::scale(s, a.rows, row + r, c + i);
            for (uint j = 0; j < 4; j++) tile[(r + j) * TILE_COLS + i] = v[j];
        }
    }
};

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
template [[host_name("vec1_int8")]] kernel vec_t matvec<INT8, 1>;
template [[host_name("vec2_int8")]] kernel vec_t matvec<INT8, 2>;
template [[host_name("vec4_int8")]] kernel vec_t matvec<INT8, 4>;
template [[host_name("list1")]] kernel decltype(list<1>) list<1>;
template [[host_name("list2")]] kernel decltype(list<2>) list<2>;
template [[host_name("list4")]] kernel decltype(list<4>) list<4>;
template [[host_name("gather1")]] kernel decltype(gather<1>) gather<1>;
template [[host_name("gather2")]] kernel decltype(gather<2>) gather<2>;
template [[host_name("gather4")]] kernel decltype(gather<4>) gather<4>;
template [[host_name("skip1_nvfp4")]] kernel decltype(skip<NVFP4C, 1>) skip<NVFP4C, 1>;
template [[host_name("skip2_nvfp4")]] kernel decltype(skip<NVFP4C, 2>) skip<NVFP4C, 2>;
template [[host_name("skip4_nvfp4")]] kernel decltype(skip<NVFP4C, 4>) skip<NVFP4C, 4>;
template [[host_name("skip1_mxfp8")]] kernel decltype(skip<MXFP8C, 1>) skip<MXFP8C, 1>;
template [[host_name("skip2_mxfp8")]] kernel decltype(skip<MXFP8C, 2>) skip<MXFP8C, 2>;
template [[host_name("skip4_mxfp8")]] kernel decltype(skip<MXFP8C, 4>) skip<MXFP8C, 4>;
template [[host_name("mat_nvfp4")]] kernel mat_t mat<ByRow<NVFP4>>;
template [[host_name("mat_mxfp8")]] kernel mat_t mat<ByRow<MXFP8>>;
template [[host_name("mat_bf16")]] kernel mat_t mat<ByRow<BF16>>;
template [[host_name("mat_int8")]] kernel mat_t mat<ByRow<INT8>>;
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

// The recurrent state. A SIMD group takes 8 rows of a value head, and four lanes share the 64 columns of a row.
// For every token, S answers to three keys and changes after each, S += s k, and then it answers to a query. All four
// answers are worked out before S changes, because it is known what each change adds to the later ones: s (k . next key).
kernel void gdp(device const float *x [[buffer(0)]],
                device const float *ga [[buffer(1)]],
                device const float *gb [[buffer(2)]],
                device const float *rate [[buffer(3)]],      // exp(A_log)
                device const float *bias [[buffer(4)]],      // dt_bias
                device float4 *state [[buffer(5)]],
                device float *out [[buffer(6)]],
                constant RunArgs &r [[buffer(7)]],
                uint g [[threadgroup_position_in_grid]],
                uint lane [[thread_index_in_simdgroup]]) {
    enum { N = KDIM / 16, NEXT = KHEADS * KDIM / 4 };       // from a key to the next one. The query comes after the last key
    const uint head = g / 4, at = g * 8 + lane / 4;         // the value head, and the row among those of all heads
    state += at * KDIM / 4 + lane % 4;
    float4 S[N];
    UNROLL for (uint i = 0; i < N; i++) S[i] = state[i * 4];
    for (uint t = 0; t < r.tokens; t++) {
        device const float *row = x + t * CONV;
        device const float4 *key = (device const float4 *)(row + 9216) + head / (VHEADS / KHEADS) * KDIM / 4 + lane % 4;
        float4 a[N], b[N], c[N], q[N], own = 0;
        float3 with_a = 0, others = 0;                      // the products of the keys with each other
        UNROLL for (uint i = 0; i < N; i++) {
            a[i] = key[i * 4]; b[i] = key[i * 4 + NEXT]; c[i] = key[i * 4 + 2 * NEXT]; q[i] = key[i * 4 + 3 * NEXT];
            own += float4(dot(a[i], a[i]), dot(b[i], b[i]), dot(c[i], c[i]), dot(q[i], q[i]));
            with_a += float3(dot(a[i], b[i]), dot(a[i], c[i]), dot(a[i], q[i]));
            others += float3(dot(b[i], c[i]), dot(b[i], q[i]), dot(c[i], q[i]));
        }
        const float4 inv = rsqrt(quad_sum(own) + 1e-6f);
        with_a = quad_sum(with_a);
        others = quad_sum(others);

        const float z = ga[t * VHEADS + head] + bias[head];
        const float softplus = max(z, 0.0f) + log(1 + exp(-abs(z)));
        const float decay = exp(-rate[head] * softplus);
        float4 answer = 0;
        UNROLL for (uint i = 0; i < N; i++) {
            S[i] *= decay;
            answer += float4(dot(S[i], a[i]), dot(S[i], b[i]), dot(S[i], c[i]), dot(S[i], q[i]));
        }
        answer = quad_sum(answer);
        float3 v, gate;
        UNROLL for (uint m = 0; m < STEPS; m++) {
            v[m] = row[m * WIDTH + at];
            gate[m] = inv[m] / (1 + exp(-gb[(t * STEPS + m) * VHEADS + head]));
        }
        const float s0 = (v.x - answer.x * inv.x) * gate.x;
        const float s1 = (v.y - (answer.y + s0 * with_a.x) * inv.y) * gate.y;
        const float s2 = (v.z - (answer.z + s0 * with_a.y + s1 * others.x) * inv.z) * gate.z;
        if (lane % 4 == 0) out[t * WIDTH + at] = (answer.w + s0 * with_a.z + s1 * others.y + s2 * others.z) * inv.w * 0.125f;
        UNROLL for (uint i = 0; i < N; i++) S[i] += s0 * a[i] + s1 * b[i] + s2 * c[i];
    }
    if (r.keep)
        UNROLL for (uint i = 0; i < N; i++) state[i * 4] = S[i];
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
    cache[(r.pos + g.y) * KVHEADS * HDIM + g.x] = half(kv[g.y * KVHEADS * HDIM + g.x]);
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
    enum { NEXT = KVHEADS * HDIM / 4 };     // from a token to the next one
    const uint kv = g.x / (QHEADS / KVHEADS), n = r.pos + g.y + 1, at = (g.y * QHEADS + g.x) * 32 + lane;
    const float4 mine = q[at] * rsqrt(float(HDIM));
    kc += kv * 32 + lane;
    vc += kv * 32 + lane;
    float4 acc = 0;
    float top = -1e30f, sum = 0;
    for (uint p = sg; p < n; p += groups) {
        const float score = simd_sum(dot(mine, float4(kc[p * NEXT])));
        const float new_top = max(top, score);
        const float keep = exp(top - new_top), e = exp(score - new_top);
        sum = sum * keep + e;
        acc = acc * keep + e * float4(vc[p * NEXT]);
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

// out = state + gate * sigmoid(W u + bias) * alpha * (x - state); gate * alpha is precomputed.
kernel void update(device const float *state [[buffer(0)]],
                   device const float *x [[buffer(1)]],
                   device const float *wu [[buffer(2)]],
                   device const float *bias [[buffer(3)]],
                   device const float *gate_alpha [[buffer(4)]],
                   device float *out [[buffer(5)]],
                   uint2 g [[thread_position_in_grid]]) {
    const uint i = g.y * WIDTH + g.x;
    out[i] = state[i] + gate_alpha[g.x] / (1 + exp(-wu[i] - bias[g.x])) * (x[i] - state[i]);
}
