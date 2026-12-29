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

// Each format provides: N, how many weights to read at a time, and how to read the i-th such piece of a row.
struct NVFP4 {
    enum { N = 16 };
    static void read(device const uchar *w, device const uchar *s, uint i, thread float4 *out) {
        const uint2 p = ((device const uint2 *)w)[i];
        const float scale = e4m3(s[i]);
        for (uint j = 0; j < 4; j++) {
            const uint q = p[j / 2] >> (j % 2 * 16);
            out[j] = scale * float4(E2M1[q & 15], E2M1[q >> 4 & 15], E2M1[q >> 8 & 15], E2M1[q >> 12 & 15]);
        }
    }
    static uint row_bytes(uint cols) { return cols / 2; }
    static uint row_scales(uint cols) { return cols / 16; }
};

struct MXFP8 {
    enum { N = 8 };
    static void read(device const uchar *w, device const uchar *s, uint i, thread float4 *out) {
        device const uchar4 *p = (device const uchar4 *)(w + i * 8);
        const float scale = as_type<float>(uint(s[i / 4]) << 23);     // 2^(byte - 127) is just a float's exponent
        for (uint j = 0; j < 2; j++) {
            const uint4 b = uint4(p[j]);
            out[j] = scale * float4(e4m3(b.x), e4m3(b.y), e4m3(b.z), e4m3(b.w));
        }
    }
    static uint row_bytes(uint cols) { return cols; }
    static uint row_scales(uint cols) { return cols / 32; }
};

struct BF16 {
    enum { N = 8 };
    static void read(device const uchar *w, device const uchar *, uint i, thread float4 *out) {
        device const ushort4 *p = (device const ushort4 *)(w + i * 16);
        for (uint j = 0; j < 2; j++) out[j] = as_type<float4>(uint4(p[j]) << 16);
    }
    static uint row_bytes(uint cols) { return cols * 2; }
    static uint row_scales(uint) { return 0; }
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

// One token. A SIMD group works on ROWS rows together and its lanes split the columns, so the lanes read
// neighbouring bytes and one wide memory request serves all 32.
template <typename F>
kernel void matvec(MAT_ARGS, uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = g * ROWS, wb = F::row_bytes(a.cols), sb = F::row_scales(a.cols);
    w += row * wb;
    s += row * sb;
    float acc[ROWS];
    for (uint r = 0; r < ROWS; r++) acc[r] = 0;
    for (uint i = lane; i < a.cols / F::N; i += 32) {
        float4 in[F::N / 4], v[F::N / 4];
        for (uint j = 0; j < F::N / 4; j++) in[j] = ((device const float4 *)(x + i * F::N))[j];
        for (uint r = 0; r < ROWS; r++) {
            F::read(w + r * wb, s + r * sb, i, v);
            for (uint j = 0; j < F::N / 4; j++) acc[r] += dot(v[j], in[j]);
        }
    }
    for (uint r = 0; r < ROWS; r++) {
        float o = simd_sum(acc[r]) * a.scale2;
        if (lane != 0) continue;
        if (RELU2) { o = max(o, 0.0f); o *= o; }
        if (HAS_MUL) o *= mul[row + r];
        if (HAS_ADD) o += add[row + r];
        y[row + r] = o;
    }
}

// GROUP tokens. One thread computes one row for all of them, so each decoded weight is used GROUP times.
template <typename F>
kernel void mat(MAT_ARGS, uint2 g [[thread_position_in_grid]]) {
    const uint row = g.x, t0 = g.y * GROUP;
    w += row * F::row_bytes(a.cols);
    s += row * F::row_scales(a.cols);
    float acc[GROUP];
    for (uint t = 0; t < GROUP; t++) acc[t] = 0;
    for (uint i = 0; i < a.cols / F::N; i++) {
        float4 v[F::N / 4];
        F::read(w, s, i, v);
        for (uint t = 0; t < GROUP; t++) {
            device const float4 *in = (device const float4 *)(x + (t0 + t) * a.in_stride + i * F::N);
            for (uint j = 0; j < F::N / 4; j++) acc[t] += dot(v[j], in[j]);
        }
    }
    for (uint t = 0; t < GROUP; t++) {
        const uint at = (t0 + t) * a.out_stride + row;
        float o = acc[t] * a.scale2;
        if (RELU2) { o = max(o, 0.0f); o *= o; }
        if (HAS_MUL) o *= mul[row];
        if (HAS_ADD) o += add[at];
        y[at] = o;
    }
}

typedef decltype(matvec<BF16>) vec_t;
typedef decltype(mat<BF16>) mat_t;
template [[host_name("vec_nvfp4")]] kernel vec_t matvec<NVFP4>;
template [[host_name("vec_mxfp8")]] kernel vec_t matvec<MXFP8>;
template [[host_name("vec_bf16")]] kernel vec_t matvec<BF16>;
template [[host_name("mat_nvfp4")]] kernel mat_t mat<NVFP4>;
template [[host_name("mat_mxfp8")]] kernel mat_t mat<MXFP8>;
template [[host_name("mat_bf16")]] kernel mat_t mat<BF16>;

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
    float a = hist[c], b = hist[CONV + c], d = hist[2 * CONV + c];
    const float4 k = float4(w[4 * c], w[4 * c + 1], w[4 * c + 2], w[4 * c + 3]);
    for (uint t = 0; t < r.tokens; t++) {
        const float now = x[t * CONV + c];
        const float y = dot(k, float4(a, b, d, now));
        x[t * CONV + c] = y / (1 + exp(-y));
        a = b; b = d; d = now;
    }
    hist[c] = a; hist[CONV + c] = b; hist[2 * CONV + c] = d;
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

// One SIMD group per query head and token. Each lane takes every 32nd past token and keeps its own running
// softmax, rescaled whenever it meets a larger score; the lanes are combined at the end.
kernel void attention(device const float *q [[buffer(0)]],
                      device const half *kc [[buffer(1)]],
                      device const half *vc [[buffer(2)]],
                      device float *out [[buffer(3)]],
                      constant RunArgs &r [[buffer(4)]],
                      uint2 g [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint kv = g.x / (QHEADS / KVHEADS), n = r.pos + g.y + 1;
    device const float4 *qh = (device const float4 *)(q + (g.y * QHEADS + g.x) * HDIM);
    float4 qv[HDIM / 4], acc[HDIM / 4];
    for (uint i = 0; i < HDIM / 4; i++) { qv[i] = qh[i] * rsqrt(float(HDIM)); acc[i] = 0; }
    float top = -1e30f, sum = 0;
    for (uint p = lane; p < n; p += 32) {
        device const half4 *k = (device const half4 *)(kc + (kv * r.ctx + p) * HDIM);
        device const half4 *v = (device const half4 *)(vc + (kv * r.ctx + p) * HDIM);
        float score = 0;
        for (uint i = 0; i < HDIM / 4; i++) score += dot(qv[i], float4(k[i]));
        const float new_top = max(top, score);
        const float keep = exp(top - new_top), e = exp(score - new_top);
        sum = sum * keep + e;
        for (uint i = 0; i < HDIM / 4; i++) acc[i] = acc[i] * keep + e * float4(v[i]);
        top = new_top;
    }
    const float share = exp(top - simd_max(top));
    const float inv = 1 / simd_sum(sum * share);
    device float4 *o = (device float4 *)(out + (g.y * QHEADS + g.x) * HDIM);
    for (uint i = 0; i < HDIM / 4; i++) {
        const float4 total = simd_sum(acc[i] * share) * inv;
        if (lane == 0) o[i] = total;
    }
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
