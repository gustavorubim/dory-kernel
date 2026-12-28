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

// Each format provides: how many weights share a scale, and how to read one such block of a row.
struct NVFP4 {
    enum { BLOCK = 16 };
    static void read(device const uchar *w, device const uchar *s, uint block, thread float4 *out) {
        device const uchar *p = w + block * 8;
        float scale = e4m3(s[block]);
        for (uint i = 0; i < 4; i++) {
            uint a = p[2 * i], b = p[2 * i + 1];
            out[i] = scale * float4(E2M1[a & 15], E2M1[a >> 4], E2M1[b & 15], E2M1[b >> 4]);
        }
    }
    static uint row_bytes(uint cols) { return cols / 2; }
};

struct MXFP8 {
    enum { BLOCK = 32 };
    static void read(device const uchar *w, device const uchar *s, uint block, thread float4 *out) {
        device const uchar4 *p = (device const uchar4 *)(w + block * 32);
        float scale = as_type<float>(uint(s[block]) << 23);     // 2^(byte - 127) is just a float's exponent
        for (uint i = 0; i < 8; i++) {
            uint4 b = uint4(p[i]);
            out[i] = scale * float4(e4m3(b.x), e4m3(b.y), e4m3(b.z), e4m3(b.w));
        }
    }
    static uint row_bytes(uint cols) { return cols; }
};

struct BF16 {
    enum { BLOCK = 16 };
    static void read(device const uchar *w, device const uchar *, uint block, thread float4 *out) {
        device const ushort4 *p = (device const ushort4 *)(w + block * 32);
        for (uint i = 0; i < 4; i++) out[i] = as_type<float4>(uint4(p[i]) << 16);
    }
    static uint row_bytes(uint cols) { return cols * 2; }
};

// ---------- matrix multiply ----------
// y[token][row] = act(W[row] . x[token]) * mul[row] + add[token][row]
// One thread computes one row, for NT tokens at once so each decoded weight is used NT times.

constant bool RELU2 [[function_constant(0)]];
constant bool HAS_MUL [[function_constant(1)]];
constant bool HAS_ADD [[function_constant(2)]];

template <typename F, uint NT>
kernel void mat(device const uchar *w [[buffer(0)]],
                device const uchar *s [[buffer(1)]],
                device const float *x [[buffer(2)]],
                device float *y [[buffer(3)]],
                constant MatArgs &a [[buffer(4)]],
                device const float *mul [[buffer(5), function_constant(HAS_MUL)]],
                device const float *add [[buffer(6), function_constant(HAS_ADD)]],
                uint2 g [[thread_position_in_grid]]) {
    const uint row = g.x, t0 = g.y * NT, blocks = a.cols / F::BLOCK;
    device const uchar *wr = w + row * F::row_bytes(a.cols);
    device const uchar *sr = s + row * blocks;
    float acc[NT];
    for (uint t = 0; t < NT; t++) acc[t] = 0;
    for (uint b = 0; b < blocks; b++) {
        float4 v[F::BLOCK / 4];
        F::read(wr, sr, b, v);
        for (uint t = 0; t < NT; t++) {
            device const float4 *in = (device const float4 *)(x + (t0 + t) * a.in_stride + b * F::BLOCK);
            float sum = 0;
            for (uint i = 0; i < F::BLOCK / 4; i++) sum += dot(v[i], in[i]);
            acc[t] += sum;
        }
    }
    for (uint t = 0; t < NT; t++) {
        const uint at = (t0 + t) * a.out_stride + row;
        float r = acc[t] * a.scale2;
        if (RELU2) { r = max(r, 0.0f); r *= r; }
        if (HAS_MUL) r *= mul[row];
        if (HAS_ADD) r += add[at];
        y[at] = r;
    }
}

typedef decltype(mat<BF16, 1>) mat_t;
template [[host_name("mat_nvfp4_1")]] kernel mat_t mat<NVFP4, 1>;
template [[host_name("mat_mxfp8_1")]] kernel mat_t mat<MXFP8, 1>;
template [[host_name("mat_bf16_1")]] kernel mat_t mat<BF16, 1>;
template [[host_name("mat_nvfp4_8")]] kernel mat_t mat<NVFP4, GROUP>;
template [[host_name("mat_mxfp8_8")]] kernel mat_t mat<MXFP8, GROUP>;
template [[host_name("mat_bf16_8")]] kernel mat_t mat<BF16, GROUP>;

// ---------- norm ----------
// y = x / rms(x) * a + b + extra * m. One SIMD group per token; each lane owns 96 values.

constant bool HAS_B [[function_constant(3)]];
constant bool HAS_M [[function_constant(4)]];

kernel void norm(device const float *x [[buffer(0)]],
                 device float *y [[buffer(1)]],
                 device const float *a [[buffer(2)]],
                 device const float *b [[buffer(3), function_constant(HAS_B)]],
                 device const float *extra [[buffer(4), function_constant(HAS_M)]],
                 device const float *m [[buffer(5), function_constant(HAS_M)]],
                 uint t [[threadgroup_position_in_grid]],
                 uint lane [[thread_index_in_simdgroup]]) {
    x += t * WIDTH;
    y += t * WIDTH;
    float sum = 0;
    for (uint i = lane; i < WIDTH; i += 32) sum += x[i] * x[i];
    const float inv = rsqrt(simd_sum(sum) / WIDTH + 1e-5f);
    for (uint i = lane; i < WIDTH; i += 32) {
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
