// The CPU's half of a big matrix multiply, on the M4's matrix unit (SME2). It has four 16x16 tiles of floats, and one
// instruction adds the outer product of two 16-wide vectors to a tile. We give it 32 rows of weights and 32 tokens at a
// time: for every column, four instructions do 32 x 32 = 1024 multiply-adds. Everything else is slow on that unit, about
// one vector operation per nanosecond, so the ordinary vector unit (NEON) decodes the weights.
#pragma once
#include <arm_neon.h>
#include <arm_sme.h>

#include <dispatch/dispatch.h>

#include <algorithm>
#include <atomic>
#include <bit>

#include "shared.h"

struct CpuJob {
    enum Weights { ROWS_4BIT, ROWS_FP8, COLUMNS_4BIT, COLUMNS_FP8 } kind;
    const uint8_t *w, *s;
    size_t rows, cols;              // the whole matrix
    size_t first;                   // the CPU computes rows first ... rows-1
    const float *x;                 // turned: tokens in panels of N, and within one, the N values of a column together
    float *y;
    size_t y_stride, tokens;
    float scale2;
    bool relu2;
    const float *mul, *add;         // may be null
};

namespace cpu {

constexpr size_t N = PANEL;         // rows and tokens per panel
typedef float32x4x4_t Sixteen;      // sixteen floats

// 4-bit codes to floats. In half precision only the top byte of these values isn't zero, so one table lookup gives it.
static inline Sixteen e2m1(uint8x8_t packed) {
    static const uint8_t top[16] = {0x00, 0x38, 0x3c, 0x3e, 0x40, 0x42, 0x44, 0x46, 0x80, 0xb8, 0xbc, 0xbe, 0xc0, 0xc2, 0xc4, 0xc6};
    const uint8x16_t code = vcombine_u8(vzip1_u8(vand_u8(packed, vdup_n_u8(15)), vshr_n_u8(packed, 4)),
                                        vzip2_u8(vand_u8(packed, vdup_n_u8(15)), vshr_n_u8(packed, 4)));
    const uint8x16_t high = vqtbl1q_u8(vld1q_u8(top), code), zero = vdupq_n_u8(0);
    const float16x8_t a = vreinterpretq_f16_u8(vzip1q_u8(zero, high)), b = vreinterpretq_f16_u8(vzip2q_u8(zero, high));
    return {vcvt_f32_f16(vget_low_f16(a)), vcvt_high_f32_f16(a), vcvt_f32_f16(vget_low_f16(b)), vcvt_high_f32_f16(b)};
}

// E4M3 bytes to floats, divided by 256: their bits moved into a half's position.
static inline Sixteen e4m3(uint8x16_t v) {
    const int8x16_t i = vreinterpretq_s8_u8(v);
    const int16x8_t keep = vdupq_n_s16(int16_t(0xbfff));
    const float16x8_t a = vreinterpretq_f16_s16(vandq_s16(vshll_n_s8(vget_low_s8(i), 7), keep));
    const float16x8_t b = vreinterpretq_f16_s16(vandq_s16(vshll_high_n_s8(i, 7), keep));
    return {vcvt_f32_f16(vget_low_f16(a)), vcvt_high_f32_f16(a), vcvt_f32_f16(vget_low_f16(b)), vcvt_high_f32_f16(b)};
}
static inline float power(uint8_t b) { return std::bit_cast<float>(uint32_t(b) << 23); }

// N rows of weights, decoded and turned, so that the N values of one column sit together.
static void decode_rows(const CpuJob &j, size_t row, float *out) {
    const bool four = j.kind == CpuJob::ROWS_4BIT;
    for (size_t r = row; r < row + N; r += 4, out += 4)
        for (size_t c = 0; c < j.cols; c += 16) {
            Sixteen v[4];
            for (size_t i = 0; i < 4; i++) {
                float scale;
                if (four) {
                    const uint32_t code = j.s[(r + i) * (j.cols / 16) + c / 16];        // positive, so no sign to place
                    scale = 256 * vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(code << 7))), 0);
                    v[i] = e2m1(vld1_u8(j.w + (r + i) * (j.cols / 2) + c / 2));
                } else {
                    scale = 256 * power(j.s[(r + i) * (j.cols / 32) + c / 32]);
                    v[i] = e4m3(vld1q_u8(j.w + (r + i) * j.cols + c));
                }
                for (float32x4_t &q : v[i].val) q = vmulq_n_f32(q, scale);
            }
            for (size_t k = 0; k < 4; k++) {        // turn 4 rows x 4 columns
                const float32x4_t a = vzip1q_f32(v[0].val[k], v[2].val[k]), b = vzip2q_f32(v[0].val[k], v[2].val[k]);
                const float32x4_t d = vzip1q_f32(v[1].val[k], v[3].val[k]), e = vzip2q_f32(v[1].val[k], v[3].val[k]);
                float *to = out + (c + k * 4) * N;
                vst1q_f32(to, vzip1q_f32(a, d));
                vst1q_f32(to + N, vzip2q_f32(a, d));
                vst1q_f32(to + 2 * N, vzip1q_f32(b, e));
                vst1q_f32(to + 3 * N, vzip2q_f32(b, e));
            }
        }
}

static void decode_columns(const CpuJob &j, size_t row, float *out) {
    const bool four = j.kind == CpuJob::COLUMNS_4BIT;
    const size_t block = four ? 16 : 32;
    for (size_t half = 0; half < N; half += 16)
        for (size_t c = 0; c < j.cols; c += block) {
            const uint8_t *s = j.s + c / block * j.rows + row + half;
            Sixteen scale;
            if (four) scale = e4m3(vld1q_u8(s));
            else for (size_t i = 0; i < 16; i++) scale.val[i / 4][i % 4] = power(s[i]);
            for (float32x4_t &q : scale.val) q = vmulq_n_f32(q, 256);
            for (size_t i = c; i < c + block; i++) {
                Sixteen v = four ? e2m1(vld1_u8(j.w + i * (j.rows / 2) + (row + half) / 2)) : e4m3(vld1q_u8(j.w + i * j.rows + row + half));
                for (size_t k = 0; k < 4; k++) vst1q_f32(out + i * N + half + k * 4, vmulq_f32(v.val[k], scale.val[k]));
            }
        }
}

static inline void finish(const CpuJob &j, size_t token, size_t row, svfloat32_t v) __arm_streaming {
    const svbool_t p = svptrue_b32();
    float *y = j.y + token * j.y_stride + row;
    v = svmul_x(p, v, j.scale2);
    if (j.relu2) {
        v = svmax_x(p, v, 0.0f);
        v = svmul_x(p, v, v);
    }
    if (j.mul) v = svmul_x(p, v, svld1(p, j.mul + row));
    if (j.add) v = svadd_x(p, v, svld1(p, j.add + token * j.y_stride + row));
    svst1(p, y, v);
}

__arm_locally_streaming __arm_new("za") static void multiply_panel(const CpuJob &j, size_t row, const float *weights) {
    const svbool_t p = svptrue_b32();
    const svcount_t both = svptrue_c32();
    for (size_t t = 0; t < j.tokens; t += N) {
        const float *x = j.x + t * j.cols, *w = weights;
        svzero_za();
        for (size_t c = 0; c < j.cols; c++, x += N, w += N) {
            const svfloat32x2_t a = svld1_x2(both, w), b = svld1_x2(both, x);
            svmopa_za32_m(0, p, p, svget2(a, 0), svget2(b, 0));
            svmopa_za32_m(1, p, p, svget2(a, 0), svget2(b, 1));
            svmopa_za32_m(2, p, p, svget2(a, 1), svget2(b, 0));
            svmopa_za32_m(3, p, p, svget2(a, 1), svget2(b, 1));
        }
        for (uint32_t i = 0; i < 16; i++) {
            finish(j, t + i, row, svread_ver_za32_m(svundef_f32(), p, 0, i));
            finish(j, t + i + 16, row, svread_ver_za32_m(svundef_f32(), p, 1, i));
            finish(j, t + i, row + 16, svread_ver_za32_m(svundef_f32(), p, 2, i));
            finish(j, t + i + 16, row + 16, svread_ver_za32_m(svundef_f32(), p, 3, i));
        }
    }
}

static void decode(const CpuJob &j, size_t row, float *out) {
    if (j.kind == CpuJob::ROWS_4BIT || j.kind == CpuJob::ROWS_FP8) decode_rows(j, row, out);
    else decode_columns(j, row, out);
}

// Several threads, because they share one matrix unit: while one multiplies, the others decode.
static void multiply(const CpuJob &j, float *weights, size_t threads) {
    std::atomic<size_t> next{j.first}, *rows = &next;
    dispatch_apply(threads, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) {
        float *mine = weights + i * N * j.cols;
        for (size_t row; (row = rows->fetch_add(N)) < j.rows;) {
            decode(j, row, mine);
            multiply_panel(j, row, mine);
        }
    });
}

}  // namespace cpu
