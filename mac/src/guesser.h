// Guesses the next words from the model's hidden states h at three depths, on the CPU. A small network:
//   a = V h + E[last word]     z = a + D relu(C norm(a))^2     odds = softmax(U norm(z))
// and, to guess one word further:   a = A norm(z) + E[guess].   windows/src/guesser trained its weights.
// The engine checks every guess, so this affects speed but never the answer.
#pragma once
#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "shared.h"

struct Guesser {
    static constexpr uint WORDS = 3, BINS = 12, DEPTHS = 3;     // DEPTHS: hidden states it reads, one after the other in h
    typedef std::vector<float> Floats;

    // 8-bit numbers with a scale per row, and maybe one per column: value = q * row * col.
    struct Matrix {
        size_t cols;
        Floats row, col;
        const int8_t *q;

        // to += x * row r
        void add_row(int r, float x, float *to) const {
            const float32x4_t by = vdupq_n_f32(x * row[r]);
            for (size_t i = 0; i < cols; i += 16) {
                const int8x16_t v = vld1q_s8(q + r * cols + i);
                const int16x8_t half[2] = {vmovl_s8(vget_low_s8(v)), vmovl_high_s8(v)};
                for (int j = 0; j < 4; j++) {
                    const int32x4_t n = j % 2 ? vmovl_high_s16(half[j / 2]) : vmovl_s16(vget_low_s16(half[j / 2]));
                    vst1q_f32(to + i + j * 4, vfmaq_f32(vld1q_f32(to + i + j * 4), vcvtq_f32_s32(n), by));
                }
            }
        }
        // y = M x, with x rounded to 8 bits too, so that one instruction multiplies and adds 16 pairs.
        void times(const float *x, float *y) const {
            Floats scaled(x, x + cols);
            for (size_t i = 0; i < col.size(); i++) scaled[i] *= col[i];
            float most = 1e-9f;
            for (float v : scaled) most = std::max(most, fabsf(v));
            std::vector<int8_t> in(cols);
            for (size_t i = 0; i < cols; i++) in[i] = int8_t(lrintf(scaled[i] * (127 / most)));
            for (size_t r = 0; r < row.size(); r++) {
                const int8_t *m = q + r * cols;
                int32x4_t s[4] = {};
                for (size_t i = 0; i < cols; i += 64)
                    for (int j = 0; j < 4; j++) s[j] = vdotq_s32(s[j], vld1q_s8(m + i + j * 16), vld1q_s8(&in[i + j * 16]));
                y[r] = vaddvq_s32(vaddq_s32(vaddq_s32(s[0], s[1]), vaddq_s32(s[2], s[3]))) * row[r] * (most / 127);
            }
        }
    };

    struct { uint32_t rank, vocab, hidden; float edges[WORDS][BINS - 1], chance[WORDS][BINS]; } head;
    std::vector<uint32_t> words;    // the token of each row of E and U
    std::vector<int> row;           // and the other way round, -1 if it has none
    Matrix V, E, U, A, C, D;        // D is stored by column
    Floats a, z, x, inside, odds;

    explicit Guesser(const unsigned char *file) {
        auto take = [&](auto &to, size_t n) { to.resize(n); memcpy(to.data(), file, n * sizeof to[0]); file += n * sizeof to[0]; };
        memcpy(&head, file, sizeof head);
        file += sizeof head;
        const uint r = head.rank, n = head.vocab;
        take(words, n);
        auto matrix = [&](Matrix &m, size_t rows, size_t cols, bool by_col = false) {
            m.cols = cols;
            take(m.row, rows);
            if (by_col) take(m.col, cols);
            m.q = (const int8_t *)file;
            file += rows * cols;
        };
        matrix(V, r, DEPTHS * WIDTH, true); matrix(E, n, r); matrix(U, n, r); matrix(A, r, r);
        matrix(C, head.hidden, r); matrix(D, head.hidden, r);
        a.resize(r); inside.resize(head.hidden); odds.resize(n);
        row.assign(1 << 17, -1);
        for (uint i = 0; i < n; i++) row[words[i]] = i;
    }

    // x = v / rms(v)
    const float *norm(const Floats &v) {
        float sum = 0;
        for (float f : v) sum += f * f;
        x = v;
        for (float &f : x) f /= sqrtf(sum / v.size() + 1e-6f);
        return x.data();
    }

    // Writes WORDS guesses and the chance that each is right, given that the ones before it are.
    void guess(const float *hidden, int last, int *guesses, float *chances) {
        V.times(hidden, a.data());
        for (uint w = 0; w < WORDS; w++) {
            if (row[last] >= 0) E.add_row(row[last], 1, a.data());
            C.times(norm(a), inside.data());
            z = a;
            for (uint i = 0; i < head.hidden; i++)
                if (inside[i] > 0) D.add_row(i, inside[i] * inside[i], z.data());
            norm(z);
            U.times(x.data(), odds.data());
            const size_t top = std::max_element(odds.begin(), odds.end()) - odds.begin();
            float sum = 0;
            for (float o : odds)
                if (o > odds[top] - 12) sum += expf(o - odds[top]);
            const float *edge = head.edges[w];
            chances[w] = head.chance[w][std::upper_bound(edge, edge + BINS - 1, 1 / sum) - edge];
            guesses[w] = last = words[top];
            A.times(x.data(), a.data());
        }
    }
};
