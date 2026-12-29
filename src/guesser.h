// Guesses the next words from the model's hidden states at three depths, on the CPU. A tiny recurrent network:
//   a = V h + E[last word]     z = a + d max(a, 0)     odds = softmax(U z)
// and, to guess one word further:   a = A z + E[guess].   train_guesser.py makes its weights.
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

    // 8-bit numbers with a scale per row and per column: value = q * row * col.
    struct Matrix {
        std::vector<int8_t> q;
        Floats row, col;

        void add_row(int r, float *to) const {
            for (size_t i = 0, n = col.size(); r >= 0 && i < n; i++) to[i] += q[r * n + i] * row[r] * col[i];
        }
        // y = M x, with x rounded to 8 bits too, so that one instruction multiplies and adds 16 pairs.
        void times(const float *x, float *y) const {
            const size_t n = col.size();
            float most = 1e-9f;
            for (size_t i = 0; i < n; i++) most = std::max(most, fabsf(x[i] * col[i]));
            std::vector<int8_t> in(n);
            for (size_t i = 0; i < n; i++) in[i] = int8_t(lrintf(x[i] * col[i] * (127 / most)));
            for (size_t r = 0; r < row.size(); r++) {
                const int8_t *m = &q[r * n];
                int32x4_t s[4] = {};
                for (size_t i = 0; i < n; i += 64)
                    for (int j = 0; j < 4; j++) s[j] = vdotq_s32(s[j], vld1q_s8(m + i + j * 16), vld1q_s8(&in[i + j * 16]));
                y[r] = vaddvq_s32(vaddq_s32(vaddq_s32(s[0], s[1]), vaddq_s32(s[2], s[3]))) * row[r] * (most / 127);
            }
        }
    };

    struct { uint32_t rank, vocab, width; float edges[WORDS][BINS - 1], chance[WORDS][BINS]; } head;
    std::vector<uint32_t> words;    // the token of each row of E and U
    std::vector<int> row;           // and the other way round, -1 if it has none
    Matrix V, E, U, A;
    Floats d, a, z, odds;

    explicit Guesser(const unsigned char *file) {
        auto take = [&](auto &to, size_t n) { to.resize(n); memcpy(to.data(), file, n * sizeof to[0]); file += n * sizeof to[0]; };
        memcpy(&head, file, sizeof head);
        file += sizeof head;
        const uint r = head.rank, n = head.vocab;
        take(words, n);
        take(d, r);
        auto matrix = [&](Matrix &m, size_t rows, size_t cols) { take(m.row, rows); take(m.col, cols); take(m.q, rows * cols); };
        matrix(V, r, head.width); matrix(E, n, r); matrix(U, n, r); matrix(A, r, r);
        a.resize(r); z.resize(r); odds.resize(n);
        row.assign(1 << 17, -1);
        for (uint i = 0; i < n; i++) row[words[i]] = i;
    }

    // Writes WORDS guesses and the chance that each is right, given that the ones before it are.
    void guess(const float *hidden, int last, int *guesses, float *chances) {
        V.times(hidden, a.data());
        for (uint w = 0; w < WORDS; w++) {
            E.add_row(row[last], a.data());
            for (uint i = 0; i < head.rank; i++) z[i] = a[i] + d[i] * std::max(a[i], 0.0f);
            U.times(z.data(), odds.data());
            const size_t top = std::max_element(odds.begin(), odds.end()) - odds.begin();
            float sum = 0;
            for (float o : odds)
                if (o > odds[top] - 12) sum += expf(o - odds[top]);
            const float *edge = head.edges[w];
            chances[w] = head.chance[w][std::upper_bound(edge, edge + BINS - 1, 1 / sum) - edge];
            guesses[w] = last = words[top];
            A.times(z.data(), a.data());
        }
    }
};
