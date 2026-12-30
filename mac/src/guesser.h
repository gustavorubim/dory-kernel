// Guesses the next words from the model's hidden states h at three depths. A small network:
//   a = V h + E[last word]     b = a + O attention(Q norm(a))     z = b + D relu(C norm(b))^2     odds = softmax(U norm(z))
// and, to guess one word further:   a = A norm(z) + E[guess].   windows/src/guesser trained its weights.
// The attention looks at notes on earlier words: K norm(a) and X norm(a) of the time when each was the last word.
// The GPU computes V h, because it has the hidden states. The rest runs on the CPU.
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
    static constexpr uint HEADS = 8, NOTES = 508;               // of the attention, and how many words it looks back
    typedef std::vector<float> Floats;

    static float dot(const float *a, const float *b, size_t n) {
        float32x4_t s[4] = {};
        for (size_t i = 0; i < n; i += 16)
            for (int j = 0; j < 4; j++) s[j] = vfmaq_f32(s[j], vld1q_f32(a + i + j * 4), vld1q_f32(b + i + j * 4));
        return vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])));
    }

    // 8-bit numbers with a scale per row: value = q * row. V also has one per column.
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
            float most = 1e-9f;
            for (size_t i = 0; i < cols; i++) most = std::max(most, fabsf(x[i]));
            std::vector<int8_t> in(cols);
            for (size_t i = 0; i < cols; i++) in[i] = int8_t(lrintf(x[i] * (127 / most)));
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
    Matrix V, E, U, A, C, D, Q, K, X, O;    // D is stored by column
    Floats a, z, inside, odds, keys, values;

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
        for (Matrix *m : {&Q, &K, &X, &O}) matrix(*m, r, r);
        a.resize(r); inside.resize(head.hidden); odds.resize(n); keys.resize(NOTES * r); values.resize(NOTES * r);
        row.assign(1 << 17, -1);
        for (uint i = 0; i < n; i++) row[words[i]] = i;
    }

    // v / rms(v)
    static Floats norm(Floats v) {
        const float by = 1 / sqrtf(dot(v.data(), v.data(), v.size()) / v.size() + 1e-6f);
        for (float &f : v) f *= by;
        return v;
    }

    // Makes the note on a word, given V h of the states that chose it, and returns a. `at` is its place in the text.
    Floats note(size_t at, const float *seen, int word) {
        Floats a(seen, seen + head.rank);
        if (row[word] >= 0) E.add_row(row[word], 1, a.data());
        const Floats x = norm(a);
        K.times(x.data(), &keys[at % NOTES * head.rank]);
        X.times(x.data(), &values[at % NOTES * head.rank]);
        return a;
    }

    // a += O attention(Q norm(a)). Half of the heads prefer recent words, each to another degree.
    void remember(size_t at) {
        const uint r = head.rank, each = r / HEADS;
        Floats q(r), found(r), score(std::min<size_t>(at, NOTES));     // the first word of a text has no note
        Q.times(norm(a).data(), q.data());
        for (uint h = 0; h < HEADS; h++) {
            const float slope = h < HEADS / 2 ? 0 : 1.0f / (512 >> 2 * (h - HEADS / 2));
            for (size_t back = 0; back < score.size(); back++)
                score[back] = dot(&q[h * each], &keys[(at - back) % NOTES * r + h * each], each) / sqrtf(each) - slope * back;
            const float top = *std::max_element(score.begin(), score.end());
            float sum = 0;
            for (size_t back = 0; back < score.size(); back++) {
                if (score[back] < top - 16) continue;
                const float share = expf(score[back] - top), *v = &values[(at - back) % NOTES * r + h * each];
                sum += share;
                for (uint i = 0; i < each; i++) found[h * each + i] += share * v[i];
            }
            for (uint i = 0; i < each; i++) found[h * each + i] /= sum;
        }
        Floats more(r);
        O.times(found.data(), more.data());
        for (uint i = 0; i < r; i++) a[i] += more[i];
    }

    // Writes WORDS guesses of what follows `last`, and the chance that each is right, given that the ones before it are.
    void guess(size_t at, const float *seen, int last, int *guesses, float *chances) {
        a = note(at, seen, last);
        for (uint w = 0; w < WORDS; w++) {
            if (w && row[last] >= 0) E.add_row(row[last], 1, a.data());
            remember(at);
            C.times(norm(a).data(), inside.data());
            z = a;
            for (uint i = 0; i < head.hidden; i++)
                if (inside[i] > 0) D.add_row(i, inside[i] * inside[i], z.data());
            z = norm(z);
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
