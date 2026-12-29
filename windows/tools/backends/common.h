// The same workload for every backend: NVFP4 matrices of random bits, and a CPU answer to compare with.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

constexpr uint32_t ROWS = 9216, COLS = 3072, MATS = 64, WIDE = 3072, CHAIN = 660, REPEATS = 7;
constexpr size_t WBYTES = size_t(ROWS) * COLS / 2, SBYTES = size_t(ROWS) * COLS / 16;

struct Data {
    std::vector<uint32_t> w, s;     // MATS matrices back to back: 4-bit values, and one E4M3 scale per 16 of them
    std::vector<float> x;
    Data() : w(WBYTES * MATS / 4), s(SBYTES * MATS / 4), x(COLS) {
        std::mt19937 r(1);
        for (auto &v : w) v = r();
        for (auto &v : s) v = 0x30303030u + (r() & 0x07070707u);
        for (auto &v : x) v = float(r() % 2001) / 1000 - 1;
    }
    float answer(uint32_t mat, uint32_t row) const {
        static const float two[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
        const uint8_t *pw = (const uint8_t *)w.data() + mat * WBYTES + size_t(row) * COLS / 2, *ps = (const uint8_t *)s.data() + mat * SBYTES + size_t(row) * COLS / 16;
        double sum = 0;
        for (uint32_t c = 0; c < COLS; c++) {
            const int q = pw[c / 2] >> (c % 2 * 4) & 15, b = ps[c / 16];
            sum += double(q & 8 ? -two[q & 7] : two[q & 7]) * ldexp(1 + (b & 7) / 8.0, (b >> 3 & 15) - 7) * x[c];
        }
        return float(sum);
    }
    // The largest error over some rows of one matrix, relative to the typical size of an answer.
    double error(uint32_t mat, const float *y) const {
        double worst = 0, size = 0;
        for (uint32_t r = 0; r < ROWS; r += 97) {
            const double a = answer(mat, r);
            worst = std::max(worst, fabs(a - y[r]));
            size = std::max(size, fabs(a));
        }
        return worst / size;
    }
};

inline double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

template <typename F> double best(F run) {
    double t = 1e9;
    for (uint32_t i = 0; i < REPEATS; i++) {
        const double a = now();
        run();
        t = std::min(t, now() - a);
    }
    return t;
}

inline void report(const char *name, double gemv, double chain, double error) {
    printf("%-8s matrix-vector %6.1f GB/s   chain of %u small kernels %6.3f ms (%.2f us each)   error %.1e\n", name,
           (WBYTES + SBYTES) * MATS / gemv / 1e9, CHAIN, chain * 1e3, chain * 1e6 / CHAIN, error);
}
