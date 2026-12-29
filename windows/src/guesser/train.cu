// Trains the network that guesses the next words. Everything is written from scratch: the matrix product, each layer's
// gradient, and the optimiser.
//
//   a = V h + E[w]                           h: the model's hidden states at token t, w: the word it chose after it
//   b = a + O attention(norm(a), past a)     the past: all earlier tokens of the same text
//   z = b + D relu(C norm(b))^2
//   odds of the next word = softmax(U norm(z))
// and, to guess one word further:  a = A norm(z) + E[guess], with the same past.
//
// With --block 1 it guesses all words at once, like DFlash: word i has a = V h + E[w] + P[i], and doesn't know the guesses
// before it. With --block 2, like DFlash 2, z also gets A E[guess before], so that the words fit together.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#undef IN
#undef OUT
#undef far
#undef near
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifndef DIM
#define DIM 512
#endif
#ifndef AHEAD
#define AHEAD 3         // how many words to guess
#endif
enum : int { IN = 3 * 3072, HEADS = 8, HEAD = DIM / HEADS, FF = 4 * DIM, WORDS = AHEAD, N = 2048, LONGEST = 512 };
#define FN static __device__ __forceinline__
#define UNROLL _Pragma("unroll")
static void check(cudaError_t e) { if (e != cudaSuccess) { fprintf(stderr, "train: %s\n", cudaGetErrorString(e)); exit(1); } }
FN int lane() { return threadIdx.x % 32; }
FN int warp() { return threadIdx.x / 32; }
FN float sum_lanes(float v) { for (int k = 16; k; k /= 2) v += __shfl_xor_sync(~0u, v, k); return v; }

// ---------- matrix product: C[m][n] += A[m][k] B[n][k], in BF16 on the tensor cores ----------
// A block makes 128 x 128 numbers of C. It copies 64 columns of A and B at a time to its shared memory, and each of its 16
// warps multiplies them for 32 x 32 numbers. m and n must be multiples of 128, and k of 64.
__global__ void __launch_bounds__(512) product(float *C, const uint16_t *A, const uint16_t *B, int n_cols, int depth, bool add) {
    __shared__ uint4 sa[1024], sb[1024];
    const int m0 = blockIdx.y * 128, n0 = blockIdx.x * 128, wm = warp() / 4 * 32, wn = warp() % 4 * 32, g = lane() / 4, m = lane() % 4;
    float c[2][4][4] = {};
    for (int k0 = 0; k0 < depth; k0 += 64) {
        UNROLL for (int j = 0; j < 2; j++) {
            const int i = threadIdx.x + j * 512;
            sa[i] = *(const uint4 *)(A + size_t(m0 + i / 8) * depth + k0 + i % 8 * 8);
            sb[i] = *(const uint4 *)(B + size_t(n0 + i / 8) * depth + k0 + i % 8 * 8);
        }
        __syncthreads();
        const uint32_t *a = (const uint32_t *)sa, *b = (const uint32_t *)sb;        // [row][pair of columns]
        UNROLL for (int k = 0; k < 4; k++) {
            uint32_t x[2][4], y[4][2];
            UNROLL for (int u = 0; u < 2; u++) UNROLL for (int j = 0; j < 4; j++) x[u][j] = a[(wm + u * 16 + g + j % 2 * 8) * 32 + k * 8 + m + j / 2 * 4];
            UNROLL for (int v = 0; v < 4; v++) UNROLL for (int j = 0; j < 2; j++) y[v][j] = b[(wn + v * 8 + g) * 32 + k * 8 + m + j * 4];
            UNROLL for (int u = 0; u < 2; u++) UNROLL for (int v = 0; v < 4; v++)
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(c[u][v][0]), "+f"(c[u][v][1]), "+f"(c[u][v][2]), "+f"(c[u][v][3])
                    : "r"(x[u][0]), "r"(x[u][1]), "r"(x[u][2]), "r"(x[u][3]), "r"(y[v][0]), "r"(y[v][1]));
        }
        __syncthreads();
    }
    UNROLL for (int u = 0; u < 2; u++) UNROLL for (int v = 0; v < 4; v++) UNROLL for (int h = 0; h < 2; h++) {
        float2 *to = (float2 *)(C + size_t(m0 + wm + u * 16 + g + h * 8) * n_cols + n0 + wn + v * 8 + m * 2);
        const float2 r = {c[u][v][h * 2], c[u][v][h * 2 + 1]};
        if (add) { const float2 o = *to; *to = {o.x + r.x, o.y + r.y}; } else *to = r;
    }
}
FN uint16_t bf16(float v) { const uint32_t u = __float_as_uint(v); return uint16_t((u + 0x7fff + (u >> 16 & 1)) >> 16); }
__global__ void narrow(uint16_t *to, const float *from, size_t n) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) to[i] = bf16(from[i]);
}
__global__ void narrow_turned(uint16_t *to, const float *from, int rows, int cols) {        // 32 x 32 at a time
    const size_t tiles = size_t(rows / 32) * (cols / 32);
    for (size_t t = blockIdx.x * 8 + warp(); t < tiles; t += gridDim.x * 8) {
        const int r = t / (cols / 32) * 32, c = t % (cols / 32) * 32 + lane();
        UNROLL for (int j = 0; j < 32; j++) to[size_t(c) * rows + r + j] = bf16(from[size_t(r + j) * cols + c]);
    }
}
__global__ void widen_states(uint16_t *to, uint16_t *turned, const signed char *from, int rows) {      // bytes in units of 1/16
    const size_t tiles = size_t(rows / 32) * (IN / 32);
    for (size_t t = blockIdx.x * 8 + warp(); t < tiles; t += gridDim.x * 8) {
        const int r = t / (IN / 32) * 32, c = t % (IN / 32) * 32 + lane();
        UNROLL for (int j = 0; j < 32; j++) turned[size_t(c) * rows + r + j] = to[size_t(r + j) * IN + c] = bf16(from[size_t(r + j) * IN + c] / 16.f);
    }
}

__global__ void first_state(uint16_t *to, const uint16_t *h) {      // the last of the three hidden states
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < size_t(N) * 3072; i += size_t(gridDim.x) * blockDim.x) to[i] = h[i / 3072 * IN + i % 3072];
}
// Sets a random share of the numbers to zero, and makes the others larger. The same seed drops the same ones again.
__global__ void drop(float *x, size_t n, float share, uint32_t seed) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        uint32_t v = uint32_t(i) * 2654435761u + seed;
        v ^= v >> 15; v *= 0x2c1b3c6du; v ^= v >> 12; v *= 0x297a2d39u; v ^= v >> 15;
        x[i] = v * 0x1p-32f < share ? 0 : x[i] / (1 - share);
    }
}

// ---------- layers ----------
__global__ void norm(float *y, float *size, const float *x) {            // y = x / rms(x)
    float v[DIM / 32], sum = 0;
    const int r = blockIdx.x * 8 + warp();
    UNROLL for (int j = 0; j < DIM / 32; j++) { v[j] = x[r * DIM + j * 32 + lane()]; sum += v[j] * v[j]; }
    const float inv = rsqrtf(sum_lanes(sum) / DIM + 1e-6f);
    UNROLL for (int j = 0; j < DIM / 32; j++) y[r * DIM + j * 32 + lane()] = v[j] * inv;
    if (lane() == 0) size[r] = inv;
}
__global__ void norm_back(float *dx, const float *dy, const float *y, const float *size) {
    float v[DIM / 32], n[DIM / 32], sum = 0;
    const int r = blockIdx.x * 8 + warp();
    UNROLL for (int j = 0; j < DIM / 32; j++) { v[j] = dy[r * DIM + j * 32 + lane()]; n[j] = y[r * DIM + j * 32 + lane()]; sum += v[j] * n[j]; }
    sum = sum_lanes(sum) / DIM;
    UNROLL for (int j = 0; j < DIM / 32; j++) dx[r * DIM + j * 32 + lane()] += (v[j] - n[j] * sum) * size[r];
}
#define EACH(n) for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < (n); i += size_t(gridDim.x) * blockDim.x)
__global__ void relu2(float *x, size_t n) { EACH(n) { const float v = fmaxf(x[i], 0); x[i] = v * v; } }
__global__ void relu2_back(float *dx, const float *y, size_t n, float keep) { EACH(n) dx[i] *= 2 * sqrtf(y[i] * keep); }      // y = x^2 / keep
__global__ void add(float *y, const float *x, size_t n) { EACH(n) y[i] += x[i]; }
__global__ void add_row(float *y, const float *row) { EACH(size_t(N) * DIM) y[i] += row[i % DIM]; }
__global__ void add_row_back(float *drow, const float *dy) {        // a thread per column
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= DIM) return;
    float sum = 0;
    for (int r = 0; r < N; r++) sum += dy[size_t(r) * DIM + c];
    drow[c] += sum;
}
__global__ void look_up(float *y, const float *E, const int *row) { EACH(size_t(N) * DIM) if (row[i / DIM] >= 0) y[i] += E[size_t(row[i / DIM]) * DIM + i % DIM]; }
__global__ void look_up_back(float *dE, const float *dy, const int *row) { EACH(size_t(N) * DIM) if (row[i / DIM] >= 0) atomicAdd(&dE[size_t(row[i / DIM]) * DIM + i % DIM], dy[i]); }

// How a head weighs the distance to a past token: some don't care, others prefer the latest.
FN float slope(int h) { return h < 4 ? 0 : 1.f / (512 >> 2 * (h - 4)); }
// A warp per head and token. first[t]: where the text of token t starts.
__global__ void attend(float *o, float *P, const float *q, const float *k, const float *v, const int *first) {
    const int id = blockIdx.x * 8 + warp(), h = id % HEADS, t = id / HEADS, from = first[t], n = t - from + 1;
    float x[HEAD / 32], acc[HEAD / 32] = {}, top = -1e30f, sum = 0;
    UNROLL for (int j = 0; j < HEAD / 32; j++) x[j] = q[(t * HEADS + h) * HEAD + j * 32 + lane()] / sqrtf(HEAD);
    float *p = P + size_t(id) * LONGEST;
    for (int s = 0; s < n; s++) {
        float score = 0;
        UNROLL for (int j = 0; j < HEAD / 32; j++) score += x[j] * k[((from + s) * HEADS + h) * HEAD + j * 32 + lane()];
        score = sum_lanes(score) - slope(h) * (n - 1 - s);
        if (lane() == 0) p[s] = score;
        top = fmaxf(top, score);
    }
    __syncthreads();
    for (int s = lane(); s < n; s += 32) sum += expf(p[s] - top);
    sum = sum_lanes(sum);
    for (int s = lane(); s < n; s += 32) p[s] = expf(p[s] - top) / sum;
    __syncthreads();
    for (int s = 0; s < n; s++) UNROLL for (int j = 0; j < HEAD / 32; j++) acc[j] += p[s] * v[((from + s) * HEADS + h) * HEAD + j * 32 + lane()];
    UNROLL for (int j = 0; j < HEAD / 32; j++) o[(t * HEADS + h) * HEAD + j * 32 + lane()] = acc[j];
}
// P becomes the gradient of the scores in `S`.
__global__ void attend_back_q(float *dq, float *S, const float *P, const float *dO, const float *k, const float *v, const int *first) {
    const int id = blockIdx.x * 8 + warp(), h = id % HEADS, t = id / HEADS, from = first[t], n = t - from + 1;
    float d[HEAD / 32], acc[HEAD / 32] = {}, mean = 0;
    UNROLL for (int j = 0; j < HEAD / 32; j++) d[j] = dO[(t * HEADS + h) * HEAD + j * 32 + lane()];
    const float *p = P + size_t(id) * LONGEST;
    float *g = S + size_t(id) * LONGEST;
    for (int s = 0; s < n; s++) {
        float e = 0;
        UNROLL for (int j = 0; j < HEAD / 32; j++) e += d[j] * v[((from + s) * HEADS + h) * HEAD + j * 32 + lane()];
        e = sum_lanes(e);
        if (lane() == 0) g[s] = e;
        mean += e * p[s];
    }
    __syncthreads();
    for (int s = lane(); s < n; s += 32) g[s] = (g[s] - mean) * p[s] / sqrtf(HEAD);
    __syncthreads();
    for (int s = 0; s < n; s++) UNROLL for (int j = 0; j < HEAD / 32; j++) acc[j] += g[s] * k[((from + s) * HEADS + h) * HEAD + j * 32 + lane()];
    UNROLL for (int j = 0; j < HEAD / 32; j++) dq[(t * HEADS + h) * HEAD + j * 32 + lane()] = acc[j];
}
__global__ void attend_back_kv(float *dk, float *dv, const float *S, const float *P, const float *dO, const float *q, const int *first) {
    const int id = blockIdx.x * 8 + warp(), h = id % HEADS, s = id / HEADS, from = first[s];
    float a[HEAD / 32] = {}, b[HEAD / 32] = {};
    for (int t = s; t < N && first[t] == from; t++) {
        const size_t at = size_t(t * HEADS + h) * LONGEST + s - from;
        const float g = S[at], p = P[at];
        UNROLL for (int j = 0; j < HEAD / 32; j++) {
            a[j] += g * q[(t * HEADS + h) * HEAD + j * 32 + lane()];
            b[j] += p * dO[(t * HEADS + h) * HEAD + j * 32 + lane()];
        }
    }
    UNROLL for (int j = 0; j < HEAD / 32; j++) { dk[id * HEAD + j * 32 + lane()] += a[j]; dv[id * HEAD + j * 32 + lane()] += b[j]; }
}
// The loss, and its gradient in place of the scores. guess: the best word. sure: its share of the odds.
// The right answer is partly the word that the model chose, and partly all words by the model's own odds.
__global__ void judge(float *x, int cols, const int *want, const float *weight, float *loss, int *guess, float *sure, const float *odds, float mix, float tv, bool hard) {
    __shared__ float tops[8], sums[8]; __shared__ int at[8];
    x += size_t(blockIdx.x) * cols;
    float top = -1e30f, sum = 0;
    int best = 0;
    for (int i = threadIdx.x; i < cols; i += 256) if (x[i] > top) { top = x[i]; best = i; }
    for (int k = 16; k; k /= 2) { const float o = __shfl_xor_sync(~0u, top, k); const int b = __shfl_xor_sync(~0u, best, k); if (o > top || (o == top && b < best)) { top = o; best = b; } }
    if (lane() == 0) { tops[warp()] = top; at[warp()] = best; }
    __syncthreads();
    for (int j = 0; j < 8; j++) if (tops[j] > top || (tops[j] == top && at[j] < best)) { top = tops[j]; best = at[j]; }
    for (int i = threadIdx.x; i < cols; i += 256) sum += expf(x[i] - top);
    sum = sum_lanes(sum);
    if (lane() == 0) sums[warp()] = sum;
    __syncthreads();
    sum = 0;
    for (int j = 0; j < 8; j++) sum += sums[j];
    const int w = want[blockIdx.x];
    const float how = w < 0 ? 0 : weight[blockIdx.x];
    if (threadIdx.x == 0) { loss[blockIdx.x] = w < 0 ? 0 : how * (top + logf(sum) - x[w]); guess[blockIdx.x] = best; sure[blockIdx.x] = 1 / sum; }
    __syncthreads();
    if (how == 0) mix = tv = 0;
    else odds += size_t(blockIdx.x) * cols;         // the caller has moved it to the right token
    // DSpark's loss, the sum of |ours - the model's|: twice the chance that a guess drawn from our odds is refused.
    // hard: the model always takes its best word, so its odds are 1 for that word.
    float balance = 0, apart = 0;
    auto side = [&](int i, float q) { const float p = hard ? float(i == w) : odds[i]; return q > p ? 1.f : -1.f; };
    if (tv > 0) {
        for (int i = threadIdx.x; i < cols; i += 256) { const float q = expf(x[i] - top) / sum; const float g = side(i, q); balance += q * g; apart += g * (q - (hard ? float(i == w) : odds[i])); }
        balance = sum_lanes(balance);
        if (lane() == 0) sums[warp()] = balance;
        __syncthreads();
        balance = 0;
        for (int j = 0; j < 8; j++) balance += sums[j];
        apart = sum_lanes(apart);
        __syncthreads();
        if (lane() == 0) sums[warp()] = apart;
        __syncthreads();
        apart = 0;
        for (int j = 0; j < 8; j++) apart += sums[j];
        if (threadIdx.x == 0) loss[blockIdx.x] = (1 - tv) * loss[blockIdx.x] + tv * how * apart;
    }
    for (int i = threadIdx.x; i < cols; i += 256) {
        const float q = expf(x[i] - top) / sum, away = tv > 0 ? tv * q * (side(i, q) - balance) : 0;
        x[i] = how * ((1 - tv) * (q - (1 - mix) * (i == w) - (mix > 0 ? mix * odds[i] : 0)) + away);
    }
}
__global__ void soften(float *x, int cols, float sharp) {        // softmax in place
    __shared__ float some[8];
    x += size_t(blockIdx.x) * cols;
    float top = -1e30f, sum = 0;
    for (int i = threadIdx.x; i < cols; i += 256) { x[i] *= sharp; top = fmaxf(top, x[i]); }
    for (int k = 16; k; k /= 2) top = fmaxf(top, __shfl_xor_sync(~0u, top, k));
    if (lane() == 0) some[warp()] = top;
    __syncthreads();
    for (int j = 0; j < 8; j++) top = fmaxf(top, some[j]);
    __syncthreads();
    for (int i = threadIdx.x; i < cols; i += 256) sum += expf(x[i] - top);
    sum = sum_lanes(sum);
    if (lane() == 0) some[warp()] = sum;
    __syncthreads();
    sum = 0;
    for (int j = 0; j < 8; j++) sum += some[j];
    for (int i = threadIdx.x; i < cols; i += 256) x[i] = expf(x[i] - top) / sum;
}
__global__ void squares(const float *g, size_t n, float *out) {
    float sum = 0;
    EACH(n) sum += g[i] * g[i];
    sum = sum_lanes(sum);
    if (lane() == 0) atomicAdd(out, sum);
}
__global__ void adam(float *x, float *m, float *v, float *g, size_t n, float rate, float decay, float shrink, float fix1, float fix2) {
    EACH(n) {
        const float d = g[i] * shrink;
        m[i] = 0.9f * m[i] + 0.1f * d;
        v[i] = 0.99f * v[i] + 0.01f * d * d;
        x[i] -= rate * (m[i] * fix1 / (sqrtf(v[i] * fix2) + 1e-8f) + decay * x[i]);
        g[i] = 0;
    }
}

// ---------- the host ----------
template <typename T> static T *room(size_t n) { T *p; check(cudaMalloc(&p, n * sizeof(T))); check(cudaMemset(p, 0, n * sizeof(T))); return p; }
struct Weights { std::string name; int rows, cols; float *x, *g, *m, *v; size_t size() const { return size_t(rows) * cols; } };
static uint16_t *t1, *t2, *t3;       // scratch
#define RUN(kernel, blocks, threads) kernel<<<(unsigned)(blocks), threads>>>
static size_t blocks_for(size_t n, int threads = 256) { return std::min<size_t>((n + threads - 1) / threads, 46 * 16); }
static void mul(float *C, const uint16_t *A, const uint16_t *B, int m, int n, int k, bool add) { product<<<dim3(n / 128, m / 128), 512>>>(C, A, B, n, k, add); }
static void narrower(uint16_t *to, const float *from, size_t n) { RUN(narrow, blocks_for(n), 256)(to, from, n); }
static void turned(uint16_t *to, const float *from, int rows, int cols) { RUN(narrow_turned, blocks_for(size_t(rows / 32) * (cols / 32), 8), 256)(to, from, rows, cols); }
// y = x W^T for N rows
static void ahead(float *y, const float *x, const Weights &w, bool add = false) {
    narrower(t1, x, size_t(N) * w.cols); narrower(t2, w.x, w.size());
    mul(y, t1, t2, N, w.rows, w.cols, add);
}
static void back(float *dx, const float *dy, const float *x, const Weights &w) {       // adds to dx and to w.g
    narrower(t1, dy, size_t(N) * w.rows); turned(t2, w.x, w.rows, w.cols);
    mul(dx, t1, t2, N, w.cols, w.rows, true);
    turned(t1, dy, N, w.rows); turned(t2, x, N, w.cols);
    mul(w.g, t1, t2, w.rows, w.cols, N, true);
}

struct Text { const signed char *states; int n, prompt; const int *ids; bool packed; };        // packed: two numbers in a byte, see fill

int main(int argc, char **argv) {
    std::map<std::string, std::string> opt;
    for (int i = 1; i + 1 < argc; i += 2) opt[argv[i]] = argv[i + 1];
    auto number = [&](const char *name, double otherwise) { return opt.count(name) ? std::stod(opt[name]) : otherwise; };
    const std::string data = opt["--data"], init = opt["--init"], out = opt["--out"];
    const bool attention = number("--attention", 1);
    // block: 0 one word at a time, 1 DFlash (all words at once), 2 DFlash 2 (then a small step that knows the word before),
    // 3 DSpark (the same, with tables of its own).
    const int block = int(number("--block", 0)), layers = int(number("--layers", 1));
    const float tv = float(number("--tv", 0)), sharp = float(number("--sharp", 1));    // the share of DSpark's loss; sharp 0: only the model's best word counts
    double top_rate = number("--rate", 1e-3);
    const int depths = int(number("--depths", 7));       // which hidden states to use, a bit for each
    const double seconds = number("--seconds", 60), every = number("--every", 500), decay = number("--decay", 0.02);
    const float mix = float(number("--mix", 0.5)), dropped = float(number("--drop", 0.1)), dropped_in = float(number("--drop_in", 0.1));
    auto read_all = [](const std::string &path) {
        FILE *f = fopen(path.c_str(), "rb"); if (!f) { fprintf(stderr, "no %s\n", path.c_str()); exit(1); }
        _fseeki64(f, 0, SEEK_END); std::vector<char> b(_ftelli64(f)); _fseeki64(f, 0, SEEK_SET);
        for (size_t at = 0; at < b.size();) at += fread(&b[at], 1, std::min<size_t>(b.size() - at, 1 << 30), f);
        fclose(f); return b;
    };
    auto map_file = [](const std::string &path, size_t &bytes) {
        HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        LARGE_INTEGER size;
        if (f == INVALID_HANDLE_VALUE || !GetFileSizeEx(f, &size)) { fprintf(stderr, "no %s\n", path.c_str()); exit(1); }
        bytes = size_t(size.QuadPart);
        const void *p = MapViewOfFile(CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr), FILE_MAP_READ, 0, 0, 0);
        if (!p) { fprintf(stderr, "cannot map %s\n", path.c_str()); exit(1); }
        return (const signed char *)p;
    };
    // init: int32 words, padded, then the token of each row, E, U
    const std::vector<char> start = read_all(init);
    const int words = ((int *)start.data())[0], padded = ((int *)start.data())[1];
    const int *known = (int *)start.data() + 2;
    const float *E0 = (float *)(known + words), *U0 = E0 + size_t(padded) * DIM;
    const float *H0 = U0 + size_t(padded) * DIM;        // the model's own output head for these words
    std::vector<int> row(131072, -1);
    for (int i = 0; i < words; i++) row[known[i]] = i;
    // Several sets of texts, with commas between them. All texts that test the drafter come from the first one, so that results
    // can be compared. The states stay on the disk, and Windows keeps in memory what fits.
    std::vector<Text> texts, held, final_texts;
    std::vector<std::vector<char>> all_tokens;
    size_t total = 0, count = 0;
    for (size_t from = 0, set = 0; from < data.size(); set++) {
        const size_t to = std::min(data.find(',', from), data.size());
        const std::string name = data.substr(from, to - from);
        from = to + 1;
        all_tokens.push_back(read_all(name + ".tokens"));
        size_t bytes = 0, at = 0;
        FILE *halves = fopen((name + ".states4").c_str(), "rb");
        const bool packed = halves;
        if (halves) fclose(halves);
        const size_t per_token = packed ? IN / 2 : IN;
        const signed char *states = map_file(name + (packed ? ".states4" : ".states"), bytes);
        const std::vector<char> &tokens = all_tokens.back();
        for (const int *p = (int *)tokens.data(), *end = p + tokens.size() / 4; p + 2 < end; p += 2 + p[0]) {
            if (p + 2 + p[0] > end) break;
            Text t{states + at * per_token, p[0] - 1, p[1], p + 2, packed};        // n: tokens with hidden states
            at += t.n;
            if (at * per_token > bytes) break;
            if (t.n - t.prompt < 8 || t.n > LONGEST) continue;
            const size_t which = set ? 1 : count++ % 50;
            (which == 0 ? held : which == 25 ? final_texts : texts).push_back(t);      // held decides when to stop, final_texts only gives the result
            total += t.n;
        }
    }
    if (opt.count("--most") && texts.size() > number("--most", 0)) texts.resize(size_t(number("--most", 0)));
    printf("%zu texts to learn from, %zu to decide when to stop, %zu for the result, %zu tokens, %d words\n", texts.size(), held.size(), final_texts.size(), total, words);

    const uint32_t seed = uint32_t(number("--seed", 1));       // another one gives other starting numbers, another order and other gaps
    std::mt19937 dice(seed);
    std::vector<Weights> all;
    all.reserve(40);
    auto weights = [&](const char *name, int rows, int cols, float size, const float *from = nullptr) -> Weights & {
        Weights w{name, rows, cols, room<float>(size_t(rows) * cols), room<float>(size_t(rows) * cols), room<float>(size_t(rows) * cols), room<float>(size_t(rows) * cols)};
        std::vector<float> v(w.size());
        std::normal_distribution<float> bell(0, size);
        if (from) memcpy(v.data(), from, v.size() * 4); else if (size) for (float &x : v) x = bell(dice);
        check(cudaMemcpy(w.x, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
        all.push_back(w);
        return all.back();
    };
    const float unit = 1 / sqrtf(DIM);
    Weights &V = weights("V", DIM, IN, 1 / sqrtf(IN)), &E = weights("E", padded, DIM, 0, E0), &U = weights("U", padded, DIM, 0, U0);
    Weights &A = weights("A", DIM, DIM, unit), &C = weights("C", FF, DIM, unit), &D = weights("D", DIM, FF, 0);
    Weights &Q = weights("Q", DIM, DIM, unit), &K = weights("K", DIM, DIM, unit), &X = weights("X", DIM, DIM, unit), &O = weights("O", DIM, DIM, 0), &P = weights("P", WORDS, DIM, unit);
    struct Layer { Weights *C, *D, *Q, *K, *X, *O; float *k, *v, *dk, *dv; };
    std::vector<Layer> net = {{&C, &D, &Q, &K, &X, &O}};
    for (int l = 1; l < layers; l++) {
        auto of = [&](const char *name, int rows, int cols, float size) { return &weights((name + std::to_string(l)).c_str(), rows, cols, size); };
        Layer y; y.C = of("C", FF, DIM, unit); y.D = of("D", DIM, FF, 0); y.Q = of("Q", DIM, DIM, unit); y.K = of("K", DIM, DIM, unit); y.X = of("X", DIM, DIM, unit); y.O = of("O", DIM, DIM, 0);
        net.push_back(y);
    }
    Weights *M1 = block == 3 ? &weights("M1", padded, DIM, unit) : nullptr, *M2 = block == 3 ? &weights("M2", padded, DIM, 0) : nullptr;

    t1 = room<uint16_t>(size_t(std::max<int>(N, FF)) * padded); t2 = room<uint16_t>(size_t(std::max<int>(padded, IN)) * std::max<int>(N, FF));
    uint16_t *h = room<uint16_t>(size_t(N) * IN), *h_turned = room<uint16_t>(size_t(N) * IN);
    signed char *h8 = room<signed char>(size_t(N) * IN);
    auto wide = [&](int cols = DIM) { return room<float>(size_t(N) * cols); };
    struct Inner { float *n1, *s1, *q, *o, *P, *n2, *s2, *u; };
    struct Step { std::vector<Inner> in; float *a, *z, *n3, *s3, *e; } s[WORDS];
    for (Step &x : s) {
        for (int l = 0; l < layers; l++) x.in.push_back({wide(), wide(1), wide(), wide(), room<float>(size_t(N) * HEADS * LONGEST), wide(), wide(1), wide(FF)});
        x.a = wide(); x.z = wide(); x.n3 = wide(); x.s3 = wide(1); x.e = wide();
    }
    for (Layer &y : net) { y.k = wide(); y.v = wide(); y.dk = wide(); y.dv = wide(); }
    float *scores = wide(padded), *dz = wide(), *dn = wide(), *db = wide(), *da = wide(), *du = wide(FF), *dO = wide(), *dq = wide(), *dnotes = wide(), *S = room<float>(size_t(N) * HEADS * LONGEST);
    uint16_t *head = room<uint16_t>(size_t(padded) * 3072), *last = room<uint16_t>(size_t(N) * 3072);
    { float *f = room<float>(size_t(padded) * 3072); check(cudaMemcpy(f, H0, size_t(padded) * 3072 * 4, cudaMemcpyHostToDevice)); narrower(head, f, size_t(padded) * 3072); check(cudaDeviceSynchronize()); check(cudaFree(f)); }
    float *odds = room<float>(size_t(N + WORDS + 1) * padded);
    float *loss = wide(1), *sure = wide(1), *norm2 = room<float>(1);
    int *guess = room<int>(N), *first = room<int>(N), *word[WORDS + 1];
    float *weight[WORDS];
    for (int *&w : word) w = room<int>(N);
    for (float *&w : weight) w = wide(1);
    const size_t wideN = size_t(N) * DIM;
    auto zero = [](float *p, size_t n) { check(cudaMemsetAsync(p, 0, n * 4)); };
    auto copy = [](float *to, const float *from, size_t n) { check(cudaMemcpyAsync(to, from, n * 4, cudaMemcpyDeviceToDevice)); };
#define ALL(kernel, n) RUN(kernel, blocks_for(n), 256)
#define ROWS(kernel) RUN(kernel, N / 8, 256)

    // A batch: whole texts, one after the other.
    struct Batch { signed char *h; int *first, *word[WORDS + 1]; float *weight[WORDS]; double sum[WORDS]; int used; };
    auto new_batch = [&] {
        Batch b;
        check(cudaMallocHost(&b.h, size_t(N) * IN)); check(cudaMallocHost(&b.first, N * 4));
        for (int *&w : b.word) check(cudaMallocHost(&w, N * 4));
        for (float *&w : b.weight) check(cudaMallocHost(&w, N * 4));
        return b;
    };
    float share[WORDS];                  // how much each word counts
    for (int w = 0; w < WORDS; w++) share[w] = powf(0.8f, float(w));
    auto fill = [&](Batch &b, const std::vector<Text> &from, size_t &next) {
        int n = 0;
        for (double &x : b.sum) x = 0;
        while (n < N && next < from.size()) {
            const Text &t = from[next];
            const int take = std::min(t.n, N - n);
            if (take < t.n && n) break;
            if (t.packed) {     // 15 levels, 7/16 apart
                static const std::vector<uint16_t> pair = [] { std::vector<uint16_t> v(256); for (int i = 0; i < 256; i++) v[i] = uint16_t(uint8_t(((i & 15) - 8) * 7) | uint8_t(((i >> 4) - 8) * 7) << 8); return v; }();
                uint16_t *to = (uint16_t *)(b.h + size_t(n) * IN);
                const uint8_t *from = (const uint8_t *)t.states;
                for (size_t i = 0; i < size_t(take) * IN / 2; i++) to[i] = pair[from[i]];
            }
            else memcpy(b.h + size_t(n) * IN, t.states, size_t(take) * IN);
            for (int d = 0; d < 3; d++) if (!(depths >> d & 1)) for (int i = 0; i < take; i++) memset(b.h + size_t(n + i) * IN + d * 3072, 0, 3072);
            for (int i = 0; i < take; i++) {
                b.first[n + i] = n;
                for (int w = 0; w <= WORDS; w++) {
                    b.word[w][n + i] = i + 1 + w <= t.n ? row[t.ids[i + 1 + w]] : -1;
                    if (w) { const float x = i >= t.prompt - 1 && b.word[w][n + i] >= 0; b.weight[w - 1][n + i] = x; b.sum[w - 1] += x; }
                }
            }
            n += take; next++;
        }
        b.used = n;
        for (int i = n; i < N; i++) { b.first[i] = i; for (int *w : b.word) w[i] = -1; for (float *w : b.weight) w[i] = 0; }
        if (n < N) memset(b.h + size_t(n) * IN, 0, size_t(N - n) * IN);
        for (int w = 0; w < WORDS; w++) for (int i = 0; i < N; i++) b.weight[w][i] *= share[w] / std::max(1., b.sum[w]);
    };
    // Runs the network, and also backwards if it is learning. Returns the loss of each word.
    std::vector<float> host(N), sures(N * WORDS);
    std::vector<int> guesses(N * WORDS);
    auto run = [&](const Batch &b, bool learn, double *losses, uint32_t seed) {
        auto send = [](void *to, const void *from, size_t n) { check(cudaMemcpyAsync(to, from, n, cudaMemcpyHostToDevice)); };
        send(h8, b.h, size_t(N) * IN); send(first, b.first, N * 4);
        for (int w = 0; w <= WORDS; w++) send(word[w], b.word[w], N * 4);
        for (int w = 0; w < WORDS; w++) send(weight[w], b.weight[w], N * 4);
        RUN(widen_states, blocks_for(size_t(N / 32) * (IN / 32), 8), 256)(h, h_turned, h8, N);
        narrower(t2, V.x, V.size());
        mul(s[0].a, h, t2, N, DIM, IN, false);
        const float leave = learn ? dropped : 0, leave_in = learn ? dropped_in : 0, teach = learn ? mix : 0;
        if (leave_in) ALL(drop, wideN)(s[0].a, wideN, leave_in, seed);
        if (teach || (tv && learn && sharp)) { ALL(first_state, size_t(N) * 3072)(last, h); mul(odds, last, head, N, padded, 3072, false); RUN(soften, N, 256)(odds, padded, sharp ? sharp : 1); }
        if (learn) { for (Layer &y : net) { zero(y.dk, wideN); zero(y.dv, wideN); } zero(dnotes, wideN); }
        struct Kept { float *dn; };
        static float *dn3[WORDS] = {};        // gradients of norm(z)
        if (!dn3[0]) for (float *&d : dn3) d = wide();
        for (int i = 0; i < WORDS; i++) {
            Step &x = s[i];
            if (i && !block) ahead(x.a, s[i - 1].n3, A);
            if (block && i) { copy(x.a, s[0].a, wideN); ALL(add_row, wideN)(x.a, P.x + i * DIM); }
            else ALL(look_up, wideN)(x.a, E.x, word[i]);
            copy(x.z, x.a, wideN);
            for (int l = 0; l < layers; l++) {
                Layer &w = net[l]; Inner &y = x.in[l];
                if (attention) {
                    ROWS(norm)(y.n1, y.s1, x.z);
                    ahead(y.q, y.n1, *w.Q);
                    // As in DFlash, the notes of every layer come straight from the model's states, so a prompt's can be made at once.
                    if (i == 0) { ahead(w.k, x.in[0].n1, *w.K); ahead(w.v, x.in[0].n1, *w.X); }
                    RUN(attend, N * HEADS / 8, 256)(y.o, y.P, y.q, w.k, w.v, first);
                    ahead(x.z, y.o, *w.O, true);
                }
                ROWS(norm)(y.n2, y.s2, x.z);
                ahead(y.u, y.n2, *w.C);
                ALL(relu2, size_t(N) * FF)(y.u, size_t(N) * FF);
                if (leave) ALL(drop, size_t(N) * FF)(y.u, size_t(N) * FF, leave, seed + 1 + i + 1000 * l);
                ahead(x.z, y.u, *w.D, true);
            }
            if (block == 2 && i) { zero(x.e, wideN); ALL(look_up, wideN)(x.e, E.x, word[i]); ahead(x.z, x.e, A, true); }
            ROWS(norm)(x.n3, x.s3, x.z);
            ahead(scores, x.n3, U);
            if (block == 3) { zero(x.e, wideN); ALL(look_up, wideN)(x.e, M1->x, word[i]); ahead(scores, x.e, *M2, true); }
            RUN(judge, N, 256)(scores, padded, word[i + 1], weight[i], loss, guess, sure, odds + size_t(i + 1) * padded, teach, learn ? tv : 0, sharp == 0);
            if (learn) { zero(dn3[i], wideN); back(dn3[i], scores, x.n3, U); }
            if (learn && block == 3) { zero(db, wideN); back(db, scores, x.e, *M2); ALL(look_up_back, wideN)(M1->g, db, word[i]); }
            if (losses) {
                check(cudaMemcpy(host.data(), loss, N * 4, cudaMemcpyDeviceToHost));
                for (float l : host) losses[i] += l / share[i];
                if (!learn) { check(cudaMemcpy(&guesses[i * N], guess, N * 4, cudaMemcpyDeviceToHost)); check(cudaMemcpy(&sures[i * N], sure, N * 4, cudaMemcpyDeviceToHost)); }
            }
        }
        if (!learn) return;
        for (int i = WORDS - 1; i >= 0; i--) {
            Step &x = s[i];
            zero(dz, wideN); ROWS(norm_back)(dz, dn3[i], x.n3, x.s3);
            if (block == 2 && i) { zero(db, wideN); back(db, dz, x.e, A); ALL(look_up_back, wideN)(E.g, db, word[i]); }
            for (int l = layers - 1; l >= 0; l--) {         // dz is the gradient of what the layer passes on
                Layer &w = net[l]; Inner &y = x.in[l];
                zero(du, size_t(N) * FF); back(du, dz, y.u, *w.D);
                if (leave) ALL(drop, size_t(N) * FF)(du, size_t(N) * FF, leave, seed + 1 + i + 1000 * l);
                ALL(relu2_back, size_t(N) * FF)(du, y.u, size_t(N) * FF, 1 - leave);
                zero(dn, wideN); back(dn, du, y.n2, *w.C);
                ROWS(norm_back)(dz, dn, y.n2, y.s2);
                if (!attention) continue;
                zero(dO, wideN); back(dO, dz, y.o, *w.O);
                RUN(attend_back_q, N * HEADS / 8, 256)(dq, S, y.P, dO, w.k, w.v, first);
                RUN(attend_back_kv, N * HEADS / 8, 256)(w.dk, w.dv, S, y.P, dO, y.q, first);
                zero(dn, wideN); back(dn, dq, y.n1, *w.Q);
                if (i == 0) { back(dnotes, w.dk, x.in[0].n1, *w.K); back(dnotes, w.dv, x.in[0].n1, *w.X); if (l == 0) ALL(add, wideN)(dn, dnotes, wideN); }
                ROWS(norm_back)(dz, dn, y.n1, y.s1);
            }
            if (block) {
                if (i == WORDS - 1) zero(da, wideN);
                if (i) { RUN(add_row_back, (DIM + 255) / 256, 256)(P.g + i * DIM, dz); ALL(add, wideN)(da, dz, wideN); continue; }
                ALL(add, wideN)(dz, da, wideN);
            }
            ALL(look_up_back, wideN)(E.g, dz, word[i]);
            if (i) back(dn3[i - 1], dz, s[i - 1].n3, A);
            else { if (leave_in) ALL(drop, wideN)(dz, wideN, leave_in, seed); turned(t1, dz, N, DIM); mul(V.g, t1, h_turned, DIM, IN, N, true); }
        }
    };
    if (opt.count("--check")) {         // compares each gradient with the change of the loss
        Batch b = new_batch(); size_t next = 0; fill(b, texts, next);
        for (Weights &w : all) { if (w.name[0] == 'O' || w.name[0] == 'D' || w.name == "M2") { std::vector<float> r(w.size()); std::normal_distribution<float> bell(0, .02f); for (float &x : r) x = bell(dice); check(cudaMemcpy(w.x, r.data(), r.size() * 4, cudaMemcpyHostToDevice)); } }
        const bool checked = true;     // with the same numbers dropped
        double l[WORDS] = {}; run(b, true, l, 7); printf("loss %.4f\n", l[0]);
        for (Weights &w : all) {        // step along the gradient
            std::vector<float> g(w.size()), x(w.size()), y;
            for (Weights &o : all) check(cudaMemset(o.g, 0, o.size() * 4));
            run(b, true, nullptr, 7);
            check(cudaMemcpy(g.data(), w.g, g.size() * 4, cudaMemcpyDeviceToHost)); check(cudaMemcpy(x.data(), w.x, x.size() * 4, cudaMemcpyDeviceToHost));
            double gg = 0; for (float a : g) gg += double(a) * a;
            const double eps = 0.02 / sqrt(gg + 1e-30); double ls[2];
            for (int side = 0; side < 2; side++) {
                y = x; for (size_t i = 0; i < y.size(); i++) y[i] += float((side ? eps : -eps) * g[i]);
                check(cudaMemcpy(w.x, y.data(), y.size() * 4, cudaMemcpyHostToDevice));
                double q[WORDS] = {}; run(b, checked, q, 7); ls[side] = 0; for (int w = 0; w < WORDS; w++) ls[side] += q[w] * share[w];
            }
            check(cudaMemcpy(w.x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
            printf("%s: expected change %.6f, measured %.6f\n", w.name.c_str(), 2 * eps * gg, ls[1] - ls[0]);
        }
        return 0;
    }
    auto test = [&](const std::vector<Text> &held, const char *dump) {
        static Batch b = new_batch();
        double right[WORDS] = {}, tried[WORDS] = {};
        FILE *f = dump ? fopen(dump, "wb") : nullptr, *f2 = dump ? fopen((dump + std::string(".all")).c_str(), "wb") : nullptr;
        for (size_t next = 0; next < held.size();) {
            fill(b, held, next);
            double l[WORDS] = {};
            run(b, false, l, 0);
            // For simulate.py: for each place and distance, whether the guess is right if all words before it are known, and how sure it is.
            if (f) for (int i = 0; i < b.used; i++) {
                const int start = b.first[i] == i, answer = b.weight[0][i] > 0;
                fwrite(&start, 4, 1, f2); fwrite(&answer, 4, 1, f2);
                for (int w = 0; w < WORDS; w++) { const float v = b.word[w + 1][i] < 0 ? -2 : guesses[w * N + i] == b.word[w + 1][i] ? sures[w * N + i] : -sures[w * N + i]; fwrite(&v, 4, 1, f2); }
            }
            for (int i = 0; i < b.used; i++) {
                if (i + WORDS < N && b.word[WORDS][i] < 0 && b.first[i] != b.first[std::min(N - 1, i + WORDS)]) continue;
                bool ok = b.weight[0][i] > 0 || (b.word[1][i] < 0 && i + 1 < b.used && b.weight[0][i + 1] > 0);
                for (int w = 0; w < WORDS && ok; w++) {
                    tried[w]++;
                    ok = guesses[w * N + i] == b.word[w + 1][i];
                    right[w] += ok;
                    if (f) { const float r[3] = {float(w), sures[w * N + i], float(ok)}; fwrite(r, 4, 3, f); }
                }
            }
        }
        if (f) { fclose(f); fclose(f2); }
        printf("right:");
        for (int w = 0; w < WORDS; w++) printf(" %.1f%%", 100 * right[w] / tried[w]);
        double few = 1; for (int w = 2; w >= 0; w--) few = 1 + right[w] / tried[w] * few;
        double most = 1; for (int w = WORDS - 1; w >= 0; w--) most = 1 + right[w] / tried[w] * most;
        printf(". Words per pass with 3 guesses: %.3f", few);
        if (WORDS > 3) printf(", with %d: %.3f", int(WORDS), most);
        printf("\n"); fflush(stdout);
        return most;
    };
    Batch ready[2] = {new_batch(), new_batch()};
    size_t next = 0;
    int epoch = 0;
    auto refill = [&](Batch &b) { if (next >= texts.size()) { next = 0; epoch++; } if (next == 0) std::shuffle(texts.begin(), texts.end(), dice); fill(b, texts, next); };
    refill(ready[0]);
    const auto begun = std::chrono::steady_clock::now();
    auto spent = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count(); };
    double mean[WORDS] = {}, best = 0, told = 0;
    int since = 0;
    auto save = [&] {
        FILE *f = fopen((out + ".net").c_str(), "wb");
        const int head[4] = {DIM, words, padded, attention};
        fwrite(head, 4, 4, f); fwrite(known, 4, words, f);
        for (Weights &w : all) { std::vector<float> x(w.size()); check(cudaMemcpy(x.data(), w.x, x.size() * 4, cudaMemcpyDeviceToHost)); fwrite(x.data(), 4, x.size(), f); }
        fclose(f);
    };
    auto load = [&](std::string from = "") {
        FILE *f = fopen(((from.empty() ? out : from) + ".net").c_str(), "rb");
        _fseeki64(f, 16 + 4ll * words, SEEK_SET);
        for (Weights &w : all) { std::vector<float> x(w.size()); if (fread(x.data(), 4, x.size(), f) != x.size()) exit(1); check(cudaMemcpy(w.x, x.data(), x.size() * 4, cudaMemcpyHostToDevice)); check(cudaMemset(w.m, 0, w.size() * 4)); }
        fclose(f);
    };
    int waited = 0, cuts = 0;
    if (opt.count("--from")) { load(opt["--from"]); best = test(held, nullptr); save(); }       // carry on from there
    for (int step = 0;; step++) {
        std::thread filler([&] { refill(ready[(step + 1) % 2]); });
        const double done = spent() / seconds;
        if (done >= 1 || step >= number("--steps", 1e9)) { filler.join(); break; }
        double l[WORDS] = {};
        run(ready[step % 2], true, step % 8 ? nullptr : l, uint32_t(step) * 7919 + 13 * seed);
        if (step % 8 == 0) { for (int i = 0; i < WORDS; i++) mean[i] += l[i]; since++; }
        check(cudaMemsetAsync(norm2, 0, 4));
        for (Weights &w : all) ALL(squares, w.size())(w.g, w.size(), norm2);
        float g2; check(cudaMemcpy(&g2, norm2, 4, cudaMemcpyDeviceToHost));
        if (!std::isfinite(g2)) { printf("the gradient is not finite at step %d\n", step); return 1; }
        const float rate = float(top_rate * std::min(1., (step + 1) / 200.)), shrink = std::min(1.f, 1 / (sqrtf(g2) + 1e-9f));
        for (Weights &w : all) ALL(adam, w.size())(w.x, w.m, w.v, w.g, w.size(), rate, float(decay), shrink, 1 / (1 - powf(0.9f, step + 1.f)), 1 / (1 - powf(0.99f, step + 1.f)));
        filler.join();
        if ((step + 1) % int(every) == 0) {
            told = spent();
printf("%4.0f s, step %d, round %d, rate %.6f, loss", told, step + 1, epoch, rate);
            for (double x : mean) printf(" %.3f", x / since);
            printf(". ");
            for (double &x : mean) x = 0;
            since = 0;
            const double w = test(held, nullptr);
            if (w > best + 0.001) { best = w; waited = 0; save(); }
            else if (++waited == 2) {       // no better twice: go back to the best weights and take smaller steps
                if (++cuts == 4) { printf("stopped: smaller steps no longer help\n"); break; }
                top_rate *= 0.3; waited = 0; load();
            }
        }
    }
    load();
    printf("texts that decided when to stop: "); test(held, (out + ".odds").c_str());
    printf("texts never used before:         "); test(final_texts, (out + ".odds2").c_str());
}
