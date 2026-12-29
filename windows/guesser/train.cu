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
__global__ void judge(float *x, int cols, const int *want, const float *weight, float *loss, int *guess, float *sure, const float *odds, float mix) {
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
    if (how == 0) mix = 0;
    else odds += size_t(blockIdx.x) * cols;         // the caller has moved it to the right token
    for (int i = threadIdx.x; i < cols; i += 256) x[i] = how * (expf(x[i] - top) / sum - (1 - mix) * (i == w) - (mix > 0 ? mix * odds[i] : 0));
}
__global__ void soften(float *x, int cols) {        // softmax in place
    __shared__ float some[8];
    x += size_t(blockIdx.x) * cols;
    float top = -1e30f, sum = 0;
    for (int i = threadIdx.x; i < cols; i += 256) top = fmaxf(top, x[i]);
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

struct Text { size_t at; int n, prompt; const int *ids; };

int main(int argc, char **argv) {
    std::map<std::string, std::string> opt;
    for (int i = 1; i + 1 < argc; i += 2) opt[argv[i]] = argv[i + 1];
    auto number = [&](const char *name, double otherwise) { return opt.count(name) ? std::stod(opt[name]) : otherwise; };
    const std::string data = opt["--data"], init = opt["--init"], out = opt["--out"];
    const bool attention = number("--attention", 1);
    const int block = int(number("--block", 0));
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
    // init: int32 words, padded, then the token of each row, E, U
    const std::vector<char> start = read_all(init);
    const int words = ((int *)start.data())[0], padded = ((int *)start.data())[1];
    const int *known = (int *)start.data() + 2;
    const float *E0 = (float *)(known + words), *U0 = E0 + size_t(padded) * DIM;
    const float *H0 = U0 + size_t(padded) * DIM;        // the model's own output head for these words
    std::vector<int> row(131072, -1);
    for (int i = 0; i < words; i++) row[known[i]] = i;
    const std::vector<char> tokens = read_all(data + ".tokens"), states = read_all(data + ".states");
    std::vector<Text> texts, held, final_texts;
    size_t at = 0, total = 0;
    for (const int *p = (int *)tokens.data(), *end = p + tokens.size() / 4; p + 2 < end; p += 2 + p[0]) {
        Text t{at, p[0] - 1, p[1], p + 2};        // n: tokens with hidden states
        at += t.n;
        if (at * IN > states.size()) break;
        if (t.n - t.prompt < 8 || t.n > LONGEST) continue;
        const size_t which = (texts.size() + held.size() + final_texts.size()) % 50;
        (which == 0 ? held : which == 25 ? final_texts : texts).push_back(t);      // held decides when to stop, final_texts only gives the result
        total += t.n;
    }
    if (opt.count("--most") && texts.size() > number("--most", 0)) texts.resize(size_t(number("--most", 0)));
    printf("%zu texts to learn from, %zu to decide when to stop, %zu for the result, %zu tokens, %d words\n", texts.size(), held.size(), final_texts.size(), total, words);

    std::mt19937 dice(1);
    std::vector<Weights> all;
    all.reserve(20);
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

    t1 = room<uint16_t>(size_t(std::max<int>(N, FF)) * padded); t2 = room<uint16_t>(size_t(std::max<int>(padded, IN)) * std::max<int>(N, FF));
    uint16_t *h = room<uint16_t>(size_t(N) * IN), *h_turned = room<uint16_t>(size_t(N) * IN);
    signed char *h8 = room<signed char>(size_t(N) * IN);
    auto wide = [&](int cols = DIM) { return room<float>(size_t(N) * cols); };
    struct Step { float *a, *n1, *s1, *q, *o, *P, *b, *n2, *s2, *u, *z, *n3, *s3, *e; } s[WORDS];
    for (Step &x : s) x = {wide(), wide(), wide(1), wide(), wide(), room<float>(size_t(N) * HEADS * LONGEST), wide(), wide(), wide(1), wide(FF), wide(), wide(), wide(1), wide()};
    float *k = wide(), *v = wide(), *dk = wide(), *dv = wide(), *scores = wide(padded), *dz = wide(), *dn = wide(), *db = wide(), *da = wide(), *du = wide(FF), *dO = wide(), *dq = wide(), *S = room<float>(size_t(N) * HEADS * LONGEST);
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
            memcpy(b.h + size_t(n) * IN, states.data() + t.at * IN, size_t(take) * IN);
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
        if (teach) { ALL(first_state, size_t(N) * 3072)(last, h); mul(odds, last, head, N, padded, 3072, false); RUN(soften, N, 256)(odds, padded); }
        if (learn) { zero(dk, wideN); zero(dv, wideN); }
        struct Kept { float *dn; };
        static float *dn3[WORDS] = {};        // gradients of norm(z)
        if (!dn3[0]) for (float *&d : dn3) d = wide();
        for (int i = 0; i < WORDS; i++) {
            Step &x = s[i];
            if (i && !block) ahead(x.a, s[i - 1].n3, A);
            if (block && i) { copy(x.a, s[0].a, wideN); ALL(add_row, wideN)(x.a, P.x + i * DIM); }
            else ALL(look_up, wideN)(x.a, E.x, word[i]);
            copy(x.b, x.a, wideN);
            if (attention) {
                ROWS(norm)(x.n1, x.s1, x.a);
                ahead(x.q, x.n1, Q);
                if (i == 0) { ahead(k, x.n1, K); ahead(v, x.n1, X); }
                RUN(attend, N * HEADS / 8, 256)(x.o, x.P, x.q, k, v, first);
                ahead(x.b, x.o, O, true);
            }
            ROWS(norm)(x.n2, x.s2, x.b);
            ahead(x.u, x.n2, C);
            ALL(relu2, size_t(N) * FF)(x.u, size_t(N) * FF);
            if (leave) ALL(drop, size_t(N) * FF)(x.u, size_t(N) * FF, leave, seed + 1 + i);
            copy(x.z, x.b, wideN);
            ahead(x.z, x.u, D, true);
            if (block == 2 && i) { zero(x.e, wideN); ALL(look_up, wideN)(x.e, E.x, word[i]); ahead(x.z, x.e, A, true); }
            ROWS(norm)(x.n3, x.s3, x.z);
            ahead(scores, x.n3, U);
            RUN(judge, N, 256)(scores, padded, word[i + 1], weight[i], loss, guess, sure, odds + size_t(i + 1) * padded, teach);
            if (learn) { zero(dn3[i], wideN); back(dn3[i], scores, x.n3, U); }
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
            zero(du, size_t(N) * FF); back(du, dz, x.u, D);
            if (leave) ALL(drop, size_t(N) * FF)(du, size_t(N) * FF, leave, seed + 1 + i);
            ALL(relu2_back, size_t(N) * FF)(du, x.u, size_t(N) * FF, 1 - leave);
            zero(dn, wideN); back(dn, du, x.n2, C);
            ROWS(norm_back)(dz, dn, x.n2, x.s2);            // dz is now the gradient of b
            if (attention) {
                zero(dO, wideN); back(dO, dz, x.o, O);
                RUN(attend_back_q, N * HEADS / 8, 256)(dq, S, x.P, dO, k, v, first);
                RUN(attend_back_kv, N * HEADS / 8, 256)(dk, dv, S, x.P, dO, x.q, first);
                zero(dn, wideN); back(dn, dq, x.n1, Q);
                if (i == 0) { back(dn, dk, x.n1, K); back(dn, dv, x.n1, X); }
                ROWS(norm_back)(dz, dn, x.n1, x.s1);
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
        for (Weights &w : all) { if (w.name == "O" || w.name == "D") { std::vector<float> r(w.size()); std::normal_distribution<float> bell(0, .02f); for (float &x : r) x = bell(dice); check(cudaMemcpy(w.x, r.data(), r.size() * 4, cudaMemcpyHostToDevice)); } }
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
        FILE *f = dump ? fopen(dump, "wb") : nullptr;
        for (size_t next = 0; next < held.size();) {
            fill(b, held, next);
            double l[WORDS] = {};
            run(b, false, l, 0);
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
        if (f) fclose(f);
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
        run(ready[step % 2], true, step % 8 ? nullptr : l, uint32_t(step) * 7919 + 13);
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
