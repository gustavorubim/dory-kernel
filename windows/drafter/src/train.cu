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
//
// --block 4 is a small diffusion model. All words of the block start out unknown. In each of --looks rounds it guesses every
// word again, from the words that it is sure of by then, before and behind it. In training a random share is known:
//   a = V h + E[w] + P[i] + sum of B[j - i] E[word j] over the known words j.
//
// --among 1 adds what the papers have: in each layer, the words of a block also look at each other, before the hidden layer:
//   z_i += OM sum over j of softmax(QM norm(z_i) . KM norm(z_j)) XM norm(z_j)
// With --block 1 that is DFlash, and with --block 3 DSpark. With --block 4 it is Mask-Predict: a known word stands in its own
// place, a = V h + E[w] + P[i] + B E[word i], and only the unknown words are trained. The number of known words is 0 to the
// size of the block - 1, all equally likely.
//
// The notes on earlier words can be smaller:
//   KVH=2 (when compiling): grouped-query attention, arXiv 2305.13245. The 8 heads ask their own questions, but every 4 of them
//   share a key and a value.
//   --latent 128: multi-head latent attention, DeepSeek-V2, arXiv 2405.04434. Of each word only c = R norm(a) is kept, 128 numbers,
//   and all heads' keys K c and values X c are made from it. With --shared 1 all layers use the same c, as in cross-layer
//   attention, arXiv 2405.12981.
//
// Other variants: --layers more than one, --untied 1 (each guess has weights of its own), --linear 1 (a memory that fades
// instead of attention), --foresee (a learns to be what it will be when the next word is there), --muon 1, 2 or 3 (Muon, NorMuon or SAMuon-lite
// instead of Adam, for all matrices but the word tables),
// --elsewhere (how much places count where no pass would start), --aux 1 (a = A norm(z) + F relu(C norm(b))^2 + E[guess], so that
// what helps the next guess doesn't have to share z with the odds, as in HCSpec).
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
#ifndef FFX
#define FFX 4           // how much larger the hidden layer is
#endif
#ifndef HEADS
#define HEADS 8         // how many heads each attention has. More of them than DIM / 64 make it wider than the network
#endif
#ifndef KVH
#define KVH HEADS       // how many of them have a key and a value of their own
#endif
enum : int { IN = 3 * 3072, HEAD = DIM / 8, SPAN = HEADS * HEAD, FF = FFX * DIM, WORDS = AHEAD, N = 2048, LONGEST = 512,
             ASKERS = HEADS / KVH, NOTE = KVH * HEAD };     // heads that share a key, and the numbers in all keys of a word
static_assert(NOTE % 128 == 0, "the matrix product works on 128 rows at a time, so fewer than two keys of 64 numbers are never made");
#define FN static __device__ __forceinline__
#define UNROLL _Pragma("unroll")
static void check(cudaError_t e) { if (e != cudaSuccess) { fprintf(stderr, "train: %s\n", cudaGetErrorString(e)); exit(1); } }
FN int lane() { return threadIdx.x % 32; }
FN int warp() { return threadIdx.x / 32; }
FN float sum_lanes(float v) { for (int k = 16; k; k /= 2) v += __shfl_xor_sync(~0u, v, k); return v; }

// ---------- matrix product: C[m][n] += A[m][k] B[n][k], in BF16 on the tensor cores ----------
// A block makes 128 x 128 numbers of C. It copies 64 columns of A and B at a time to its shared memory, and each of its 16
// warps multiplies them for 32 x 32 numbers. m and n must be multiples of 128, and k of 64.
// Copies a piece of 128 rows x 64 numbers into shared memory, in the order that the tensor cores want: pairs of neighbours in
// a row. TURNED: the matrix lies in memory the other way round, so the 128 rows are columns there. Two rows of memory give
// the pairs. A thread takes 8 columns, and the 32 lanes take different pairs, so they never write to the same bank.
template <bool TURNED> __device__ __forceinline__ void piece(uint4 *s, const uint16_t *A, int row, int k0, int stride) {
    if (TURNED) {
        const uint16_t *from = A + size_t(k0 + lane() * 2) * stride + row + warp() * 8;
        const uint4 x = *(const uint4 *)from, y = *(const uint4 *)(from + stride);
        uint32_t *to = (uint32_t *)s + warp() * 256 + lane();
        const uint32_t p[4] = {x.x, x.y, x.z, x.w}, q[4] = {y.x, y.y, y.z, y.w};
        UNROLL for (int j = 0; j < 4; j++) { to[j * 64] = (p[j] & 0xffff) | (q[j] << 16); to[j * 64 + 32] = (p[j] >> 16) | (q[j] & 0xffff0000u); }
    } else UNROLL for (int j = 0; j < 2; j++) {
        const int i = threadIdx.x + j * 512;
        s[i] = *(const uint4 *)(A + size_t(row + i / 8) * stride + k0 + i % 8 * 8);
    }
}
template <bool TURN_A, bool TURN_B, bool MANY> __global__ void __launch_bounds__(512) product(float *C, const uint16_t *A, const uint16_t *B, int m_rows, int n_cols, int depth, bool add) {
    __shared__ uint4 sa[1024], sb[1024];
    if (MANY) { A += size_t(blockIdx.z) * m_rows * depth; B += size_t(blockIdx.z) * n_cols * depth; C += size_t(blockIdx.z) * m_rows * n_cols; }      // several products of one shape
    const int m0 = blockIdx.y * 128, n0 = blockIdx.x * 128, wm = warp() / 4 * 32, wn = warp() % 4 * 32, g = lane() / 4, m = lane() % 4;
    float c[2][4][4] = {};
    for (int k0 = 0; k0 < depth; k0 += 64) {
        piece<TURN_A>(sa, A, m0, k0, TURN_A ? m_rows : depth);
        piece<TURN_B>(sb, B, n0, k0, TURN_B ? n_cols : depth);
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
#define EACH(n) for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < (n); i += size_t(gridDim.x) * blockDim.x)
__global__ void narrow(uint16_t *to, const float *from, size_t n) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) to[i] = bf16(from[i]);
}
__global__ void widen_states(uint16_t *to, const signed char *from, size_t n) { EACH(n) to[i] = bf16(from[i] / 16.f); }      // bytes in units of 1/16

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
FN float slope(int h) { return h < HEADS / 2 ? 0 : 1.f / (512 >> 16 / HEADS * (h - HEADS / 2)); }
// Without the softmax this is a memory of fixed size, the sum of all k v^T, that each head forgets at its own pace.
constexpr float FAINT = 1.f / 16;
// Where the key or value for head h is among the notes on word s.
FN size_t note(int s, int h) { return (size_t(s) * KVH + h / ASKERS) * HEAD; }
// A warp per head and token. first[t]: where the text of token t starts.
__global__ void attend(float *o, float *P, const float *q, const float *k, const float *v, const int *first, bool linear) {
    const int id = blockIdx.x * 8 + warp(), h = id % HEADS, t = id / HEADS, from = first[t], n = t - from + 1;
    float x[HEAD / 32], acc[HEAD / 32] = {}, top = -1e30f, sum = 0;
    UNROLL for (int j = 0; j < HEAD / 32; j++) x[j] = q[(t * HEADS + h) * HEAD + j * 32 + lane()] / sqrtf(HEAD);
    float *p = P + size_t(id) * LONGEST;
    for (int s = 0; s < n; s++) {
        float score = 0;
        UNROLL for (int j = 0; j < HEAD / 32; j++) score += x[j] * k[note(from + s, h) + j * 32 + lane()];
        score = linear ? sum_lanes(score) * FAINT * expf(-slope(h) * (n - 1 - s)) : sum_lanes(score) - slope(h) * (n - 1 - s);
        if (lane() == 0) p[s] = score;
        top = fmaxf(top, score);
    }
    __syncthreads();
    if (!linear) {
        for (int s = lane(); s < n; s += 32) sum += expf(p[s] - top);
        sum = sum_lanes(sum);
        for (int s = lane(); s < n; s += 32) p[s] = expf(p[s] - top) / sum;
        __syncthreads();
    }
    for (int s = 0; s < n; s++) UNROLL for (int j = 0; j < HEAD / 32; j++) acc[j] += p[s] * v[note(from + s, h) + j * 32 + lane()];
    UNROLL for (int j = 0; j < HEAD / 32; j++) o[(t * HEADS + h) * HEAD + j * 32 + lane()] = acc[j];
}
// P becomes the gradient of the scores in `S`.
__global__ void attend_back_q(float *dq, float *S, const float *P, const float *dO, const float *k, const float *v, const int *first, bool linear) {
    const int id = blockIdx.x * 8 + warp(), h = id % HEADS, t = id / HEADS, from = first[t], n = t - from + 1;
    float d[HEAD / 32], acc[HEAD / 32] = {}, mean = 0;
    UNROLL for (int j = 0; j < HEAD / 32; j++) d[j] = dO[(t * HEADS + h) * HEAD + j * 32 + lane()];
    const float *p = P + size_t(id) * LONGEST;
    float *g = S + size_t(id) * LONGEST;
    for (int s = 0; s < n; s++) {
        float e = 0;
        UNROLL for (int j = 0; j < HEAD / 32; j++) e += d[j] * v[note(from + s, h) + j * 32 + lane()];
        e = sum_lanes(e);
        if (lane() == 0) g[s] = e;
        mean += e * p[s];
    }
    __syncthreads();
    for (int s = lane(); s < n; s += 32) g[s] = (linear ? g[s] * FAINT * expf(-slope(h) * (n - 1 - s)) : (g[s] - mean) * p[s]) / sqrtf(HEAD);
    __syncthreads();
    for (int s = 0; s < n; s++) UNROLL for (int j = 0; j < HEAD / 32; j++) acc[j] += g[s] * k[note(from + s, h) + j * 32 + lane()];
    UNROLL for (int j = 0; j < HEAD / 32; j++) dq[(t * HEADS + h) * HEAD + j * 32 + lane()] = acc[j];
}
__global__ void attend_back_kv(float *dk, float *dv, const float *S, const float *P, const float *dO, const float *q, const int *first) {
    const int id = blockIdx.x * 8 + warp(), s = id / KVH, from = first[s];      // a warp per word and key
    float a[HEAD / 32] = {}, b[HEAD / 32] = {};
    for (int h = id % KVH * ASKERS, last = h + ASKERS; h < last; h++) for (int t = s; t < N && first[t] == from; t++) {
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
__global__ void judge(const float *x, uint16_t *slope, int cols, const int *want, const float *weight, float *loss, int *guess, float *sure, const float *odds, float mix, float tv, bool hard) {
    __shared__ float tops[8], sums[8]; __shared__ int at[8];
    x += size_t(blockIdx.x) * cols;
    if (slope) slope += size_t(blockIdx.x) * cols;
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
    if (!slope) return;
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
        slope[i] = bf16(how * ((1 - tv) * (q - (1 - mix) * (i == w) - (mix > 0 ? mix * odds[i] : 0)) + away));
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
// Pulls a, the state from which guess i starts, towards what it will be once the model has read i more words.
__global__ void foresee(float *da, const float *a, const float *later, const int *first, const float *weight, int i, float how) {
    const int t = blockIdx.x * 8 + warp();
    if (t + i >= N || first[t + i] != first[t] || weight[t] == 0) return;
    float d[DIM / 32], size = 0;
    UNROLL for (int j = 0; j < DIM / 32; j++) { const float v = later[(t + i) * DIM + j * 32 + lane()]; d[j] = a[t * DIM + j * 32 + lane()] - v; size += v * v; }
    const float f = 2 * how * weight[t] / (sum_lanes(size) + 1e-3f);
    UNROLL for (int j = 0; j < DIM / 32; j++) da[t * DIM + j * 32 + lane()] += f * d[j];
}
__global__ void blend(float *y, const float *a, const float *b, const float *c, float fa, float fb, float fc, size_t n) { EACH(n) y[i] = fa * a[i] + fb * b[i] + fc * c[i]; }
__global__ void bracket(float *y, const float *g, int k, int many, float a, float b, float c) { EACH(size_t(k) * k * many) y[i] = c * y[i] + b * g[i] + (i % (size_t(k) * k) % (k + 1) == 0 ? a : 0); }      // y holds g g
__global__ void to_unit(float *y, const float *x, const float *square, size_t n) { const float f = 1 / (sqrtf(*square) + 1e-12f); EACH(n) y[i] = f * x[i]; }
__global__ void gather(float *m, float *g, size_t n, float shrink) { EACH(n) { m[i] = 0.95f * m[i] + shrink * g[i]; g[i] = 0; } }
__global__ void walk(float *x, const float *y, size_t n, float rate, float size, float decay) { EACH(n) x[i] -= rate * (size * y[i] + decay * x[i]); }
// The words of a block look at each other: a warp per head, a block per token. All arrays are [word][token][DIM].
#define PLACE(i) ((size_t(i) * N + blockIdx.x) * DIM + warp() * HEAD + c * 32 + lane())
__global__ void mingle(float *o, const float *q, const float *k, const float *v) {
    float ks[WORDS][HEAD / 32], vs[WORDS][HEAD / 32];
    UNROLL for (int j = 0; j < WORDS; j++) UNROLL for (int c = 0; c < HEAD / 32; c++) { ks[j][c] = k[PLACE(j)]; vs[j][c] = v[PLACE(j)]; }
    UNROLL for (int i = 0; i < WORDS; i++) {
        float p[WORDS], top = -1e30f, sum = 0;
        UNROLL for (int j = 0; j < WORDS; j++) { p[j] = 0; UNROLL for (int c = 0; c < HEAD / 32; c++) p[j] += q[PLACE(i)] * ks[j][c]; p[j] = sum_lanes(p[j]) / sqrtf(HEAD); top = fmaxf(top, p[j]); }
        UNROLL for (int j = 0; j < WORDS; j++) { p[j] = expf(p[j] - top); sum += p[j]; }
        UNROLL for (int c = 0; c < HEAD / 32; c++) { float a = 0; UNROLL for (int j = 0; j < WORDS; j++) a += p[j] / sum * vs[j][c]; o[PLACE(i)] = a; }
    }
}
__global__ void mingle_back(float *dq, float *dk, float *dv, const float *dO, const float *q, const float *k, const float *v) {
    float ks[WORDS][HEAD / 32], vs[WORDS][HEAD / 32], gk[WORDS][HEAD / 32] = {}, gv[WORDS][HEAD / 32] = {};
    UNROLL for (int j = 0; j < WORDS; j++) UNROLL for (int c = 0; c < HEAD / 32; c++) { ks[j][c] = k[PLACE(j)]; vs[j][c] = v[PLACE(j)]; }
    UNROLL for (int i = 0; i < WORDS; i++) {
        float p[WORDS], e[WORDS], x[HEAD / 32], d[HEAD / 32], a[HEAD / 32] = {}, top = -1e30f, sum = 0, mean = 0;
        UNROLL for (int c = 0; c < HEAD / 32; c++) { x[c] = q[PLACE(i)]; d[c] = dO[PLACE(i)]; }
        UNROLL for (int j = 0; j < WORDS; j++) {
            p[j] = e[j] = 0;
            UNROLL for (int c = 0; c < HEAD / 32; c++) { p[j] += x[c] * ks[j][c]; e[j] += d[c] * vs[j][c]; }
            p[j] = sum_lanes(p[j]) / sqrtf(HEAD); e[j] = sum_lanes(e[j]); top = fmaxf(top, p[j]);
        }
        UNROLL for (int j = 0; j < WORDS; j++) { p[j] = expf(p[j] - top); sum += p[j]; }
        UNROLL for (int j = 0; j < WORDS; j++) { p[j] /= sum; mean += p[j] * e[j]; }
        UNROLL for (int j = 0; j < WORDS; j++) {
            const float g = p[j] * (e[j] - mean) / sqrtf(HEAD);
            UNROLL for (int c = 0; c < HEAD / 32; c++) { a[c] += g * ks[j][c]; gk[j][c] += g * x[c]; gv[j][c] += p[j] * d[c]; }
        }
        UNROLL for (int c = 0; c < HEAD / 32; c++) dq[PLACE(i)] = a[c];
    }
    UNROLL for (int j = 0; j < WORDS; j++) UNROLL for (int c = 0; c < HEAD / 32; c++) { dk[PLACE(j)] = gk[j][c]; dv[PLACE(j)] = gv[j][c]; }
}
// For Mask-Predict: which words are known, 0 to WORDS - 1 of them, all numbers equally likely.
__global__ void unveil(int *to, const int *truth, uint32_t seed, int j) {
    EACH(N) {
        auto toss = [&](uint32_t k) { uint32_t v = (uint32_t(i) * 64 + k) * 2654435761u + seed; v ^= v >> 15; v *= 0x2c1b3c6du; v ^= v >> 12; v *= 0x297a2d39u; v ^= v >> 15; return v * 0x1p-32f; };
        int before = 0;
        for (int o = 0; o < WORDS; o++) before += toss(o + 1) < toss(j + 1) || (toss(o + 1) == toss(j + 1) && o < j);
        to[i] = before < int(toss(0) * WORDS) ? truth[i] : -1;
    }
}
__global__ void only_unknown(float *to, const float *weight, const int *seen, float more) { EACH(N) to[i] = seen[i] >= 0 ? 0 : weight[i] * more; }
__global__ void stay(int *guess, float *sure, const int *seen, const float *before) { EACH(N) if (seen[i] >= 0) { guess[i] = seen[i]; sure[i] = before[i]; } }
// Which words of the block are known. In training, each text position gets its own share. From the second look on: what the network is sure of.
__global__ void uncover(int *to, const int *truth, const int *guess, const float *sure, float enough, uint32_t seed, int j, int in_order) {      // in_order: the first so many words are known, however sure
    EACH(N) {
        if (guess) { to[i] = (in_order ? j < in_order : sure[i] > enough) ? guess[i] : -1; continue; }
        if (!truth) { to[i] = -1; continue; }
        auto toss = [&](uint32_t k) { uint32_t v = (uint32_t(i) * 64 + k) * 2654435761u + seed; v ^= v >> 15; v *= 0x2c1b3c6du; v ^= v >> 12; v *= 0x297a2d39u; v ^= v >> 15; return v * 0x1p-32f; };
        to[i] = toss(j + 1) < toss(0) ? truth[i] : -1;
    }
}
// NorMuon: divides each row by its usual size, so that no neuron learns much faster than the others.
__global__ void even_rows(float *y, float *usual, int cols) {
    __shared__ float sums[8];
    y += size_t(blockIdx.x) * cols;
    float sum = 0;
    for (int i = threadIdx.x; i < cols; i += 256) sum += y[i] * y[i];
    sum = sum_lanes(sum);
    if (lane() == 0) sums[warp()] = sum;
    __syncthreads();
    sum = 0;
    for (int j = 0; j < 8; j++) sum += sums[j];
    const float now = 0.95f * usual[blockIdx.x] + 0.05f * sum / cols, inv = 1 / (sqrtf(now) + 1e-8f);
    __syncthreads();
    if (threadIdx.x == 0) usual[blockIdx.x] = now;
    for (int i = threadIdx.x; i < cols; i += 256) y[i] *= inv;
}
// SAMuon-lite: y = M x, x = M' y, and y -= f u v'
__global__ void times(float *y, const float *M, const float *x, int cols) {
    __shared__ float sums[8];
    float sum = 0;
    for (int i = threadIdx.x; i < cols; i += 256) sum += M[size_t(blockIdx.x) * cols + i] * x[i];
    sum = sum_lanes(sum);
    if (lane() == 0) sums[warp()] = sum;
    __syncthreads();
    if (threadIdx.x == 0) { for (int j = 1; j < 8; j++) sum += sums[j]; y[blockIdx.x] = sum; }
}
__global__ void times_turned(float *x, const float *M, const float *y, int rows, int cols) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= cols) return;
    float sum = 0;
    for (int r = 0; r < rows; r++) sum += M[size_t(r) * cols + c] * y[r];
    x[c] = sum;
}
__global__ void take_away(float *y, const float *u, const float *v, int cols, size_t n, float f) { EACH(n) y[i] -= f * u[i / cols] * v[i % cols]; }
__global__ void resize(float *x, size_t n, float f) { EACH(n) x[i] *= f; }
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
static int now = 0;                  // counts the changes of the weights
struct Weights {
    std::string name; int rows, cols; float *x, *g, *m, *v;
    uint16_t *half = nullptr; int made = -1;             // the weights in 16 bits, made once per step
    size_t size() const { return size_t(rows) * cols; }
    const uint16_t *thin();
};
static uint16_t *t1, *t2, *t3;       // scratch
// --profile 1: how long each kernel takes. Waits for the card before every launch, so the total is a little too long.
static bool profile = false;
static std::map<std::string, std::pair<double, int>> laps;
static void lap(const char *name) {
    if (!profile) return;
    static std::string running = "start";
    static auto since = std::chrono::steady_clock::now();
    check(cudaDeviceSynchronize());
    const auto now = std::chrono::steady_clock::now();
    auto &x = laps[running]; x.first += std::chrono::duration<double>(now - since).count(); x.second++;
    running = name; since = now;
}
static void tell_laps(int steps) {
    std::vector<std::pair<double, std::string>> order; double all = 0;
    for (auto &[name, x] : laps) { order.push_back({x.first, name}); all += x.first; }
    std::sort(order.rbegin(), order.rend());
    printf("%.2f ms per step\n", 1e3 * all / steps);
    for (auto &[t, name] : order) printf("%6.2f ms %5.1f%%  %4d x  %s\n", 1e3 * t / steps, 100 * t / all, laps[name].second / steps, name.c_str());
}
#define RUN(kernel, blocks, threads) kernel<<<(lap(#kernel), (unsigned)(blocks)), threads>>>
static size_t blocks_for(size_t n, int threads = 256) { return std::min<size_t>((n + threads - 1) / threads, 46 * 16); }
// C = A B^T, for A of m x k and B of n x k numbers. TURN: that matrix lies in memory as k x m or k x n.
template <bool TURN_A = false, bool TURN_B = false> static void mul(float *C, const uint16_t *A, const uint16_t *B, int m, int n, int k, bool add, int many = 1) {
    if (profile) { static char name[4096][48]; static int at = 0; char *x = name[at++ % 4096]; snprintf(x, 48, "product %d x %d x %d", m, n, k); lap(x); }
    if (many > 1) product<TURN_A, TURN_B, true><<<dim3(n / 128, m / 128, many), 512>>>(C, A, B, m, n, k, add);
    else product<TURN_A, TURN_B, false><<<dim3(n / 128, m / 128), 512>>>(C, A, B, m, n, k, add);
}
static void narrower(uint16_t *to, const float *from, size_t n) { RUN(narrow, blocks_for(n), 256)(to, from, n); }
const uint16_t *Weights::thin() {
    if (!half) half = room<uint16_t>(size());
    if (made != now) { narrower(half, x, size()); made = now; }
    return half;
}
// y = x W^T for N rows
static void ahead(float *y, const float *x, Weights &w, bool add = false) {
    narrower(t1, x, size_t(N) * w.cols);
    mul(y, t1, w.thin(), N, w.rows, w.cols, add);
}
static void back_thin(float *dx, const uint16_t *dy, const float *x, Weights &w) {       // adds to dx and to w.g
    mul<false, true>(dx, dy, w.thin(), N, w.cols, w.rows, true);
    narrower(t2, x, size_t(N) * w.cols);
    mul<true, true>(w.g, dy, t2, w.rows, w.cols, N, true);
}
static void back(float *dx, const float *dy, const float *x, Weights &w) { narrower(t1, dy, size_t(N) * w.rows); back_thin(dx, t1, x, w); }
// Muon: the step is the nearest matrix to the momentum that stretches all directions equally, so that rare directions
// learn as fast as common ones. A few rounds of Y = 3.44 Y - 4.78 Y Y'Y + 2.03 Y (Y'Y)^2 get there.
// NorMuon (arXiv 2510.05491) then evens out the rows. SAMuon-lite (arXiv 2608.25990) takes a smaller step in the strongest
// direction of the momentum, 1/lead of the others, because that one learns fast anyway.
static float *turn0, *turn1, *turn_g, *turn_n, *turn_u;
static float length(const float *x, size_t n) {
    check(cudaMemsetAsync(turn_n, 0, 4)); RUN(squares, blocks_for(n), 256)(x, n, turn_n);
    float v; check(cudaMemcpy(&v, turn_n, 4, cudaMemcpyDeviceToHost));
    return sqrtf(v);
}
static void muon_step(Weights &w, float *y, float rate, float decay, int kind, float lead) {
    const size_t n = w.size();
    const int r = w.rows, c = w.cols;
    float size = 0.2f * sqrtf(float(std::max(r, c)));           // so that the numbers of a step are 0.2 on average, about as with Adam
    if (kind == 2) { RUN(even_rows, r, 256)(y, w.v, c); size = 0.2f * sqrtf(float(n)) / (length(y, n) + 1e-12f); }
    if (kind == 3 && length(w.m, n) > 0) {
        float *v = w.v;             // the strongest direction, from the step before
        if (length(v, c) == 0) { std::vector<float> x(c); std::mt19937 dice(1); std::normal_distribution<float> bell(0, 1); for (float &a : x) a = bell(dice); check(cudaMemcpy(v, x.data(), c * 4, cudaMemcpyHostToDevice)); }
        for (int k = 0; k < 3; k++) {
            RUN(times, r, 256)(turn_u, w.m, v, c); RUN(resize, blocks_for(r), 256)(turn_u, r, 1 / (length(turn_u, r) + 1e-30f));
            RUN(times_turned, (c + 255) / 256, 256)(v, w.m, turn_u, r, c); RUN(resize, blocks_for(c), 256)(v, c, 1 / (length(v, c) + 1e-30f));
        }
        RUN(take_away, blocks_for(n), 256)(y, turn_u, v, c, n, 1 - 1 / lead);
    }
    RUN(walk, blocks_for(n), 256)(w.x, y, n, rate, size, decay);
}
static void muon(const std::vector<Weights *> &group, float rate, float decay, float shrink, int kind, float lead) {
    const int r = group[0]->rows, c = group[0]->cols, k = std::min(r, c), many = int(group.size());
    const size_t n = group[0]->size(), all = n * many, small = size_t(k) * k * many;
    check(cudaMemsetAsync(turn_n + 1, 0, many * 4));
    for (int j = 0; j < many; j++) {
        RUN(gather, blocks_for(n), 256)(group[j]->m, group[j]->g, n, shrink);
        RUN(squares, blocks_for(n), 256)(group[j]->m, n, turn_n + 1 + j);
        RUN(to_unit, blocks_for(n), 256)(turn0 + n * j, group[j]->m, turn_n + 1 + j, n);
    }
    for (int round = 0; round < 5; round++) {
        // y becomes (a + b G + c G G) y with G = y y^T, or the same from the other side for tall matrices. The bracket is a small
        // square matrix, so only two products per round have the size of y.
        narrower(t1, turn0, all);
        if (r <= c) mul(turn_g, t1, t1, k, k, c, false, many); else mul<true, true>(turn_g, t1, t1, k, k, r, false, many);
        narrower(t2, turn_g, small); mul(turn1, t2, t2, k, k, k, false, many);
        RUN(bracket, blocks_for(small), 256)(turn1, turn_g, k, many, 3.4445f, -4.7750f, 2.0315f);
        narrower(t2, turn1, small);
        if (r <= c) mul<false, true>(turn0, t2, t1, r, c, r, false, many); else mul(turn0, t1, t2, r, c, c, false, many);
    }
    for (int j = 0; j < many; j++) muon_step(*group[j], turn0 + n * j, rate, decay, kind, lead);
}

struct Text { const signed char *states; int n, prompt; const int *ids; bool packed; int id = -1; };        // packed: two numbers in a byte, see fill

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
    const bool untied = number("--untied", 0), linear = number("--linear", 0), cosine = number("--cosine", 0);
    const float ahead_loss = float(number("--foresee", 0)), elsewhere = float(number("--elsewhere", 1)), muon_rate = float(number("--muon_rate", 1));
    const double steps = number("--steps", 1e9);
    profile = number("--profile", 0);
    const int use_muon = int(number("--muon", 0));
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
    // Several sets of texts, with commas between them. All texts that test the drafter come from set number --testing, so that
    // results can be compared. The states stay on the disk, and Windows keeps in memory what fits.
    std::vector<Text> texts, held[3], final_texts[3];      // [0: answers to my questions, 1: to questions that the model invented, 2: the exam]
    // --exam: answers to real people's questions. No text of that set is ever learned from. A set called -NAME only lends test texts.
    std::vector<std::vector<char>> all_tokens;
    size_t total = 0;
    const size_t testing = size_t(number("--testing", 3));      // the first few sets lend texts for testing
    const std::string sets = data + (opt.count("--exam") ? ",!" + opt["--exam"] : "");
    for (size_t from = 0, set = 0; from < sets.size(); set++) {
        const size_t to = std::min(sets.find(',', from), sets.size());
        size_t count = 0;
        const char mark = sets[from];
        if (mark == '-' || mark == '!') from++;
        const std::string name = sets.substr(from, to - from);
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
            const size_t which = mark == '!' ? count++ % 2 * 25 : set < testing ? count++ % 50 : 1;        // held decides when to stop, final_texts only gives the result
            // A long text is cut into windows. Each starts with 128 tokens of the one before, to look back on.
            for (int skip = 0; skip == 0 || skip + 128 < t.n; skip += LONGEST - 128) {
                const int n = std::min<int>(t.n - skip, LONGEST), prompt = std::max(t.prompt - skip, skip ? 128 : 0);
                if (n - prompt < 8) continue;
                if (mark == '-' && which != 0 && which != 25) continue;
                const int kind = mark == '!' ? 2 : set > 0;
                (which == 0 ? held[kind] : which == 25 ? final_texts[kind] : texts).push_back({t.states + skip * per_token, n, prompt, t.ids + skip, packed});
                total += n;
            }
        }
    }
    if (opt.count("--most") && texts.size() > number("--most", 0)) texts.resize(size_t(number("--most", 0)));
    printf("%zu texts to learn from, %zu + %zu + %zu to decide when to stop, %zu + %zu + %zu for the result, %zu tokens, %d words\n", texts.size(), held[0].size(), held[1].size(), held[2].size(), final_texts[0].size(), final_texts[1].size(), final_texts[2].size(), total, words);
    std::vector<std::vector<uint8_t>> starts(texts.size());      // where passes began when the network last read this text
    for (size_t i = 0; i < texts.size(); i++) texts[i].id = int(i);

    const uint32_t seed = uint32_t(number("--seed", 1));       // another one gives other starting numbers, another order and other gaps
    std::mt19937 dice(seed);
    std::vector<Weights> all;
    all.reserve(400);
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
    const int latent = int(number("--latent", 0)), seen_by = latent ? latent : int(DIM);      // what K and X read
    const bool shared = latent && number("--shared", 0);
    const float unit_in = 1 / sqrtf(float(seen_by));
    Weights &Q = weights("Q", SPAN, DIM, unit), &K = weights("K", NOTE, seen_by, unit_in), &X = weights("X", NOTE, seen_by, unit_in), &O = weights("O", DIM, SPAN, 0), &P = weights("P", WORDS, DIM, unit);
    struct Layer { Weights *C[WORDS], *D[WORDS], *Q[WORDS], *O[WORDS], *K, *X, *R, *QM, *KM, *XM, *OM; float *k, *v, *dk, *dv, *c, *dc, *q2, *k2, *v2, *o2; };
    auto same = [&](Weights **to, Weights *w) { for (int i = 0; i < WORDS; i++) to[i] = w; };
    std::vector<Layer> net(layers);
    Weights *step[WORDS]; same(step, &A);
    same(net[0].C, &C); same(net[0].D, &D); same(net[0].Q, &Q); same(net[0].O, &O); net[0].K = &K; net[0].X = &X;
    for (int l = 1; l < layers; l++) {
        auto of = [&](const char *name, int rows, int cols, float size) { return &weights((name + std::to_string(l)).c_str(), rows, cols, size); };
        Layer &y = net[l];
        same(y.C, of("C", FF, DIM, unit)); same(y.D, of("D", DIM, FF, 0)); same(y.Q, of("Q", SPAN, DIM, unit)); y.K = of("K", NOTE, seen_by, unit_in); y.X = of("X", NOTE, seen_by, unit_in); same(y.O, of("O", DIM, SPAN, 0));
    }
    for (int l = 0; latent && l < layers; l++) net[l].R = shared && l ? net[0].R : &weights(("R" + std::to_string(l)).c_str(), latent, DIM, unit);
    Weights *M1 = block == 3 ? &weights("M1", padded, DIM, unit) : nullptr, *M2 = block == 3 ? &weights("M2", padded, DIM, 0) : nullptr;
    for (int i = 1; untied && i < WORDS; i++) {
        auto of = [&](const char *name, int l, int rows, int cols, float size) { return &weights((name + std::to_string(l) + "_" + std::to_string(i)).c_str(), rows, cols, size); };
        if (i > 1) step[i] = of("A", 0, DIM, DIM, unit);
        for (int l = 0; l < layers; l++) { net[l].C[i] = of("C", l, FF, DIM, unit); net[l].D[i] = of("D", l, DIM, FF, 0); net[l].Q[i] = of("Q", l, DIM, DIM, unit); net[l].O[i] = of("O", l, DIM, DIM, 0); }
    }
    const bool among = number("--among", 0) && block, all_unknown = number("--unknown", 0);
    if (int(SPAN) != int(DIM) && (among || untied)) { fprintf(stderr, "a wider attention does not go with --among or --untied\n"); return 1; }
    if (latent % 128 || (latent && block == 4)) { fprintf(stderr, "a latent has 128 numbers, or a multiple, and not with --block 4\n"); return 1; }
    for (int l = 0; among && l < layers; l++) {
        auto of = [&](const char *name, float size) { return &weights((name + std::to_string(l)).c_str(), DIM, DIM, size); };
        net[l].QM = of("QM", unit); net[l].KM = of("KM", unit); net[l].XM = of("XM", unit); net[l].OM = of("OM", 0);
    }
    const int looks = int(number("--looks", 3));
    const float enough = float(number("--enough", 0.5));
    const bool in_order = number("--in_order", 0);      // each round reveals one more word, from left to right
    Weights *B[2 * WORDS] = {};         // [j - i + WORDS]
    if (block == 4) for (int o = 1; o < 2 * WORDS; o++) if ((o == WORDS) == among) B[o] = &weights(("B" + std::to_string(o)).c_str(), DIM, DIM, unit * 0.3f);
    Weights *F[WORDS] = {};             // F[i] leads to guess i
    const bool aux = number("--aux", 0) && !block;
    for (int i = 1; aux && i < WORDS; i++) F[i] = i == 1 || untied ? &weights(("F" + std::to_string(i)).c_str(), DIM, FF, 0) : F[1];
    std::map<std::pair<int, int>, std::vector<Weights *>> groups;        // for Muon: the matrices of each shape, without the word tables
    size_t numbers = 0, largest = size_t(DIM) * DIM;
    for (Weights &w : all) { numbers += w.size(); if (w.rows % 128 == 0 && w.cols % 128 == 0 && w.rows != padded) groups[{w.rows, w.cols}].push_back(&w); }
    for (auto &[shape, g] : groups) largest = std::max(largest, g.size() * g[0]->size());
    printf("%.1f million numbers, %.1f of them for words\n", numbers / 1e6, 2e-6 * padded * DIM * (block == 3 ? 2 : 1));
    if (use_muon) { turn0 = room<float>(largest); turn1 = room<float>(largest); turn_g = room<float>(largest); turn_n = room<float>(1 + all.size()); turn_u = room<float>(std::max<int>(FF, IN)); }

    t1 = room<uint16_t>(size_t(std::max<int>(N, FF)) * padded); t2 = room<uint16_t>(size_t(std::max<int>(padded, IN)) * std::max<int>(N, FF));
    uint16_t *h = room<uint16_t>(size_t(N) * IN), *slopes = room<uint16_t>(size_t(N) * padded);
    signed char *h8 = room<signed char>(size_t(N) * IN);
    auto wide = [&](int cols = DIM) { return room<float>(size_t(N) * cols); };
    struct Inner { float *n1, *s1, *q, *o, *P, *n2, *s2, *u, *m, *ms; };
    struct Step { std::vector<Inner> in; float *a, *z, *n3, *s3, *e; } s[WORDS];
    for (Step &x : s) {
        for (int l = 0; l < layers; l++) x.in.push_back({wide(), wide(1), wide(SPAN), wide(SPAN), room<float>(size_t(N) * HEADS * LONGEST), wide(), wide(1), wide(FF), among ? wide() : nullptr, among ? wide(1) : nullptr});
        x.a = wide(); x.z = wide(); x.n3 = wide(); x.s3 = wide(1); x.e = wide();
    }
    for (Layer &y : net) for (float **p : {&y.k, &y.v, &y.dk, &y.dv}) *p = wide(NOTE);
    for (int l = 0; latent && l < layers; l++) { net[l].c = shared && l ? net[0].c : wide(latent); net[l].dc = shared && l ? net[0].dc : wide(latent); }
    if (among) for (Layer &y : net) for (float **p : {&y.q2, &y.k2, &y.v2, &y.o2}) *p = wide(WORDS * DIM);
    float *dO2 = nullptr, *dq2 = nullptr, *dk2 = nullptr, *dv2 = nullptr, *dzs[WORDS] = {}, *weigh = wide(1), *was_sure = wide(WORDS);
    if (among) { for (float **p : {&dO2, &dq2, &dk2, &dv2}) *p = wide(WORDS * DIM); for (float *&d : dzs) d = wide(); }
    float *scores = wide(padded), *dz = wide(), *dn = wide(), *db = wide(), *da = wide(), *du = wide(FF), *dO = wide(SPAN), *dq = wide(SPAN), *dnotes = wide(), *S = room<float>(size_t(N) * HEADS * LONGEST);
    uint16_t *head = room<uint16_t>(size_t(padded) * 3072), *last = room<uint16_t>(size_t(N) * 3072);
    { float *f = room<float>(size_t(padded) * 3072); check(cudaMemcpy(f, H0, size_t(padded) * 3072 * 4, cudaMemcpyHostToDevice)); narrower(head, f, size_t(padded) * 3072); check(cudaDeviceSynchronize()); check(cudaFree(f)); }
    float *odds = room<float>(size_t(N + WORDS + 1) * padded);
    float *loss = wide(1), *sure = room<float>(size_t(N) * WORDS), *norm2 = room<float>(1);
    int *guess = room<int>(size_t(N) * WORDS), *first = room<int>(N), *word[WORDS + 1];
    float *weight[WORDS];
    for (int *&w : word) w = room<int>(N);
    for (float *&w : weight) w = wide(1);
    const size_t wideN = size_t(N) * DIM;
    auto zero = [](float *p, size_t n) { check(cudaMemsetAsync(p, 0, n * 4)); };
    auto copy = [](float *to, const float *from, size_t n) { check(cudaMemcpyAsync(to, from, n * 4, cudaMemcpyDeviceToDevice)); };
#define ALL(kernel, n) RUN(kernel, blocks_for(n), 256)
#define ROWS(kernel) RUN(kernel, N / 8, 256)

    // A batch: whole texts, one after the other.
    struct Batch { signed char *h; int *first, *word[WORDS + 1]; float *weight[WORDS]; double sum[WORDS]; int used; std::vector<std::pair<int, int>> from; };     // from: which text, and where it starts
    auto new_batch = [&] {
        Batch b;
        check(cudaMallocHost(&b.h, size_t(N) * IN)); check(cudaMallocHost(&b.first, N * 4));
        for (int *&w : b.word) check(cudaMallocHost(&w, N * 4));
        for (float *&w : b.weight) check(cudaMallocHost(&w, N * 4));
        return b;
    };
    float share[WORDS];                  // how much each word counts
    const float position_decay = float(number("--position_decay", .8));
    for (int w = 0; w < WORDS; w++) share[w] = powf(position_decay, float(w));
    // Optional inference-policy evaluation. Each position predicts from its own earlier guesses.
    bool rollout = false;
    std::vector<int> token(N), next_token(N), eligible(N);
    auto fill = [&](Batch &b, const std::vector<Text> &from, size_t &next) {
        int n = 0;
        b.from.clear();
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
            b.from.push_back({t.id, n});
            const bool known_starts = elsewhere != 1 && t.id >= 0 && !starts[t.id].empty();
            for (int i = 0; i < take; i++) {
                b.first[n + i] = n;
                if (rollout) {
                    token[n + i] = t.ids[i];
                    next_token[n + i] = t.ids[i + 1];
                    eligible[n + i] = i >= t.prompt - 1;
                }
                const float counts = !known_starts || starts[t.id][i] ? 1 : elsewhere;
                for (int w = 0; w <= WORDS; w++) {
                    b.word[w][n + i] = i + 1 + w <= t.n ? row[t.ids[i + 1 + w]] : -1;
                    if (w) { const float x = i >= t.prompt - 1 && b.word[w][n + i] >= 0 ? counts : 0; b.weight[w - 1][n + i] = x; b.sum[w - 1] += x; }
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
        ALL(widen_states, size_t(N) * IN)(h, h8, size_t(N) * IN);
        mul(s[0].a, h, V.thin(), N, DIM, IN, false);
        const float leave = learn ? dropped : 0, leave_in = learn ? dropped_in : 0, teach = learn ? mix : 0;
        if (leave_in) ALL(drop, wideN)(s[0].a, wideN, leave_in, seed);
        if (teach || (tv && learn && sharp)) { ALL(first_state, size_t(N) * 3072)(last, h); mul(odds, last, head, N, padded, 3072, false); RUN(soften, N, 256)(odds, padded, sharp ? sharp : 1); }
        if (learn) { for (Layer &y : net) { zero(y.dk, size_t(N) * NOTE); zero(y.dv, size_t(N) * NOTE); } zero(dnotes, wideN); }
        double before[WORDS] = {};
        static float *plain = nullptr, *plain_size = nullptr;
        if (block == 4 && !plain) { plain = wide(); plain_size = wide(1); }
        if (losses) for (int i = 0; i < WORDS; i++) before[i] = losses[i];
        static float *dn3[WORDS] = {};        // gradients of norm(z)
        if (!dn3[0]) for (float *&d : dn3) d = wide();
        static float *du3[WORDS] = {};        // what guess i + 1 wants of the hidden layer of guess i
        if (aux && !du3[0]) for (float *&d : du3) d = wide(FF);
        if (aux && learn) for (float *d : du3) zero(d, size_t(N) * FF);
        static float *of_word[WORDS] = {}; static int *seen[WORDS] = {};       // for the diffusion model: the known words
        if (block == 4 && !seen[0]) for (int j = 0; j < WORDS; j++) { of_word[j] = wide(); seen[j] = room<int>(N); }
        for (int look = 0; look < (block == 4 && !learn ? looks : 1); look++) {
        if (among && look) copy(was_sure, sure, size_t(N) * WORDS);
        if (block == 4) for (int j = 0; j < WORDS; j++) {
            if (among && learn && !all_unknown) RUN(unveil, blocks_for(N), 256)(seen[j], word[j + 1], seed * 31, j);
            else RUN(uncover, blocks_for(N), 256)(seen[j], learn && !all_unknown ? word[j + 1] : nullptr, look ? guess + j * N : nullptr, sure + j * N, enough, seed * 31, j, in_order ? look : 0);
            zero(of_word[j], wideN); ALL(look_up, wideN)(of_word[j], E.x, seen[j]);
        }
        if (look && losses && !among) for (int i = 0; i < WORDS; i++) losses[i] = before[i];         // only the last look counts, or with --among the first, when all words are unknown
        auto start = [&](int i) {
            Step &x = s[i];
            if (i && !block) ahead(x.a, s[i - 1].n3, *step[i]);
            if (i && aux) ahead(x.a, s[i - 1].in[layers - 1].u, *F[i], true);
            if (block && i) { copy(x.a, s[0].a, wideN); ALL(add_row, wideN)(x.a, P.x + i * DIM); }
            else ALL(look_up, wideN)(x.a, E.x, rollout && i ? guess + (i - 1) * N : word[i]);
            copy(x.z, x.a, wideN);
            if (block == 4) {
                if (i == 0) ALL(add_row, wideN)(x.z, P.x);
                if (among && (learn || look)) ahead(x.z, of_word[i], *B[WORDS], true);
                for (int j = 0; !among && j < WORDS; j++) if (j != i && (learn || look)) ahead(x.z, of_word[j], *B[j - i + WORDS], true);
            }
        };
        auto remember = [&](int i, int l) {
            Step &x = s[i]; Layer &w = net[l]; Inner &y = x.in[l];
                if (attention) {
                    ROWS(norm)(y.n1, y.s1, x.z);
                    ahead(y.q, y.n1, *w.Q[i]);
                    // As in DFlash, the notes of every layer come straight from the model's states, so a prompt's can be made at once.
                    if (i == 0 && block != 4) {
                        if (latent && !(shared && l)) ahead(w.c, x.in[0].n1, *w.R);
                        const float *from = latent ? w.c : x.in[0].n1;
                        ahead(w.k, from, *w.K); ahead(w.v, from, *w.X);
                    }
                    if (i == 0 && block == 4) { if (l == 0) ROWS(norm)(plain, plain_size, x.a); ahead(w.k, plain, *w.K); ahead(w.v, plain, *w.X); }
                    RUN(attend, N * HEADS / 8, 256)(y.o, y.P, y.q, w.k, w.v, first, linear);
                    ahead(x.z, y.o, *w.O[i], true);
                }
        };
        auto talk = [&](int l) {
            Layer &w = net[l];
            for (int i = 0; i < WORDS; i++) { Inner &y = s[i].in[l]; ROWS(norm)(y.m, y.ms, s[i].z); ahead(w.q2 + i * wideN, y.m, *w.QM); ahead(w.k2 + i * wideN, y.m, *w.KM); ahead(w.v2 + i * wideN, y.m, *w.XM); }
            RUN(mingle, N, 256)(w.o2, w.q2, w.k2, w.v2);
            for (int i = 0; i < WORDS; i++) ahead(s[i].z, w.o2 + i * wideN, *w.OM, true);
        };
        auto think = [&](int i, int l) {
            Step &x = s[i]; Layer &w = net[l]; Inner &y = x.in[l];
                ROWS(norm)(y.n2, y.s2, x.z);
                ahead(y.u, y.n2, *w.C[i]);
                ALL(relu2, size_t(N) * FF)(y.u, size_t(N) * FF);
                if (leave) ALL(drop, size_t(N) * FF)(y.u, size_t(N) * FF, leave, seed + 1 + i + 1000 * l);
                ahead(x.z, y.u, *w.D[i], true);
        };
        auto finish = [&](int i) {
            Step &x = s[i];
            if (block == 2 && i) { zero(x.e, wideN); ALL(look_up, wideN)(x.e, E.x, word[i]); ahead(x.z, x.e, A, true); }
            ROWS(norm)(x.n3, x.s3, x.z);
            ahead(scores, x.n3, U);
            if (block == 3) { zero(x.e, wideN); ALL(look_up, wideN)(x.e, M1->x, word[i]); ahead(scores, x.e, *M2, true); }
            const bool partly = among && block == 4 && learn && !all_unknown;
            if (partly) RUN(only_unknown, blocks_for(N), 256)(weigh, weight[i], seen[i], 2.f * WORDS / (WORDS + 1));
            RUN(judge, N, 256)(scores, learn ? slopes : nullptr, padded, word[i + 1], partly ? weigh : weight[i], loss, guess + i * N, sure + i * N, odds + size_t(i + 1) * padded, teach, learn ? tv : 0, sharp == 0);
            if (among && look) RUN(stay, blocks_for(N), 256)(guess + i * N, sure + i * N, seen[i], was_sure + i * N);
            if (learn) { zero(dn3[i], wideN); back_thin(dn3[i], slopes, x.n3, U); }
            if (learn && block == 3) { zero(db, wideN); back_thin(db, slopes, x.e, *M2); ALL(look_up_back, wideN)(M1->g, db, word[i]); }
            if (losses) {
                check(cudaMemcpy(host.data(), loss, N * 4, cudaMemcpyDeviceToHost));
                if (!(among && look)) for (float l : host) losses[i] += l / share[i];
                if (!learn) { check(cudaMemcpy(&guesses[i * N], guess + i * N, N * 4, cudaMemcpyDeviceToHost)); check(cudaMemcpy(&sures[i * N], sure + i * N, N * 4, cudaMemcpyDeviceToHost)); }
            }
        };
        if (among) {
            for (int i = 0; i < WORDS; i++) start(i);
            for (int l = 0; l < layers; l++) { for (int i = 0; i < WORDS; i++) remember(i, l); talk(l); for (int i = 0; i < WORDS; i++) think(i, l); }
            for (int i = 0; i < WORDS; i++) finish(i);
        }
        else for (int i = 0; i < WORDS; i++) {
            start(i);
            for (int l = 0; l < layers; l++) { remember(i, l); think(i, l); }
            finish(i);
        }
        }
        if (!learn) return;
        auto unfinish = [&](int i) {
            Step &x = s[i];
            zero(dz, wideN); ROWS(norm_back)(dz, dn3[i], x.n3, x.s3);
            if (block == 2 && i) { zero(db, wideN); back(db, dz, x.e, A); ALL(look_up_back, wideN)(E.g, db, word[i]); }
        };
        auto unthink = [&](int i, int l) {         // dz is the gradient of what the layer passes on
            Step &x = s[i]; Layer &w = net[l]; Inner &y = x.in[l];
                zero(du, size_t(N) * FF); back(du, dz, y.u, *w.D[i]);
                if (aux && l == layers - 1) ALL(add, size_t(N) * FF)(du, du3[i], size_t(N) * FF);
                if (leave) ALL(drop, size_t(N) * FF)(du, size_t(N) * FF, leave, seed + 1 + i + 1000 * l);
                ALL(relu2_back, size_t(N) * FF)(du, y.u, size_t(N) * FF, 1 - leave);
                zero(dn, wideN); back(dn, du, y.n2, *w.C[i]);
                ROWS(norm_back)(dz, dn, y.n2, y.s2);
        };
        auto untalk = [&](int l) {
            Layer &w = net[l];
            zero(dO2, WORDS * wideN);
            for (int i = 0; i < WORDS; i++) back(dO2 + i * wideN, dzs[i], w.o2 + i * wideN, *w.OM);
            RUN(mingle_back, N, 256)(dq2, dk2, dv2, dO2, w.q2, w.k2, w.v2);
            for (int i = 0; i < WORDS; i++) {
                Inner &y = s[i].in[l];
                zero(dn, wideN); back(dn, dq2 + i * wideN, y.m, *w.QM); back(dn, dk2 + i * wideN, y.m, *w.KM); back(dn, dv2 + i * wideN, y.m, *w.XM);
                ROWS(norm_back)(dzs[i], dn, y.m, y.ms);
            }
        };
        auto forget = [&](int i, int l) {
            if (!attention) return;
            Step &x = s[i]; Layer &w = net[l]; Inner &y = x.in[l];
                zero(dO, size_t(N) * SPAN); back(dO, dz, y.o, *w.O[i]);
                RUN(attend_back_q, N * HEADS / 8, 256)(dq, S, y.P, dO, w.k, w.v, first, linear);
                RUN(attend_back_kv, N * KVH / 8, 256)(w.dk, w.dv, S, y.P, dO, y.q, first);
                zero(dn, wideN); back(dn, dq, y.n1, *w.Q[i]);
                if (i == 0 && block != 4) {
                    if (latent && !(shared && l < layers - 1)) zero(w.dc, size_t(N) * latent);
                    float *to = latent ? w.dc : dnotes;
                    const float *from = latent ? w.c : x.in[0].n1;
                    back(to, w.dk, from, *w.K); back(to, w.dv, from, *w.X);
                    if (latent && !(shared && l)) back(dnotes, w.dc, x.in[0].n1, *w.R);
                    if (l == 0) ALL(add, wideN)(dn, dnotes, wideN);
                }
                if (i == 0 && block == 4) { back(dnotes, w.dk, plain, *w.K); back(dnotes, w.dv, plain, *w.X); }
                ROWS(norm_back)(dz, dn, y.n1, y.s1);
        };
        auto unstart = [&](int i) {
            Step &x = s[i];
            if (block == 4) {
                if (among) { zero(db, wideN); back(db, dz, of_word[i], *B[WORDS]); ALL(look_up_back, wideN)(E.g, db, seen[i]); }
                else for (int j = 0; j < WORDS; j++) if (j != i) { zero(db, wideN); back(db, dz, of_word[j], *B[j - i + WORDS]); ALL(look_up_back, wideN)(E.g, db, seen[j]); }
                if (i == 0) { RUN(add_row_back, (DIM + 255) / 256, 256)(P.g, dz); ROWS(norm_back)(dz, dnotes, plain, plain_size); }
            }
            if (block) {
                if (i == WORDS - 1) zero(da, wideN);
                if (i) { RUN(add_row_back, (DIM + 255) / 256, 256)(P.g + i * DIM, dz); ALL(add, wideN)(da, dz, wideN); return; }
                ALL(add, wideN)(dz, da, wideN);
            }
            ALL(look_up_back, wideN)(E.g, dz, word[i]);
            if (i) {
                if (ahead_loss) ROWS(foresee)(dz, x.a, s[0].a, first, weight[i], i, ahead_loss);
                back(dn3[i - 1], dz, s[i - 1].n3, *step[i]);
                if (aux) back(du3[i - 1], dz, s[i - 1].in[layers - 1].u, *F[i]);
            }
            else { if (leave_in) ALL(drop, wideN)(dz, wideN, leave_in, seed); narrower(t1, dz, wideN); mul<true, true>(V.g, t1, h, DIM, IN, N, true); }
        };
        if (among) {
            float *const usual = dz;
            for (int i = 0; i < WORDS; i++) { dz = dzs[i]; unfinish(i); }
            for (int l = layers - 1; l >= 0; l--) {
                for (int i = WORDS - 1; i >= 0; i--) { dz = dzs[i]; unthink(i, l); }
                untalk(l);
                for (int i = WORDS - 1; i >= 0; i--) { dz = dzs[i]; forget(i, l); }
            }
            for (int i = WORDS - 1; i >= 0; i--) { dz = dzs[i]; unstart(i); }
            dz = usual;
        }
        else for (int i = WORDS - 1; i >= 0; i--) {
            unfinish(i);
            for (int l = layers - 1; l >= 0; l--) { unthink(i, l); forget(i, l); }
            unstart(i);
        }
    };
    if (opt.count("--check")) {         // compares each gradient with the change of the loss
        Batch b = new_batch(); size_t next = 0; fill(b, texts, next);
        for (Weights &w : all) { if (w.name[0] == 'O' || w.name[0] == 'D' || w.name[0] == 'F' || w.name == "M2") { std::vector<float> r(w.size()); std::normal_distribution<float> bell(0, .02f); for (float &x : r) x = bell(dice); check(cudaMemcpy(w.x, r.data(), r.size() * 4, cudaMemcpyHostToDevice)); } }
        const bool checked = true;     // with the same numbers dropped
        double l[WORDS] = {}; run(b, true, l, 7); printf("loss %.4f\n", l[0]);
        for (Weights &w : all) {        // step along the gradient
            std::vector<float> g(w.size()), x(w.size()), y;
            for (Weights &o : all) check(cudaMemset(o.g, 0, o.size() * 4));
            run(b, true, nullptr, 7);
            check(cudaMemcpy(g.data(), w.g, g.size() * 4, cudaMemcpyDeviceToHost)); check(cudaMemcpy(x.data(), w.x, x.size() * 4, cudaMemcpyDeviceToHost));
            double gg = 0; for (float a : g) gg += double(a) * a;
            const double eps = number("--nudge", 0.02) / sqrt(gg + 1e-30); double ls[2];
            for (int side = 0; side < 2; side++) {
                y = x; for (size_t i = 0; i < y.size(); i++) y[i] += float((side ? eps : -eps) * g[i]);
                check(cudaMemcpy(w.x, y.data(), y.size() * 4, cudaMemcpyHostToDevice)); now++;
                double q[WORDS] = {}; run(b, checked, q, 7); ls[side] = 0; for (int w = 0; w < WORDS; w++) ls[side] += q[w] * share[w];
            }
            check(cudaMemcpy(w.x, x.data(), x.size() * 4, cudaMemcpyHostToDevice)); now++;
            printf("%s: expected change %.6f, measured %.6f\n", w.name.c_str(), 2 * eps * gg, ls[1] - ls[0]);
        }
        return 0;
    }
    // Follows the passes through each text of a batch: a pass guesses WORDS words, and the next one starts behind the first
    // wrong guess. begins(text, place) is called for every pass. Returns the number of passes and of words.
    auto follow = [&](const Batch &b, const std::vector<int> &guesses, int most, auto begins) {
        int64_t passes = 0, words = 0;
        for (size_t k = 0; k < b.from.size(); k++) {
            const int from = b.from[k].second, to = k + 1 < b.from.size() ? b.from[k + 1].second : b.used;
            int i = from;
            while (i < to && b.weight[0][i] == 0) i++;          // the question
            while (i + most < to) {
                int right = 0;
                while (right < most && guesses[right * N + i] == b.word[right + 1][i] && b.word[right + 1][i] >= 0) right++;
                begins(b.from[k].first, i - from);
                passes++; words += right + 1; i += right + 1;
            }
        }
        return std::pair{passes, words};
    };
    struct Result { double loss[WORDS] = {}, right[WORDS] = {}, few = 0, most = 0; };
    // The result that counts is the number of words per pass, on average over the two kinds of texts.
    auto test = [&](const std::vector<Text> *kinds, const char *dump, Result *results) {
        static Batch b = new_batch();
        FILE *policy = rollout ? fopen((out + (kinds == held ? ".policy" : ".report")).c_str(), "wb") : nullptr;
        if (rollout && (!policy || block || among)) exit(1);
        FILE *f = dump ? fopen(dump, "wb") : nullptr, *f2 = dump ? fopen((dump + std::string(".all")).c_str(), "wb") : nullptr;
        double sum = 0;
        int used = 0;
        for (int kind = 0; kind < 3; kind++) {
            const std::vector<Text> &held = kinds[kind];
            if (held.empty()) continue;
            Result &r = results[kind] = {};
            double tried[WORDS] = {};
            int64_t passes[2] = {}, words_[2] = {};
            int batches = 0;
            for (size_t next = 0; next < held.size(); batches++) {
                fill(b, held, next);
                run(b, false, r.loss, 0);
                if (policy) for (int i = 0; i < b.used; i++) {
                    if (guesses[i] < 0 || guesses[i] >= words) exit(1);
                    const int head[] = {b.first[i] == i ? 1 + kind : 0, eligible[i], token[i], next_token[i], known[guesses[i]]};
                    fwrite(head, 4, 5, policy);
                    for (int w = 0; w < WORDS; w++) {
                        const int j = w * N + i;
                        const float v = guesses[j] == b.word[w + 1][i] ? sures[j] : -sures[j];
                        fwrite(&v, 4, 1, policy);
                    }
                }
                for (int k = 0; k < 2; k++) { const auto [p, w] = follow(b, guesses, k ? int(WORDS) : std::min(3, int(WORDS)), [](int, int) {}); passes[k] += p; words_[k] += w; }
                // For simulate.py: for each place and distance, whether the guess is right if all words before it are known, and how sure it is.
                if (f) for (int i = 0; i < b.used; i++) {
                    const int start = b.first[i] == i ? 1 + kind : 0, answer = b.weight[0][i] > 0;
                    fwrite(&start, 4, 1, f2); fwrite(&answer, 4, 1, f2);
                    for (int w = 0; w < WORDS; w++) { const float v = b.word[w + 1][i] < 0 ? -2 : guesses[w * N + i] == b.word[w + 1][i] ? sures[w * N + i] : -sures[w * N + i]; fwrite(&v, 4, 1, f2); }
                }
                for (int i = 0; i < b.used; i++) {
                    if (i + WORDS < N && b.word[WORDS][i] < 0 && b.first[i] != b.first[std::min(N - 1, i + WORDS)]) continue;
                    bool ok = b.weight[0][i] > 0 || (b.word[1][i] < 0 && i + 1 < b.used && b.weight[0][i + 1] > 0);
                    for (int w = 0; w < WORDS && ok; w++) {
                        tried[w]++;
                        ok = guesses[w * N + i] == b.word[w + 1][i];
                        r.right[w] += ok;
                        if (f) { const float v[3] = {float(w), sures[w * N + i], float(ok)}; fwrite(v, 4, 3, f); }
                    }
                }
            }
            for (int w = 0; w < WORDS; w++) { r.right[w] /= std::max(1., tried[w]); r.loss[w] /= batches; }
            r.few = double(words_[0]) / std::max<int64_t>(1, passes[0]); r.most = double(words_[1]) / std::max<int64_t>(1, passes[1]);
            printf("%s right", kind == 2 ? " | exam:" : kind ? " | invented:" : "mine:");
            for (int w = 0; w < WORDS; w++) printf(" %.1f", 100 * r.right[w]);
            printf(", %.3f words per pass", r.few);
            if (WORDS > 3) printf(" (%.3f with %d)", r.most, int(WORDS));
            sum += WORDS > 3 ? (r.few + r.most) / 2 : r.few; used++;
        }
        if (f) { fclose(f); fclose(f2); }
        if (policy && fclose(policy)) exit(1);
        printf("\n"); fflush(stdout);
        return sum / std::max(1, used);
    };
    Batch ready[2] = {new_batch(), new_batch()};
    size_t next = 0;
    int epoch = 0;
    auto refill = [&](Batch &b) { if (next >= texts.size()) { next = 0; epoch++; } if (next == 0) std::shuffle(texts.begin(), texts.end(), dice); fill(b, texts, next); };
    refill(ready[0]);
    const auto begun = std::chrono::steady_clock::now();
    auto spent = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count(); };
    double mean[WORDS] = {}, lately[WORDS] = {}, best = 0, told = 0;
    Result results[3];
    FILE *diary = fopen((out + ".jsonl").c_str(), "w");         // for the plots
    auto write_down = [&](const char *what, int step, double rate) {
        fprintf(diary, "{\"what\": \"%s\", \"step\": %d, \"seconds\": %.1f, \"round\": %d, \"rate\": %g, \"learning\": [", what, step, spent(), epoch, rate);
        for (int w = 0; w < WORDS; w++) fprintf(diary, "%s%.4f", w ? ", " : "", mean[w]);
        fprintf(diary, "], \"tests\": [");
        for (int k = 0; k < (final_texts[2].empty() ? 2 : 3); k++) {
            fprintf(diary, "%s{\"few\": %.4f, \"most\": %.4f, \"loss\": [", k ? ", " : "", results[k].few, results[k].most);
            for (int w = 0; w < WORDS; w++) fprintf(diary, "%s%.4f", w ? ", " : "", results[k].loss[w]);
            fprintf(diary, "], \"right\": [");
            for (int w = 0; w < WORDS; w++) fprintf(diary, "%s%.4f", w ? ", " : "", results[k].right[w]);
            fprintf(diary, "]}");
        }
        fprintf(diary, "]}\n"); fflush(diary);
    };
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
        now++;
        fclose(f);
    };
    int waited = 0, cuts = 0;
    if (opt.count("--from")) { load(opt["--from"]); best = test(held, nullptr, results); save(); }       // carry on from there
    for (int step = 0;; step++) {
        std::thread filler([&] { refill(ready[(step + 1) % 2]); });
        const double done = spent() / seconds;
        if (done >= 1 || step >= steps) { filler.join(); break; }
        double l[WORDS] = {};
        run(ready[step % 2], true, step % 8 ? nullptr : l, uint32_t(step) * 7919 + 13 * seed);
        if (step % 8 == 0) { for (int i = 0; i < WORDS; i++) { mean[i] += l[i]; lately[i] += l[i]; } since++; }
        check(cudaMemsetAsync(norm2, 0, 4));
        for (Weights &w : all) ALL(squares, w.size())(w.g, w.size(), norm2);
        float g2; check(cudaMemcpy(&g2, norm2, 4, cudaMemcpyDeviceToHost));
        if (!std::isfinite(g2)) { printf("the gradient is not finite at step %d\n", step); return 1; }
        const double way = std::min(1., std::max(done, step / steps));       // with --cosine the steps shrink to nothing along the way
        const float rate = float(top_rate * std::min(1., (step + 1) / 200.) * (cosine ? 0.02 + 0.98 * (0.5 + 0.5 * cos(3.14159265 * way)) : 1)), shrink = std::min(1.f, 1 / (sqrtf(g2) + 1e-9f));
        for (Weights &w : all)
            if (use_muon && w.rows % 128 == 0 && w.cols % 128 == 0 && w.rows != padded) continue;
            else ALL(adam, w.size())(w.x, w.m, w.v, w.g, w.size(), rate, float(decay), shrink, 1 / (1 - powf(0.9f, step + 1.f)), 1 / (1 - powf(0.99f, step + 1.f)));
        if (use_muon) for (auto &[shape, g] : groups) muon(g, rate * muon_rate, float(decay) / muon_rate, shrink, use_muon, float(1 + 4 * (0.5 - 0.5 * cos(3.14159265 * std::min(1., way / 0.3)))));
        now++;
        if (elsewhere != 1) check(cudaMemcpy(guesses.data(), guess, size_t(N) * WORDS * 4, cudaMemcpyDeviceToHost));
        lap("wait for the disk"); filler.join(); lap("the rest");
        if (elsewhere != 1) {       // remember where the passes would have started in these texts
            const Batch &b = ready[step % 2];
            for (size_t k = 0; k < b.from.size(); k++) if (b.from[k].first >= 0) starts[b.from[k].first].assign(LONGEST, 0);
            follow(b, guesses, std::min(3, int(WORDS)), [&](int text, int place) { if (text >= 0) starts[text][place] = 1; });
        }
        if ((step + 1) % 80 == 0) {
            fprintf(diary, "{\"what\": \"learn\", \"step\": %d, \"seconds\": %.1f, \"learning\": [", step + 1, spent());
            for (int w = 0; w < WORDS; w++) { fprintf(diary, "%s%.4f", w ? ", " : "", lately[w] / 10); lately[w] = 0; }
            fprintf(diary, "]}\n"); fflush(diary);
        }
        if (step == 20 && profile) { lap("start"); laps.clear(); }
        if (step == 120 && profile) { lap("end"); tell_laps(100); return 0; }
        if ((step + 1) % int(every) == 0) {
            told = spent();
            printf("%4.0f s, step %d, round %d, rate %.6f, loss", told, step + 1, epoch, rate);
            for (double &x : mean) { x /= since; printf(" %.3f", x); }
            printf(". ");
            const double w = test(held, nullptr, results);
            write_down("step", step + 1, rate);
            for (double &x : mean) x = 0;
            since = 0;
            if (w > best + (cosine ? 0 : 0.001)) { best = w; waited = 0; save(); }
            else if (!cosine && ++waited == 2) {       // no better twice: go back to the best weights and take smaller steps
                if (++cuts == 4) { printf("stopped: smaller steps no longer help\n"); break; }
                top_rate *= 0.3; waited = 0; load();
            }
        }
    }
    load();
    printf("texts that decided when to stop: "); test(held, (out + ".odds").c_str(), results); write_down("held", 0, 0);
    if (opt.count("--policy")) {
        rollout = true;
        printf("policy evaluation: "); test(held, nullptr, results);
        if (!opt.count("--report")) return 0;
        test(final_texts, nullptr, results);
        return 0;
    }
    printf("texts never used before:         "); test(final_texts, (out + ".odds2").c_str(), results); write_down("final", 0, 0);
}
