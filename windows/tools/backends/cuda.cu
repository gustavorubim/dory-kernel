#include "common.h"

#define CHECK(x) do { if (cudaError_t e = (x)) { printf("%s\n", cudaGetErrorString(e)); exit(1); } } while (0)

// E2M1 bits placed in a float's exponent and mantissa give the value times 2^-126, zeros and halves included.
template <int R>
__device__ __forceinline__ void rows(const uint2 *w, const uint8_t *s, const float *x, float *y, int row) {
    const int lane = threadIdx.x % 32;
    float acc[R] = {};
    for (int i = lane; i < COLS / 16; i += 32) {
        float in[16];
        for (int j = 0; j < 4; j++) *(float4 *)(in + j * 4) = ((const float4 *)x)[i * 4 + j];
        for (int j = 0; j < 16; j++) in[j] *= 0x1p100f;
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint2 b = w[size_t(row + r) * (COLS / 16) + i];
            const uint32_t e = s[size_t(row + r) * (COLS / 16) + i];
            float sum = 0;
#pragma unroll
            for (int j = 0; j < 16; j++) {
                const uint32_t q = (j < 8 ? b.x : b.y) >> (j % 8 * 4);
                sum += __uint_as_float((q & 7) << 22 | (q & 8) << 28) * in[j];
            }
            acc[r] += sum * (__uint_as_float(e << 20) * 0x1p120f);
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        for (int k = 16; k; k /= 2) acc[r] += __shfl_xor_sync(~0u, acc[r], k);
        if (lane == 0) y[row + r] = acc[r] * 0x1p26f;
    }
}

template <int R>
__global__ void gemv(const uint2 *w, const uint8_t *s, const float *x, float *y) {
    rows<R>(w, s, x, y, (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R);
}

__device__ __forceinline__ void norm_block(const float *x, float *y) {
    __shared__ float part[8];
    const int me = threadIdx.x;
    float sum = 0;
    for (int i = me; i < WIDE; i += 256) sum += x[i] * x[i];
    for (int k = 16; k; k /= 2) sum += __shfl_xor_sync(~0u, sum, k);
    if (me % 32 == 0) part[me / 32] = sum;
    __syncthreads();
    sum = 0;
    for (int i = 0; i < 8; i++) sum += part[i];
    const float inv = rsqrtf(sum / WIDE + 1e-5f);
    for (int i = me; i < WIDE; i += 256) y[i] = x[i] * inv;
}

__global__ void norm(const float *x, float *y) { norm_block(x, y); }

// One launch does everything: a block stays on every core, and they wait for each other through a counter in memory.
// The acquire also drops the core's L1 cache, which is not kept in step with what other cores write.
__device__ __forceinline__ void meet(uint32_t *counter, uint32_t &round) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t target = ++round * gridDim.x;
        __nv_atomic_fetch_add(counter, 1u, __NV_ATOMIC_ACQ_REL, __NV_THREAD_SCOPE_DEVICE);
        while (__nv_atomic_load_n(counter, __NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_DEVICE) < target) {}
    }
    __syncthreads();
}

template <int R>
__global__ void resident_gemv(const uint8_t *w, const uint8_t *s, const float *x, float *y, uint32_t *counter) {
    uint32_t round = 0;
    for (uint32_t m = 0; m < MATS; m++) {
        for (uint32_t g = blockIdx.x + gridDim.x * (threadIdx.x / 32); g < ROWS / R; g += gridDim.x * (blockDim.x / 32))
            rows<R>((const uint2 *)(w + m * WBYTES), s + m * SBYTES, x, y, g * R);
        meet(counter, round);
    }
}

__global__ void resident_chain(float *x, float *y, uint32_t *counter) {
    uint32_t round = 0;
    for (uint32_t i = 0; i < CHAIN; i++) {
        if (blockIdx.x == i % gridDim.x) norm_block(i % 2 ? y : x, i % 2 ? x : y);     // a different core each time
        meet(counter, round);
    }
}

int main() {
    Data d;
    uint8_t *w, *s;
    float *x, *y;
    CHECK(cudaMalloc(&w, WBYTES * MATS)); CHECK(cudaMalloc(&s, SBYTES * MATS)); CHECK(cudaMalloc(&x, COLS * 4)); CHECK(cudaMalloc(&y, ROWS * 4));
    CHECK(cudaMemcpy(w, d.w.data(), WBYTES * MATS, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(s, d.s.data(), SBYTES * MATS, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(x, d.x.data(), COLS * 4, cudaMemcpyHostToDevice));
    std::vector<float> out(ROWS);
    auto test = [&](auto kernel, int rows, int warps, const char *name) {
        const double t = best([&] {
            for (uint32_t m = 0; m < MATS; m++) kernel<<<ROWS / rows / warps, 32 * warps>>>((const uint2 *)(w + m * WBYTES), s + m * SBYTES, x, y);
            CHECK(cudaDeviceSynchronize());
        });
        CHECK(cudaMemcpy(out.data(), y, ROWS * 4, cudaMemcpyDeviceToHost));
        const double e = d.error(MATS - 1, out.data());
        const double c = best([&] {
            for (uint32_t i = 0; i < CHAIN; i++) norm<<<1, 256>>>(i % 2 ? y : x, i % 2 ? x : y);
            CHECK(cudaDeviceSynchronize());
        });
        CHECK(cudaMemcpy(x, d.x.data(), COLS * 4, cudaMemcpyHostToDevice));
        report(name, t, c, e);
    };
    test(gemv<2>, 2, 8, "cuda 2r");
    test(gemv<4>, 4, 8, "cuda 4r");
    test(gemv<4>, 4, 4, "cuda 4r4");
    test(gemv<8>, 8, 4, "cuda 8r");
    int cores;
    CHECK(cudaDeviceGetAttribute(&cores, cudaDevAttrMultiProcessorCount, 0));
    uint32_t *counter;
    CHECK(cudaMalloc(&counter, 4));
    for (int threads : {256, 512, 1024}) {
        const double t = best([&] {
            CHECK(cudaMemsetAsync(counter, 0, 4));
            resident_gemv<4><<<cores, threads>>>(w, s, x, y, counter);
            CHECK(cudaDeviceSynchronize());
        });
        CHECK(cudaMemcpy(out.data(), y, ROWS * 4, cudaMemcpyDeviceToHost));
        const double e = d.error(MATS - 1, out.data()), c = best([&] {
            CHECK(cudaMemsetAsync(counter, 0, 4));
            resident_chain<<<cores, 256>>>(x, y, counter);
            CHECK(cudaDeviceSynchronize());
        });
        CHECK(cudaMemcpy(x, d.x.data(), COLS * 4, cudaMemcpyHostToDevice));
        report(threads == 256 ? "one 256" : threads == 512 ? "one 512" : "one 1024", t, c, e);
    }
}
