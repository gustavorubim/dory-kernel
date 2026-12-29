#define ROOT "RootConstants(num32BitConstants=4,b0),SRV(t0),SRV(t1),UAV(u0),UAV(u1)"
cbuffer Args : register(b0) { uint w_at, s_at, swap, pad; };
ByteAddressBuffer w : register(t0), s : register(t1);
RWByteAddressBuffer a : register(u0), b : register(u1);     // a holds x, b holds y

static const uint COLS = 3072, R = 4;

[RootSignature(ROOT)][WaveSize(32)][numthreads(256, 1, 1)]
void gemv(uint3 g : SV_GroupID, uint me : SV_GroupIndex) {
    const uint lane = me % 32, row = (g.x * 8 + me / 32) * R;
    float acc[R];
    uint r, j;
    [unroll] for (r = 0; r < R; r++) acc[r] = 0;
    for (uint i = lane; i < COLS / 16; i += 32) {
        float4 x[4];
        [unroll] for (j = 0; j < 4; j++) x[j] = asfloat(a.Load4(i * 64 + j * 16)) * exp2(100);
        [unroll] for (r = 0; r < R; r++) {
            const uint at = (row + r) * (COLS / 16) + i;
            const uint2 bits = w.Load2(w_at + at * 8);
            const uint e = s.Load(s_at + (at & ~3u)) >> (at % 4 * 8) & 255;
            float sum = 0;
            [unroll] for (j = 0; j < 16; j++) {
                const uint q = bits[j / 8] >> (j % 8 * 4);
                sum += asfloat((q & 7) << 22 | (q & 8) << 28) * x[j / 4][j % 4];
            }
            acc[r] += sum * (asfloat(e << 20) * exp2(120));
        }
    }
    [unroll] for (r = 0; r < R; r++) {
        const float t = WaveActiveSum(acc[r]);
        if (WaveIsFirstLane()) b.Store((row + r) * 4, asuint(t * exp2(26)));
    }
}

groupshared float part[8];

[RootSignature(ROOT)][WaveSize(32)][numthreads(256, 1, 1)]
void norm(uint me : SV_GroupIndex) {
    float v[12], sum = 0;
    uint i;
    [unroll] for (i = 0; i < 12; i++) {
        const uint at = (me + i * 256) * 4;
        v[i] = asfloat(swap ? b.Load(at) : a.Load(at));
        sum += v[i] * v[i];
    }
    sum = WaveActiveSum(sum);
    if (WaveIsFirstLane()) part[me / 32] = sum;
    GroupMemoryBarrierWithGroupSync();
    sum = 0;
    [unroll] for (i = 0; i < 8; i++) sum += part[i];
    const float inv = rsqrt(sum / 3072 + 1e-5);
    [unroll] for (i = 0; i < 12; i++) {
        const uint at = (me + i * 256) * 4;
        if (swap) a.Store(at, asuint(v[i] * inv)); else b.Store(at, asuint(v[i] * inv));
    }
}
