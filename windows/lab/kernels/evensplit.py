"""evensplit.py SRC : prepares a prompt's inputs in two steps, each shared evenly by all cores: first the largest value of each token, then the halves."""
import sys, pathlib
S=pathlib.Path(sys.argv[1])
def edit(f,pairs):
    p=S/f; s=p.read_bytes().decode(); crlf="\r\n" in s; s=s.replace("\r\n","\n")
    for a,b in pairs: assert s.count(a)==1,(f,s.count(a),a[:80]); s=s.replace(a,b)
    p.write_bytes((s.replace("\n","\r\n") if crlf else s).encode())
k=(S/"kernels.cu").read_bytes().decode().replace("\r\n","\n"); i=k.index("FN void split(const Op &op, int tokens, float *shared) {"); j=k.index("// How a lane loads its 2 x 4 weights of a 16 x 16 tile"); old=k[i:j]
new='''enum { PARTS = 16 };         // each token's largest value is first looked for in so many parts
FN float *undo_of(const Op &op) { return (float *)((Halves *)op.out + half_index(op, CHUNK / 8)); }
FN void find_largest(const Op &op, int tokens) {
    share(tokens * PARTS, [&](int i) {
        enum { AHEAD = 6 };          // how many numbers a lane asks for before it waits
        const int n = op.cols / PARTS;
        const float *x = op.in + size_t(i / PARTS) * op.in_stride + i % PARTS * n;
        float most = 0;
        for (int from = lane(); from < n; from += 32 * AHEAD) {
            float v[AHEAD];
            UNROLL for (int k = 0; k < AHEAD; k++) v[k] = from + k * 32 < n ? x[from + k * 32] : 0;
            UNROLL for (int k = 0; k < AHEAD; k++) most = fmaxf(most, fabsf(v[k]));
        }
        for (int k = 16; k; k /= 2) most = fmaxf(most, __shfl_xor_sync(~0u, most, k));
        if (lane() == 0) undo_of(op)[CHUNK + i] = most;
    });
}
FN void split(const Op &op, int tokens) {
    enum { TILES = 4 };              // how many groups of 16 columns a lane asks for before it waits
    const int wide = op.cols / 16, all = gridDim.x * warps(), me = blockIdx.x * warps() + warp(), jobs = (tokens + 7) / 8 * wide;
    const int lo = jobs * me / all, hi = jobs * (me + 1) / all, i = lane() / 4, j = lane() % 4;
    float *undo = undo_of(op);
    for (int g = lo / wide; g * wide < hi; g++) {
        const int token = g * 8 + i, first = max(lo - g * wide, 0), last = min(hi - g * wide, wide);
        const float *x = op.in + size_t(token) * op.in_stride;
        const bool real = token < tokens;
        float most = 0;
        if (real) { const float4 v = ((const float4 *)(undo + CHUNK))[token * (PARTS / 4) + j]; most = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)); }
        most = fmaxf(most, __shfl_xor_sync(~0u, most, 1));
        most = fmaxf(most, __shfl_xor_sync(~0u, most, 2));
        const int up = most > 0 ? 14 - ilogbf(most) : 0;
        const float scale = ldexpf(1, up);
        if (first == 0 && j == 0) undo[token] = ldexpf(1, -up);
        for (int from = first; from < last; from += TILES) {
            float2 v[TILES][2];
            UNROLL for (int n = 0; n < TILES; n++)
                UNROLL for (int k = 0; k < 2; k++)
                    v[n][k] = real && from + n < last ? *(const float2 *)&x[(from + n) * 16 + k * 8 + j * 2] : float2{0, 0};
            UNROLL for (int n = 0; n < TILES; n++) {
                if (from + n >= last) break;
                __half2 value[2], lost[2];
                UNROLL for (int k = 0; k < 2; k++) {
                    const float2 a = {v[n][k].x * scale, v[n][k].y * scale};
                    value[k] = __floats2half2_rn(a.x, a.y);
                    const float2 back = __half22float2(value[k]);
                    lost[k] = __floats2half2_rn((a.x - back.x) * LOST, (a.y - back.y) * LOST);
                }
                ((Halves *)op.out)[half_index(op, g, from + n) + lane()] = {{*(uint32_t *)&value[0], *(uint32_t *)&value[1]}, {*(uint32_t *)&lost[0], *(uint32_t *)&lost[1]}};
            }
        }
    }
}

'''
edit("kernels.cu",[(old,new),("case SPLIT: if constexpr (NT == CHUNK) split(op, tokens, shared); break;","case LARGEST: if constexpr (NT == CHUNK) find_largest(op, tokens); break;\n        case SPLIT: if constexpr (NT == CHUNK) split(op, tokens); break;")])
edit("shared.h",[("EMBED, SPLIT,","EMBED, LARGEST, SPLIT,"),("((kind == SPLIT || kind == RELATE)","((kind == LARGEST || kind == SPLIT || kind == RELATE)")])
edit("dory.cpp",[("        Op &op = add(SPLIT, in, halves);\n        op.cols = cols; op.in_stride = stride;\n","        for (Kind step : {LARGEST, SPLIT}) { Op &op = add(step, in, halves); op.cols = cols; op.in_stride = stride; }\n"),("{\"embed\", \"split\",","{\"embed\", \"largest\", \"split\","),("halves = gpu.floats(T * FFN + T);","halves = gpu.floats(T * FFN + T + T * 16);")])
