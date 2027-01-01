import sys
p=sys.argv[1]+"/kernels.cu"; s=open(p,"rb").read().decode(); crlf="\r\n" in s; s=s.replace("\r\n","\n")
def sub(a,b,n=1):
    global s; assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
sub('''// wait for each other every STEP tiles. Otherwise they drift apart, and a large matrix can take 1.5 times as long.
''','''// wait for each other every STEP tiles. Otherwise they drift apart, and a large matrix can take 1.5 times as long.
// In a core's last round there are fewer jobs than warps, yet it would take as long as the others. So up to 16 warps share
// each of those jobs. They cut its columns into equal pieces, and the first of them adds up.
''')
sub('''template <typename F> __device__ __noinline__ void tiles(const Op &op, int tokens) {''','''template <typename F> __device__ __noinline__ void tiles(const Op &op, int tokens, float4 *shared) {''')
sub('''all = strips * parts;
    const int end = all * (blockIdx.x + 1) / gridDim.x;
    for (int from = all * blockIdx.x / gridDim.x; from < end; from += warps()) {
        const int n = from + warp();
''','''all = strips * parts;
    const int end = all * (blockIdx.x + 1) / gridDim.x, wide = cols / 16;
    for (int from = all * blockIdx.x / gridDim.x, cuts = 1; from < end; from += warps() / cuts) {
        while (end - from < warps() / cuts && cuts < warps() && cuts * BATCH < wide) cuts *= 2;
        const int n = from + warp() / cuts, first = warp() % cuts * (wide / cuts);
''')
sub('''        for (int b = 0; b < cols / 16; b += BATCH) {
            if (F::TURNED && b % STEP == 0) __syncthreads();
''','''        for (int b = 0; b < wide / cuts; b += BATCH) {
            if (F::TURNED && b % STEP == 0) __syncthreads();
''')
sub('''        UNROLL for (int g = 0; g < GROUPS; g++)
            UNROLL for (int k = 0; k < 4; k++) {
                const int token = (group + g) * 8 + j * 2 + k % 2, r = row + k / 2 * 8;
                if (token >= tokens || idle) continue;''','''        if (cuts > 1) UNROLL for (int g = 0; g < GROUPS; g++) {
            __syncthreads();
            shared[threadIdx.x] = acc[g];
            __syncthreads();
            for (int c = 1; c < cuts && !first; c++) {
                const float4 v = shared[threadIdx.x + c * 32];
                acc[g] = {acc[g].x + v.x, acc[g].y + v.y, acc[g].z + v.z, acc[g].w + v.w};
            }
        }
        UNROLL for (int g = 0; g < GROUPS; g++)
            UNROLL for (int k = 0; k < 4; k++) {
                const int token = (group + g) * 8 + j * 2 + k % 2, r = row + k / 2 * 8;
                if (token >= tokens || idle || first) continue;''')
sub("q[k] = F::load(op, row, b + k, j);","q[k] = F::load(op, row, first + b + k, j);"); sub("s[k] = F::scales(op, row, b + k);","s[k] = F::scales(op, row, first + b + k);"); sub("x[half_index(op, group + g, b + k) + lane()]","x[half_index(op, group + g, first + b + k) + lane()]")
for f in ("Nvfp4Turned","Mxfp8Turned","Nvfp4Tile","Mxfp8Tile"): sub(f"tiles<{f}>(op, tokens);",f"tiles<{f}>(op, tokens, (float4 *)shared);")
open(p,"wb").write((s.replace("\n","\r\n") if crlf else s).encode())
