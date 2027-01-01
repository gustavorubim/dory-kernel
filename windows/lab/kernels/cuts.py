import sys
p=sys.argv[1]+"/kernels.cu"; s=open(p,"rb").read().decode(); crlf="\r\n" in s; s=s.replace("\r\n","\n")
def sub(a,b,n=1):
    global s; assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
sub('''// wait for each other every STEP tiles. Otherwise they drift apart, and a large matrix can take 1.5 times as long.
''','''// wait for each other every STEP tiles. Otherwise they drift apart, and a large matrix can take 1.5 times as long.
// All cores together do whole rounds, one job per warp. The jobs left over would take as long as a full round, so up to
// 16 warps share each of them: they cut its columns into equal pieces, and the first of them adds up.
''')
sub('''template <typename F> __device__ __noinline__ void tiles(const Op &op, int tokens) {''','''template <typename F> __device__ __noinline__ void tiles(const Op &op, int tokens, float4 *shared) {''')
sub('''all = strips * parts;
    const int end = all * (blockIdx.x + 1) / gridDim.x;
    for (int from = all * blockIdx.x / gridDim.x; from < end; from += warps()) {
        const int n = from + warp();
        const bool idle = n >= end;
''','''all = strips * parts;
    const int most = min(warps(), cols / 16 / BATCH);
    for (int done = 0, cuts = 1; done < all;) {
        const int jobs = warps() / cuts;        // for each core
        if (cuts < most && all - done < jobs * int(gridDim.x)) { cuts *= 2; continue; }
        const int n = done + blockIdx.x * jobs + warp() / cuts, cut = warp() % cuts, wide = cols / 16 / cuts;
        const bool idle = n >= all;
        done += jobs * gridDim.x;
''')
sub('''        for (int b = 0; b < cols / 16; b += BATCH) {
            if (F::TURNED && b % STEP == 0) __syncthreads();
''','''        for (int b = cut * wide, end = b + wide; b < end; b += BATCH) {
            if (F::TURNED && (b - cut * wide) % STEP == 0) __syncthreads();
''')
sub('''        UNROLL for (int g = 0; g < GROUPS; g++)
            UNROLL for (int k = 0; k < 4; k++) {
                const int token = (group + g) * 8 + j * 2 + k % 2, r = row + k / 2 * 8;
                if (token >= tokens || idle) continue;''','''        if (cuts > 1) UNROLL for (int g = 0; g < GROUPS; g++) {
            __syncthreads();
            shared[threadIdx.x] = acc[g];
            __syncthreads();
            for (int c = 1; c < cuts && !cut; c++) {
                const float4 v = shared[threadIdx.x + c * 32];
                acc[g] = {acc[g].x + v.x, acc[g].y + v.y, acc[g].z + v.z, acc[g].w + v.w};
            }
        }
        UNROLL for (int g = 0; g < GROUPS; g++)
            UNROLL for (int k = 0; k < 4; k++) {
                const int token = (group + g) * 8 + j * 2 + k % 2, r = row + k / 2 * 8;
                if (token >= tokens || idle || cut) continue;''')
for f in ("Nvfp4Turned","Mxfp8Turned","Nvfp4Tile","Mxfp8Tile"): sub(f"tiles<{f}>(op, tokens);",f"tiles<{f}>(op, tokens, (float4 *)shared);")
open(p,"wb").write((s.replace("\n","\r\n") if crlf else s).encode())
