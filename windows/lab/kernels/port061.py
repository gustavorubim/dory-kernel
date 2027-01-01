import sys
def edit(p,subs):
    s=open(p,"rb").read().decode(); crlf="\r\n" in s; s=s.replace("\r\n","\n")
    for a,b in subs: assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b)
    open(p,"wb").write((s.replace("\n","\r\n") if crlf else s).encode())
d=sys.argv[1]
edit(d+"/kernels.cu",[
('''template <typename F> FN uint2 turned_scales(const Op &op, int row, int b) {
    const uint32_t s = ((const uint16_t *)op.s)[(b * 16 / F::SHARE) * (op.rows / 2) + row / 16 * 8 + row % 16];''',
'''template <typename F> FN uint2 turned_scales(const Op &op, int row, int b) {
    const uint32_t s = ((const uint16_t *)op.s)[(b * 16 / F::SHARE) * (WIDTH / 2) + row / 16 * 8 + row % 16];'''),
('''    const T *q = (const T *)op.w + (b * 16 + j * 2) * (op.rows / 2) + row / 16 * 8 + row % 16;
    return {q[0], q[op.rows / 2], q[8 * (op.rows / 2)], q[9 * (op.rows / 2)]};''',
'''    const T *q = (const T *)op.w + (b * 16 + j * 2) * (WIDTH / 2) + row / 16 * 8 + row % 16;
    return {q[0], q[WIDTH / 2], q[8 * (WIDTH / 2)], q[9 * (WIDTH / 2)]};'''),
('''struct Nvfp4Turned : Nvfp4Tile {
''','''struct Nvfp4Turned : Nvfp4Tile {
    enum { TURNED = 1 };
'''),
('''struct Mxfp8Turned : Mxfp8Tile {
''','''struct Mxfp8Turned : Mxfp8Tile {
    enum { TURNED = 1 };
'''),
('''struct Nvfp4Tile {
''','''struct Nvfp4Tile {
    enum { TURNED = 0 };
'''),
('''struct Mxfp8Tile {
''','''struct Mxfp8Tile {
    enum { TURNED = 0 };
'''),
('''    enum { GROUPS = 4, BATCH = 4, STEP = 128 };''','''    enum { GROUPS = 4, BATCH = 4, STEP = 256 };'''),
('''    const int strips = op.rows / 16, all = strips * parts;
    const int end = all * (blockIdx.x + 1) / gridDim.x;
    for (int from''','''    const int cols = F::TURNED ? FFN : op.cols, strips = (F::TURNED ? WIDTH : op.rows) / 16, all = strips * parts;
    const int end = all * (blockIdx.x + 1) / gridDim.x;
    for (int from'''),
('''        for (int b = 0; b < op.cols / 16; b += BATCH) {
            if (b % STEP == 0) __syncthreads();
            if (idle) continue;
''','''        if (!F::TURNED) __syncthreads();
        for (int b = 0; b < cols / 16; b += BATCH) {
            if (F::TURNED && b % STEP == 0) __syncthreads();
            if (idle) continue;
'''),
])
edit(d+"/dory.cpp",[('''        Mat m = shape(name);
        void *w = lend(name + ".weight"), *s = lend(name + ".weight_scale");
        char *w_out''','''        Mat m = shape(name);
        if (m.rows != WIDTH || m.cols != FFN) fail(name + " has an unexpected shape");
        void *w = lend(name + ".weight"), *s = lend(name + ".weight_scale");
        char *w_out''')])
if len(sys.argv)>2:
    edit(d+"/kernels.cu",[('''    const int reads = op.cols / F::N, across = (reads + 31) / 32, groups = op.rows / R;
''','''    constexpr int LONG = WIDTH / F::N, SHORT = 256 / F::N;      // no other widths come here
    const bool wide = op.cols == WIDTH;
    const int reads = wide ? LONG : SHORT, across = wide ? LONG / 32 : 1, groups = op.rows / R;
'''),('''        const int job = n / across, row = first_row(job);
''','''        const int job = wide ? unsigned(n) / (LONG / 32) : n, row = first_row(job);
''')])
