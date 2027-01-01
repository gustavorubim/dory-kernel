"""columns.py SRC LIMIT : prompts of up to LIMIT tokens cut the large matrices by ranges of columns over all cores, and add up in a second step."""
import sys, pathlib
S=pathlib.Path(sys.argv[1]); LIMIT=int(sys.argv[2]); which=sys.argv[3]; only=sys.argv[4] if len(sys.argv)>4 else ""
def edit(f,pairs):
    p=S/f; s=p.read_bytes().decode(); crlf="\r\n" in s; s=s.replace("\r\n","\n")
    for a,b in pairs: assert s.count(a)==1,(f,s.count(a),a[:90]); s=s.replace(a,b)
    p.write_bytes((s.replace("\n","\r\n") if crlf else s).encode())
if only!="host": edit("kernels.cu",[
("// It is compiled as a function of its own. Inside the big kernel,",'''//
// With a brief prompt there is hardly more than one round, and its jobs never come out even. So if an operation has a place
// for pieces (`kept`), a job is 256 rows, which keep all warps of a core busy, and a range of its columns: every core gets as
// many as the others, and only reads those inputs. A copy of the operation without an input then adds up the pieces.
enum { GROUPS = 4, EVEN = 8 };
FN int cut(int all, int core) { return all / EVEN * core / int(gridDim.x) * EVEN; }
FN float4 &piece(const Op &op, int core, bool second, int warp, int g) { return ((float4 *)op.kept)[(((core * 2 + second) * 16 + warp) * GROUPS + g) * 32 + lane()]; }
template <typename F> FN void store(const Op &op, int tokens, const float *undo, const float4 *acc, int group, int row) {
    UNROLL for (int g = 0; g < GROUPS; g++)
        UNROLL for (int k = 0; k < 4; k++) {
            const int token = (group + g) * 8 + lane() % 4 * 2 + k % 2, r = row + k / 2 * 8;
            if (token >= tokens) continue;
            const float o = (k == 0 ? acc[g].x : k == 1 ? acc[g].y : k == 2 ? acc[g].z : acc[g].w) * F::post(op) * undo[token];
            finish(op, o, r, token * op.out_stride + r);
        }
}
template <typename F> FN void add_up(const Op &op, int tokens, const float *undo, int blocks, int parts, int wide) {
    enum { MOST = 6 };      // so many cores share 256 rows at most
    const int all = blocks * parts * wide;
    share(blocks * parts * 16, [&](int n) {
        const int from = n / 16 * wide, to = from + wide;
        int core = from / EVEN * int(gridDim.x) / (all / EVEN);
        while (cut(all, core + 1) <= from) core++;
        if (cut(all, core + 1) >= to) return;       // it did all of them alone
        float4 v[MOST][GROUPS], acc[GROUPS];
        UNROLL for (int k = 0; k < MOST; k++) {
            const int start = cut(all, core + k);
            UNROLL for (int g = 0; g < GROUPS; g++) v[k][g] = start < to ? piece(op, core + k, start <= from, n % 16, g) : float4{0, 0, 0, 0};
        }
        UNROLL for (int g = 0; g < GROUPS; g++) {
            acc[g] = v[0][g];
            UNROLL for (int k = 1; k < MOST; k++) acc[g] = {acc[g].x + v[k][g].x, acc[g].y + v[k][g].y, acc[g].z + v[k][g].z, acc[g].w + v[k][g].w};
        }
        store<F>(op, tokens, undo, acc, n / 16 / blocks * GROUPS, (n / 16 % blocks * 16 + n % 16) * 16 + lane() / 4);
    });
}
// It is compiled as a function of its own. Inside the big kernel,'''),
("    enum { GROUPS = 4, BATCH = 4, STEP = 256 };","    enum { BATCH = 4, STEP = 256 };"),
("    const int end = all * (blockIdx.x + 1) / gridDim.x, wide = cols / 16;\n",'''    const int wide = cols / 16, blocks = strips / 16;
    const bool even = op.kept;
    if (even && !op.in) { add_up<F>(op, tokens, undo, blocks, parts, wide); return; }
    const int end = even ? cut(blocks * parts * wide, blockIdx.x + 1) : all * (blockIdx.x + 1) / gridDim.x;
'''),
('''    for (int from = all * blockIdx.x / gridDim.x, cuts = 1; from < end; from += warps() / cuts) {
        while ((end - from) * cuts * 2 <= warps() && cuts * 2 * BATCH <= wide) cuts *= 2;
        const int n = from + warp() / cuts, first = warp() % cuts * (wide / cuts);
        const bool idle = n >= end;
''','''    for (int from = even ? cut(blocks * parts * wide, blockIdx.x) : all * blockIdx.x / gridDim.x, cuts = 1; from < end;) {
        int n, first, count;
        if (even) {
            n = from / wide * 16 + warp(); first = from % wide; count = min(end - from, wide - first);
            from += count;
        } else {
            while ((end - from) * cuts * 2 <= warps() && cuts * 2 * BATCH <= wide) cuts *= 2;
            n = from + warp() / cuts; count = wide / cuts; first = warp() % cuts * count;
            from += warps() / cuts;
        }
        const bool idle = !even && n >= end;
'''),
("for (int b = 0; b < wide / cuts; b += BATCH) {","for (int b = 0; b < count; b += BATCH) {"),
('''            if (lines && b % LINE == 0) UNROLL for (int l = b ? 1 : 0; l < 2; l++) {
                const char *line = (const char *)op.w + (size_t(row) * wide + first + b + l * LINE) * F::BYTES + j * 32;
                if (b + l * LINE < wide / cuts) { prefetch(line); prefetch(line + 8 * wide * F::BYTES); }
''','''            if (lines && (!b || (first + b) % LINE == 0)) UNROLL for (int l = b ? 1 : 0; l < 2; l++) {
                const int at = (first + b) / LINE * LINE + l * LINE;
                const char *line = (const char *)op.w + (size_t(row) * wide + at) * F::BYTES + j * 32;
                if (at < first + count) { prefetch(line); prefetch(line + 8 * wide * F::BYTES); }
'''),
("        if (cuts > 1) UNROLL for (int g = 0; g < GROUPS; g++) {\n",'''        if (even && count < wide) {
            UNROLL for (int g = 0; g < GROUPS; g++) piece(op, blockIdx.x, !first, warp(), g) = acc[g];
            continue;
        }
        if (cuts > 1) UNROLL for (int g = 0; g < GROUPS; g++) {
'''),
('''        UNROLL for (int g = 0; g < GROUPS; g++)
            UNROLL for (int k = 0; k < 4; k++) {
                const int token = (group + g) * 8 + j * 2 + k % 2, r = row + k / 2 * 8;
                if (token >= tokens || idle || first) continue;
                const float o = (k == 0 ? acc[g].x : k == 1 ? acc[g].y : k == 2 ? acc[g].z : acc[g].w) * F::post(op) * undo[token];
                finish(op, o, r, token * op.out_stride + r);
            }
    }
''','''        if (!idle && !first) store<F>(op, tokens, undo, acc, group, row);
    }
''')])
edit("dory.cpp",[
("        check(cudaMemcpy(on_gpu, ops.data(), ops.size() * sizeof(Op), cudaMemcpyHostToDevice));\n    }\n",'''        check(cudaMemcpy(on_gpu, ops.data(), ops.size() * sizeof(Op), cudaMemcpyHostToDevice));
        // The same for brief prompts, which cut the large matrices into pieces and then add those up, see tiles(). They go
        // where the inputs of more tokens would be.
        for (int n = 0; n < body; n++) {
            brief.push_back(ops[n]);
            if (ops[n].kind != MAT || !ops[n].halves || SKIPPED || ops[n].cols < WIDTH || !ops[n].wait || !ops[n - 1].wait) continue;
            brief.back().kept = (char *)halves + size_t(CHUNK) * FFN * 2;
            brief.push_back(brief.back());
            brief.back().in = nullptr;
        }
        brief_on_gpu = (Op *)gpu.take(brief.size() * sizeof(Op));
        check(cudaMemcpy(brief_on_gpu, brief.data(), brief.size() * sizeof(Op), cudaMemcpyHostToDevice));
    }
    static constexpr int BRIEF = %d;
    std::vector<Op> brief;
    Op *brief_on_gpu;
    void launch_body(const Pass &p, bool finish) {
        if (p.tokens > FEW && p.tokens <= BRIEF) launch(brief_on_gpu, brief.data(), 0, int(brief.size()), p, finish);
        else launch(on_gpu, ops.data(), 0, body, p, finish);
    }
'''%LIMIT),
("        launch(on_gpu, ops.data(), 0, body, p, !choose);\n","        launch_body(p, !choose);\n"),
("            launch(on_gpu, ops.data(), 0, body, p, true);\n","            launch_body(p, true);\n")])
edit("dory.cpp",[("SKIPPED ||",{"large":"ops[n].rows < WIDTH ||","square":"ops[n].rows != WIDTH ||","turned":"!ops[n].turned ||"}[which])])
