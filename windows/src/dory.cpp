// Dory2.0 engine for Windows: loads the weights, precomputes the loop conditioning, and records a pass as a list of
// operations for the GPU. The maths is in docs/MODEL.md, the JSON contract with the judge in SPEC.md section 7.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "json.h"
#include "shared.h"

constexpr int kLayers = 52, kInput = 14, kLoop = 24;
constexpr int kPeek = 44;       // the guesser reads the state after this layer, the one after the last loop and the final one

[[noreturn]] static void fail(const std::string &why) {
    fprintf(stderr, "dory: %s\n", why.c_str());
    exit(1);
}
static void check(cudaError_t e) { if (e != cudaSuccess) fail(cudaGetErrorString(e)); }

typedef std::vector<float> Vec;
typedef std::vector<uint8_t> Bytes;

// ---------- weights ----------

static float from_bits(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static float bf16(uint16_t v) { return from_bits(uint32_t(v) << 16); }
static float e4m3(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const float v = e ? ldexpf(1 + m / 8.0f, e - 7) : ldexpf(m / 8.0f, -6);
    return b & 128 ? -v : v;
}

constexpr size_t PAGE = 2 << 20;   // CUDA hands out memory in steps of this

// GPU memory, handed out from large pieces. Each array goes into the smallest gap that is large enough.
struct Arena {
    std::multimap<size_t, char *> gaps;
    char *take(size_t size) {
        size = (size + 255) / 256 * 256;
        auto gap = gaps.lower_bound(size);
        if (gap == gaps.end()) {
            const size_t piece = (std::max<size_t>(size, 16 << 20) + PAGE - 1) / PAGE * PAGE;
            char *p;
            check(cudaMalloc(&p, piece));
            gap = gaps.emplace(piece, p);
        }
        const auto [left, p] = *gap;
        gaps.erase(gap);
        if (left > size) gaps.emplace(left - size, p + size);
        return p;
    }
    float *floats(size_t n) { return (float *)take(n * 4); }
    float *upload(const Vec &v) {
        float *p = floats(v.size());
        check(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
        return p;
    }
};

struct Tensor {
    int file;
    size_t off, size;
    std::string dtype;
    std::vector<int> shape;
};

struct Mat {
    Format format = BF16;
    int rows = 0, cols = 0;
    float scale = 1;
    int top = 0;
    const void *w = nullptr, *s = nullptr;
    bool turned = false;        // stored by column
};

struct Weights {
    std::vector<FILE *> files;
    std::vector<std::string> paths;
    std::map<std::string, Tensor> t;
    Arena &gpu;

    Weights(const std::string &dir, Arena &gpu) : gpu(gpu) {
        for (int i = 1; i <= 2; i++) {
            paths.push_back(dir + "/model-0000" + std::to_string(i) + "-of-00002.safetensors");
            FILE *f = fopen(paths.back().c_str(), "rb");
            uint64_t n;
            if (!f || fread(&n, 8, 1, f) != 1) fail("cannot open " + paths.back());
            std::string head(n, ' ');
            if (fread(head.data(), 1, n, f) != n) fail("cannot read " + paths.back());
            for (auto &[name, d] : Json::parse(head).map)
                if (name != "__metadata__") {
                    const double a = d["data_offsets"].list[0].number, b = d["data_offsets"].list[1].number;
                    t[name] = {int(files.size()), size_t(8 + n + a), size_t(b - a), d["dtype"].text, d["shape"].ints()};
                }
            files.push_back(f);
        }
    }

    const Tensor &get(const std::string &name) const {
        auto it = t.find(name);
        if (it == t.end()) fail("missing tensor " + name);
        return it->second;
    }
    Bytes read(const std::string &name) const {
        const Tensor &x = get(name);
        Bytes b(x.size);
        _fseeki64(files[x.file], x.off, SEEK_SET);
        if (fread(b.data(), 1, b.size(), files[x.file]) != b.size()) fail("cannot read " + name);
        return b;
    }
    const void *load(const std::string &name) const {
        const Bytes b = read(name);
        void *p = gpu.take(b.size());
        check(cudaMemcpy(p, b.data(), b.size(), cudaMemcpyHostToDevice));
        return p;
    }

    // The format, size and scale of a matrix, without its weights.
    Mat shape(const std::string &name) const {
        const Tensor &x = get(name + ".weight");
        Mat m;
        m.format = x.dtype == "BF16" ? BF16 : x.dtype == "U8" ? NVFP4 : MXFP8;
        m.rows = x.shape[0];
        m.cols = x.shape[1] * (m.format == NVFP4 ? 2 : 1);
        if (m.format == NVFP4) memcpy(&m.scale, read(name + ".weight_scale_2").data(), 4);
        if (m.format == MXFP8) for (unsigned char s : read(name + ".weight_scale")) m.top = std::max(m.top, int(s));
        return m;
    }
    Mat mat(const std::string &name) const {
        Mat m = shape(name);
        m.w = load(name + ".weight");
        if (m.format != BF16) m.s = load(name + ".weight_scale");
        return m;
    }
    void *lend(const std::string &name) const {         // to be freed soon
        const Bytes b = read(name);
        void *p;
        check(cudaMalloc(&p, b.size()));
        check(cudaMemcpy(p, b.data(), b.size(), cudaMemcpyHostToDevice));
        return p;
    }
    // The same, but stored by column.
    Mat turned(const std::string &name) const {
        Mat m = shape(name);
        if (m.rows != WIDTH || m.cols != FFN) fail(name + " has an unexpected shape");
        void *w = lend(name + ".weight"), *s = lend(name + ".weight_scale");
        char *w_out = gpu.take(get(name + ".weight").size), *s_out = gpu.take(get(name + ".weight_scale").size);
        turn(m.format, m.rows, m.cols, w, s, w_out, s_out);
        check(cudaFree(w));
        check(cudaFree(s));
        m.w = w_out; m.s = s_out; m.turned = true;
        return m;
    }
    Vec vec(const std::string &name) const {
        const Bytes b = read(name);
        Vec v(b.size() / 2);
        for (size_t i = 0; i < v.size(); i++) v[i] = bf16(((const uint16_t *)b.data())[i]);
        return v;
    }

    // W x + b on the CPU, only used at load for the small conditioning matrices.
    Vec affine(const std::string &name, const Vec &x) const {
        static const float two[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
        const Mat m = shape(name);
        const Bytes w = read(name + ".weight"), s = m.format == BF16 ? Bytes() : read(name + ".weight_scale");
        Vec y = vec(name + ".bias");
        for (int r = 0; r < m.rows; r++) {
            double sum = 0;
            for (int c = 0; c < m.cols; c++) {
                const size_t i = size_t(r) * m.cols + c;
                float v;
                if (m.format == BF16) v = bf16(((const uint16_t *)w.data())[i]);
                else if (m.format == MXFP8) v = e4m3(w[i]) * ldexpf(1, s[i / 32] - 127);
                else {
                    const int n = i & 1 ? w[i / 2] >> 4 : w[i / 2] & 15;
                    v = (n & 8 ? -two[n & 7] : two[n & 7]) * e4m3(s[i / 16]) * m.scale;
                }
                sum += v * x[c];
            }
            y[r] += float(sum);
        }
        return y;
    }

    // Maps a tensor's file. Only the pages that are read take up memory.
    const uint8_t *map(const std::string &name) const {
        const Tensor &x = get(name);
        HANDLE f = CreateFileA(paths[x.file].c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
        HANDLE m = f == INVALID_HANDLE_VALUE ? nullptr : CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
        const uint8_t *p = m ? (const uint8_t *)MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0) : nullptr;
        if (!p) fail("cannot map " + paths[x.file]);
        return p + x.off;
    }
};

// ---------- the model ----------

struct Layer {
    char kind;  // 'G'DP, 'M'LP or 'A'ttention
    Vec norm;
    Mat up, down, q, k, v, o, z, a, b, ad_down, ad_up;
    const float *conv, *rate, *bias, *gnorm;
};

struct Engine {
    Arena gpu;
    Weights w;
    int loops, ctx, pos = 0;
    size_t block = 0;                                       // bytes in a block of the KV cache, for all layers
    std::vector<char *> past;                               // its blocks
    std::vector<Layer> layers;
    std::vector<std::pair<float *, size_t>> states;         // the recurrent state, to be cleared for each new text
    const uint16_t *words;                                  // the embedding table, in a mapped file
    uint16_t *embedded;                                     // the rows of this pass, where the GPU can read them
    int cores;
    const uint8_t *exact_head, *exact_steps;                // the output head's exact weights and scales, in a mapped file
    float *seen;                                            // the last hidden states, where the CPU can read them
    Rivals *rivals;                                         // the words that could have the highest score, where the CPU can read them
    float *hin, *u, *x, *h, *z, *ga, *gb, *o, *state, *rows, *logits;
    unsigned char *live;                                    // which outputs of the MLP's first matrix are not zero
    float *scratch;                                         // adapter, then MLP, attention or GDP, then loop projection
    void *halves;                                           // the latest matrix input, split for the tensor cores
    float *aux;                                             // MLP partial sums or GDP key products and gates
    const float *split_from = nullptr;                      // and which one that is
    std::vector<Op> ops;
    Op *on_gpu;
    int body, ready, early, end;                            // body, notes, three guesses, all guesses
    Pass previous{};                                        // resume drafting before starting the next pass
    std::vector<std::pair<std::string, std::pair<int, float *>>> marks;     // for tracing: a name, the next operation, a result

    Engine(const std::string &dir, int loops, int ctx) : w(dir, gpu), loops(loops), ctx(ctx) {
        if (ctx > BLOCKS * PAST) fail("the context can be at most " + std::to_string(BLOCKS * PAST));
        const size_t T = CHUNK;
        for (float **p : {&hin, &u, &x, &h, &z, &o, &state}) *p = gpu.floats(T * WIDTH);
        scratch = gpu.floats(T * std::max(FFN, CONV));
        ga = gpu.floats(T * VHEADS); gb = gpu.floats(T * STEPS * VHEADS);
        halves = gpu.floats(T * FFN + T);
        live = (unsigned char *)gpu.take(FFN / ROWS);
        rows = gpu.floats(DEPTHS * SCORED * WIDTH); logits = gpu.floats(size_t(SCORED) * VOCAB);
        check(cudaMallocHost(&embedded, T * WIDTH * 2));
        check(cudaDeviceGetAttribute(&cores, cudaDevAttrMultiProcessorCount, 0));
        aux = gpu.floats(std::max(size_t(cores) * SCORED * WIDTH, T * (KHEADS * 12 + VHEADS * 4)));
        check(cudaMallocHost(&seen, SCORED * WIDTH * 4));
        check(cudaMallocHost(&rivals, SCORED * cores * sizeof(Rivals)));
        if (profile) check(cudaMallocHost(&times, 4096 * 8));
        words = (const uint16_t *)w.map("model.embed_tokens.weight");
        load_guesser();
        load_layers(dir);
        record();
        on_gpu = (Op *)gpu.take(ops.size() * sizeof(Op));
        check(cudaMemcpy(on_gpu, ops.data(), ops.size() * sizeof(Op), cudaMemcpyHostToDevice));
        // The same for brief prompts, which cut the large matrices into pieces and then add those up, see tiles(). The pieces
        // lie in the second half of the split inputs, which only longer prompts need.
        for (int n = 0; n < body; n++) {
            brief.push_back(ops[n]);
            if (ops[n].kind != MAT || !ops[n].halves || ops[n].rows < WIDTH || ops[n].cols < WIDTH || !ops[n].wait || !ops[n - 1].wait) continue;
            brief.back().kept = (char *)halves + size_t(CHUNK) * FFN * 2;
            brief.push_back(brief.back());
            brief.back().in = nullptr;
        }
        brief_on_gpu = (Op *)gpu.take(brief.size() * sizeof(Op));
        check(cudaMemcpy(brief_on_gpu, brief.data(), brief.size() * sizeof(Op), cudaMemcpyHostToDevice));
    }
    static constexpr int BRIEF = 64;    // from here on, whole rows come out even enough
    static_assert(BRIEF <= CHUNK / 2);
    std::vector<Op> brief;
    Op *brief_on_gpu;
    void launch_body(const Pass &p, bool finish) {      // the profile only knows the normal list
        if (p.tokens > FEW && p.tokens <= BRIEF && !profile) launch(brief_on_gpu, brief.data(), 0, int(brief.size()), p, finish);
        else launch(on_gpu, ops.data(), 0, body, p, finish);
    }

    static constexpr int BINS = 12;
    float edges[GUESSES][BINS - 1], chance[GUESSES][BINS];  // how often a guess is right, by how sure the guesser is
    std::vector<int> known;                                 // the token of each row of the guesser's E and U
    Guesser guesser;
    int *next;                                              // in a prompt, the token after each one
    int noted = 0;                                          // where its notes start
    const Guesser *guesser_on_gpu;

    void load_guesser() {
        char exe[MAX_PATH];
        GetModuleFileNameA(nullptr, exe, MAX_PATH);
        const std::string path = std::string(exe).substr(0, std::string(exe).find_last_of("\\/")) + "/../src/guesser.bin";
        FILE *f = fopen(path.c_str(), "rb");
        if (!f) fail("cannot open " + path);
        auto take = [&](void *to, size_t size) { if (fread(to, 1, size, f) != size) fail("cannot read " + path); };
        auto load = [&](size_t size) {
            Bytes b(size);
            take(b.data(), size);
            char *p = gpu.take(size + 4 * RANK);    // the kernel may read a few rows too far
            check(cudaMemcpy(p, b.data(), size, cudaMemcpyHostToDevice));
            return p;
        };
        int head[5];        // width, words, hidden layer, layers, and whether each guess has weights of its own
        take(head, sizeof head);
        if (head[0] != RANK || head[2] != THOUGHTS || head[3] != DEEP) fail("unexpected guesser.bin");
        const int n = guesser.vocab = head[1];
        take(edges, sizeof edges);
        take(chance, sizeof chance);
        known.resize(n);
        take(known.data(), n * 4);
        std::vector<int> row(VOCAB, -1);
        for (int i = 0; i < n; i++) row[known[i]] = i;
        int *p = (int *)gpu.take(VOCAB * 4);
        check(cudaMemcpy(p, row.data(), VOCAB * 4, cudaMemcpyHostToDevice));
        guesser.row_of = p;
        auto matrix = [&](size_t rows, size_t cols, bool scale_cols = false) {
            Bytes8 m = {};
            m.row = (const float *)load(rows * 4);
            if (scale_cols) m.col = (const float *)load(cols * 4);
            m.q = (const signed char *)load(rows * cols);
            return m;
        };
        guesser.V = matrix(RANK, DEPTHS * WIDTH, true);
        guesser.E = matrix(n, RANK);
        guesser.U = matrix(n, RANK);
        const int kinds = head[4] ? int(GUESSES) : 1;
        for (int i = 0; i + 1 < GUESSES; i++) guesser.A[i] = i < kinds ? matrix(RANK, RANK) : guesser.A[0];
        for (int i = 0; i < GUESSES; i++)
            for (int l = 0; l < DEEP; l++) {
                Thinker &t = guesser.layer[i][l];
                if (i >= kinds) { t = guesser.layer[0][l]; continue; }
                t.Q = matrix(RANK, RANK); t.O = matrix(RANK, RANK);
                t.C = matrix(THOUGHTS, RANK); t.D = matrix(THOUGHTS, RANK);     // D by column
            }
        for (Notes &m : guesser.notes) {
            m.K = matrix(RANK, RANK); m.X = matrix(RANK, RANK);
            m.keys = gpu.floats(NOTES * RANK); m.values = gpu.floats(NOTES * RANK);
        }
        fclose(f);
        guesser.hidden = rows;
        guesser.best = (const Best *)gpu.take(SCORED * cores * sizeof(Best));
        guesser.a = gpu.floats(SCORED * RANK); guesser.z = gpu.floats(RANK);
        guesser.part = gpu.floats(size_t(cores) * RANK);
        guesser.early = gpu.floats(CHUNK * RANK);
        guesser.q = gpu.floats(SCORED * RANK); guesser.o = gpu.floats(RANK); guesser.found = gpu.floats(size_t(cores) * (RANK / HEADS + 2));
        check(cudaMallocHost(&next, CHUNK * 4));
        guesser.odds = (Odds *)gpu.take(GUESSES * cores * sizeof(Odds));
        check(cudaMallocHost(&guesser.seen, GUESSES * cores * sizeof(Odds)));
        // The head computes all possible rows. The drafter resumes from one of them.
        // Only the inputs from the head need an offset. The rest is single-row scratch.
        Guesser views[SCORED];
        for (int i = 0; i < SCORED; i++) {
            views[i] = guesser;
            views[i].best += i * cores;
            views[i].a += i * RANK;
            views[i].q += i * RANK;
        }
        guesser_on_gpu = (const Guesser *)gpu.take(sizeof views);
        check(cudaMemcpy((void *)guesser_on_gpu, views, sizeof views, cudaMemcpyHostToDevice));
    }

    void load_layers(const std::string &dir) {
        FILE *f = fopen((dir + "/config.json").c_str(), "rb");
        if (!f) fail("cannot open config.json");
        std::string text(1 << 20, 0);
        text.resize(fread(text.data(), 1, text.size(), f));
        fclose(f);
        const Json config = Json::parse(text);
        const auto &types = config["layer_types"].list;
        if (types.size() != kLayers) fail("unexpected config.json");
        for (int i = 0; i < kLayers; i++) {
            const std::string p = "model.layers." + std::to_string(i) + ".", m = p + "mixer.";
            Layer l{};
            l.kind = types[i].text == "mlp" ? 'M' : types[i].text == "full_attention" ? 'A' : 'G';
            l.norm = w.vec(p + "norm.weight");
            if (l.kind == 'M') {
                l.up = w.mat(m + "up_proj");
                l.down = w.turned(m + "down_proj");
            } else {
                l.q = w.mat(m + "q_proj");
                l.k = w.mat(m + "k_proj");
                l.v = w.mat(m + "v_proj");
                l.o = w.mat(m + (l.kind == 'A' ? "o_proj" : "out_proj"));
            }
            if (l.kind == 'G') {
                l.z = w.mat(m + "z_proj");
                l.a = w.mat(m + "a_proj");
                l.b = w.mat(m + "b_proj");
                l.conv = gpu.upload(w.vec(m + "conv1d.weight"));
                Vec rate = w.vec(m + "A_log");
                for (float &r : rate) r = expf(r);
                l.rate = gpu.upload(rate);
                l.bias = gpu.upload(w.vec(m + "dt_bias"));
                l.gnorm = gpu.upload(w.vec(m + "norm.weight"));
            }
            if (i >= kInput) {
                l.ad_down = w.mat(p + "loop_conditioning.down_proj");
                l.ad_up = w.mat(p + "loop_conditioning.up_proj");
            }
            layers.push_back(l);
        }
    }

    // ----- recording a pass -----

    Op &add(Kind kind, const float *in, void *out) {
        Op op{};
        op.kind = kind;
        op.in = in;
        op.out = out;
        op.wait = true;
        ops.push_back(op);
        if (out == split_from) split_from = nullptr;
        return ops.back();
    }

    // Prepares a matrix input for the tensor cores, unless it already is.
    void split(const float *in, int stride, int cols) {
        if (split_from == in) return;
        Op &op = add(SPLIT, in, halves);
        op.cols = cols; op.in_stride = stride;
        split_from = in;
    }

    Op &mat(const Mat &m, const float *in, int in_stride, float *out, int out_stride, const float *mul = nullptr, const float *plus = nullptr) {
        const bool tensor = m.format != BF16 && m.rows != VOCAB;
        if (tensor) split(in, in_stride, m.cols);
        Op &op = add(MAT, in, out);
        op.halves = tensor ? halves : nullptr;
        op.format = m.format; op.turned = m.turned; op.rows = m.rows; op.cols = m.cols; op.scale = m.scale; op.top = m.top; op.w = m.w; op.s = m.s;
        op.in_stride = in_stride; op.out_stride = out_stride; op.mul = mul; op.add = plus;
        // The bytes that memory has to deliver, and something for the arithmetic. 0.6 was the fastest.
        const float bytes = m.format == NVFP4 ? 0.5625f : m.format == MXFP8 ? 1.03125f : 2;
        op.part.work = op.part.all = m.rows * m.cols * (bytes + 0.6f);
        return op;
    }

    // Operations recorded inside together() must not depend on each other. Only the last one is waited for. Those with few
    // rows go first, because their warps wait for each other.
    template <typename F> void together(F record_all) {
        const size_t from = ops.size();
        record_all();
        for (size_t i = from; i + 1 < ops.size(); i++) ops[i].wait = false;
        float all = 0;
        for (size_t i = from; i < ops.size(); i++) { ops[i].part.before = all; all += ops[i].part.work; }
        for (size_t i = from; i < ops.size(); i++) ops[i].part.all = all;
    }

    float *zeroed(size_t n) {
        float *p = gpu.floats(n);
        states.push_back({p, n * 4});
        return p;
    }

    // One layer, reading from and adding to io. c is the loop's conditioning vector, or null in the input block.
    void layer(int i, float *io, const Vec *c) {
        const Layer &l = layers[i];
        Vec scale = l.norm;
        const float *gate = nullptr, *shift = nullptr, *ad_gate = nullptr;
        if (c) {
            const std::string p = "model.layers." + std::to_string(i) + ".loop_conditioning.";
            Vec g = w.affine(p + "gamma_head", *c), y = w.affine(p + "gate_head", *c);
            for (int j = 0; j < WIDTH; j++) { scale[j] *= 1 + g[j]; y[j] += 1; }
            shift = gpu.upload(w.affine(p + "beta_head", *c));
            gate = gpu.upload(y);
            ad_gate = gpu.upload(w.affine(p + "adapter_gate", *c));
        }
        Op &n = add(NORM, io, h);
        n.mul = gpu.upload(scale); n.add = shift;
        if (c) {
            mat(l.ad_down, h, WIDTH, scratch, 256, ad_gate);
            mat(l.ad_up, scratch, 256, h, WIDTH, nullptr, h);
        }
        if (l.kind == 'M') {
            Op &up = mat(l.up, h, WIDTH, scratch, FFN);
            up.relu2 = true; up.live = live;
            Op &down = mat(l.down, scratch, FFN, io, WIDTH, gate, io);
            down.live = live; down.state = aux;
            Op &sum = add(GATHER, aux, io);
            sum.out_stride = WIDTH; sum.mul = gate; sum.add = io;
        } else if (l.kind == 'A') {
            float *kv = scratch, *vv = scratch + CHUNK * 1024, *out = scratch + CHUNK * 2048;
            const size_t keys = block, values = keys + PAST * KVHEADS * HDIM * 2;
            block = values + PAST * KVHEADS * HDIM * 2;
            split(h, WIDTH, WIDTH);
            together([&] {
                mat(l.k, h, WIDTH, kv, 1024);
                mat(l.v, h, WIDTH, vv, 1024);
                mat(l.q, h, WIDTH, o, WIDTH);
            });
            together([&] { add(KV_STORE, kv, nullptr).keys = keys; add(KV_STORE, vv, nullptr).keys = values; });
            Op &a = add(ATTENTION, o, out);
            a.keys = keys; a.values = values;
            mat(l.o, out, WIDTH, io, WIDTH, gate, io);
        } else {
            split(h, WIDTH, WIDTH);
            together([&] {
                mat(l.a, h, WIDTH, ga, VHEADS);
                mat(l.b, h, WIDTH, gb, STEPS * VHEADS);
                mat(l.k, h, WIDTH, scratch + 9216, CONV);
                mat(l.q, h, WIDTH, scratch + 10752, CONV);
                mat(l.v, h, WIDTH, scratch, CONV);
                mat(l.z, h, WIDTH, z, WIDTH);
            });
            Op &conv = add(CONVOLVE, nullptr, scratch);
            conv.w = l.conv; conv.state = zeroed(RING * CONV);
            Op &r = add(RELATE, scratch, aux);
            r.in2 = ga; r.in3 = gb; r.mul = l.rate; r.add = l.bias;
            Op &g = add(GDP, scratch, o);
            g.halves = aux;
            g.in2 = ga; g.in3 = gb; g.mul = l.rate; g.add = l.bias; g.state = zeroed(VHEADS * VDIM * KDIM);
            float *kept = gpu.floats(FEW * (CONV + VHEADS + STEPS * VHEADS));
            g.kept = kept;
            together([&] {
                Op &keep = add(KEEP, scratch, kept);
                keep.in2 = ga; keep.in3 = gb;
                add(GATE, z, o).mul = l.gnorm;
            });
            mat(l.o, o, WIDTH, io, WIDTH, gate, io);
        }
    }

    Vec condition(int k) {
        Vec e(512);
        const float v[2] = {float(k + 1) / loops, std::min(loops, 4) / 4.0f};
        for (int j = 0; j < 2; j++)
            for (int i = 0; i < 128; i++) {
                const double a = 100.0 * v[j] * pow(100.0, -i / 128.0);
                e[j * 256 + i] = float(cos(a));
                e[j * 256 + 128 + i] = float(sin(a));
            }
        Vec y = w.affine("model.loop_conditioner.mlp.0", e);
        for (float &f : y) f = f / (1 + expf(-f));
        return w.affine("model.loop_conditioner.mlp.2", y);
    }

    void mark(const std::string &name, float *result) { marks.push_back({name, {int(ops.size()), result}}); }

    void record() {
        const std::string seam = "model.loop_seam.";
        add(EMBED, (const float *)embedded, hin);
        mark("embed", hin);
        for (int i = 0; i < kInput; i++) { layer(i, hin, nullptr); mark("in" + std::to_string(i), hin); }
        Vec alpha = w.vec("model.state_update.base_alpha_raw"), entry = w.vec(seam + "entry_norm.weight"), c;
        for (float &a : alpha) a = log1pf(expf(a));
        const Mat upd = w.mat("model.state_update.proj");
        const float *upd_bias = gpu.upload(w.vec("model.state_update.proj.bias"));
        for (int k = 0; k < loops; k++) {
            c = condition(k);
            Vec g = w.affine(seam + "exit_gate", c), a = w.affine(seam + "entry_gamma", c);
            for (int j = 0; j < WIDTH; j++) { g[j] = (g[j] + (k == 0)) * alpha[j]; a[j] = (1 + a[j]) * entry[j]; }
            add(ADD, k ? state : hin, u).in2 = hin;
            if (k == 0) {
                add(ADD, u, x);
                add(ADD, hin, state);
            } else {
                Op &n = add(NORM, u, x);
                n.mul = gpu.upload(a); n.add = gpu.upload(w.affine(seam + "entry_beta", c));
                n.in2 = hin; n.mix = gpu.upload(w.affine(seam + "input_mix", c));
            }
            for (int i = kInput; i < kInput + kLoop; i++) {
                layer(i, x, &c);
                mark("loop" + std::to_string(k) + "." + std::to_string(i), x);
            }
            mat(upd, u, WIDTH, scratch, WIDTH);
            Op &up = add(UPDATE, x, state);
            up.in2 = scratch; up.add = upd_bias; up.mul = gpu.upload(g);
            mark("state" + std::to_string(k), state);
        }
        const float *ones = gpu.upload(Vec(WIDTH, 1));
        auto show_all = [&](int depth, const float *mul) {      // to the guesser, for its notes on a prompt
            Op &op = add(SHOW, state, nullptr);
            op.w = guesser_on_gpu; op.mul = mul; op.rows = depth; op.cols = depth == 1;
        };
        auto show = [&](int depth) {        // to the guesser
            show_all(depth, ones);
            Op &op = add(NORM, state, rows + depth * SCORED * WIDTH);
            op.mul = ones; op.scoring = true;
        };
        show(1);
        for (int i = kInput + kLoop; i < kLayers; i++) {
            layer(i, state, &c);
            mark("out" + std::to_string(i), state);
            if (i == kPeek) show(2);
        }
        const float *last_norm = gpu.upload(w.vec("model.norm_f.weight"));
        show_all(0, last_norm);
        add(NOTE, nullptr, nullptr).w = guesser_on_gpu;
        body = int(ops.size());
        float *spread = gpu.floats(SCORED * WIDTH);     // the same in another order
        Op &norm = add(NORM, state, rows);
        norm.mul = last_norm; norm.state = spread;
        auto guess = [&](int step) { Op &op = add(GUESS, nullptr, nullptr); op.w = guesser_on_gpu; op.rows = step; };
        together([&] {
            guess(0);
            Op &op = add(HEAD, rows, logits);
            op.in2 = spread; op.state = (void *)guesser.best;
            op.w = rough_head();
        });
        together([&] {
            Op &op = add(RIVALS, logits, rivals);
            op.in2 = rows; op.kept = seen; op.state = (void *)guesser.best;
            guess(1);
        });
        ready = int(ops.size());
        constexpr int per_guess = 5 * DEEP + 1;
        for (int i = 2; i <= 3 * per_guess; i++) guess(i);
        early = int(ops.size());
        for (int i = 3 * per_guess + 1; i <= GUESSES * per_guess; i++) guess(i);
        end = int(ops.size());
        // For the exact scores of all words. The weights are only loaded if somebody asks for those.
        add(NORM, state, rows).mul = last_norm;
        mat(w.shape("lm_head"), rows, WIDTH, logits, VOCAB);
        for (size_t i = body; i < ops.size(); i++) ops[i].scoring = true;
    }

    // ----- the output head -----

    const Rough *rough_head() {
        const size_t blocks = size_t(VOCAB) * (WIDTH / 32);
        if (w.shape("lm_head").format != MXFP8) fail("unexpected format of the output head");
        void *exact = w.lend("lm_head.weight"), *scale = w.lend("lm_head.weight_scale");
        exact_head = w.map("lm_head.weight");
        exact_steps = w.map("lm_head.weight_scale");
        Rough r;
        r.high = (uint4 *)gpu.take(blocks * 16); r.low = (unsigned *)gpu.take(blocks * 4);
        r.steps = (unsigned char *)gpu.take(blocks); r.lost = gpu.floats(VOCAB);
        round_head(exact, scale, r);
        check(cudaFree(exact));
        check(cudaFree(scale));
        Rough *p = (Rough *)gpu.take(sizeof r);
        check(cudaMemcpy(p, &r, sizeof r, cudaMemcpyHostToDevice));
        return p;
    }

    // The word with the highest exact score. The GPU lists all words that could reach a certain bar. If the winner of the
    // list does, no other word can beat it. If it doesn't, or the list was too long, look at all words.
    int best(int scored) const {
        const Rivals *r = rivals + scored * cores;
        const float *x = seen + scored * WIDTH;
        std::vector<Best> words;
        bool all = true;
        for (int i = 0; i < cores; i++) {
            words.insert(words.end(), r[i].word, r[i].word + std::min(r[i].count, int(std::size(r[i].word))));
            all &= r[i].count <= int(std::size(r[i].word));
        }
        Best top = winner(words, x);
        if (!all || top.score < r->bar) {
            Vec most(VOCAB);
            check(cudaMemcpy(most.data(), logits + size_t(scored) * VOCAB, VOCAB * 4, cudaMemcpyDeviceToHost));
            words.clear();
            for (int t = 0; t < VOCAB; t++) if (most[t] >= top.score) words.push_back({most[t], t});
            top = winner(words, x);
        }
        return top.token;
    }

    // Takes the words in the order of the highest score they could have, so that it can stop early.
    Best winner(std::vector<Best> &words, const float *x) const {
        std::sort(words.begin(), words.end(), [](const Best &a, const Best &b) { return a.score > b.score; });
        Best top = {-INFINITY, 0};
        for (const Best &b : words) {
            if (b.score < top.score) break;
            const float exact = exact_score(b.token, x);
            if (exact > top.score || (exact == top.score && b.token < top.token)) top = {exact, b.token};
        }
        return top;
    }

    float exact_score(int token, const float *x) const {
        static const Vec value = [] { Vec v(256); for (int i = 0; i < 256; i++) v[i] = e4m3(uint8_t(i)); return v; }();
        const uint8_t *row = exact_head + size_t(token) * WIDTH, *scale = exact_steps + size_t(token) * (WIDTH / 32);
        float sum = 0;
        for (int b = 0; b < WIDTH / 32; b++) {
            float part[4] = {0, 0, 0, 0};       // four sums, so that the CPU need not wait for each addition
            for (int c = b * 32; c < b * 32 + 32; c += 4)
                for (int k = 0; k < 4; k++) part[k] += value[row[c + k]] * x[c + k];
            sum += (part[0] + part[1] + part[2] + part[3]) * from_bits(uint32_t(scale[b]) << 23);
        }
        return sum;
    }

    // ----- running -----

    // Printing takes as long as starting a pass, so the words wait until the GPU is working on the next one.
    std::string words_to_print;
    void print_words() {
        if (words_to_print.empty()) return;
        fwrite(words_to_print.data(), 1, words_to_print.size(), stdout);
        fflush(stdout);
        words_to_print.clear();
    }
    void pass(const Pass &p, bool choose) {
        launch_body(p, !choose);
        print_words();
        if (choose) {
            previous = p;
            launch(on_gpu, ops.data(), body, ready, p, true, true);
        }
    }

    int replay = 0;         // how many right guesses the recurrent state still has to take in

    void reset() {
        pos = replay = 0;
        for (auto [p, size] : states) check(cudaMemsetAsync(p, 0, size));
        noted = 0;
    }

    Pass prepare(const int *ids, int T) {
        if (pos + T > ctx) fail("context is full");
        if (T > FEW && replay) fail("only a pass with a few tokens can replay guesses");
        while (int(past.size()) * PAST < pos + T) check(cudaMalloc(&past.emplace_back(), block));
        for (int t = 0; t < T; t++) memcpy(embedded + size_t(t) * WIDTH, words + size_t(ids[t]) * WIDTH, WIDTH * 2);
        Pass p{T, pos, 0, 0, std::exchange(replay, 0), T, noted, 0, next};
        std::copy(past.begin(), past.end(), p.past);
        p.times = profile ? times : nullptr;
        pos += T;
        return p;
    }

    // With DORY_PROFILE set, adds up the time of each kind of operation by the number of tokens in a pass, and prints it
    // after every request.
    // Operations that nobody waits for are counted with the next one that somebody does.
    bool profile = getenv("DORY_PROFILE") != nullptr;
    long long *times = nullptr;
    struct Spent {
        std::map<std::string, std::pair<double, int>> on;
        int passes = 0;
    };
    std::map<int, Spent> spent;

    void add_times(int tokens, int first, int last) {
        static const char *kinds[] = {"embed", "split", "", "norm", "add", "update", "conv", "gdp", "gate", "kv_store", "attention", "keep", "relate", "head", "rivals", "guess", "gather", "show", "note"};
        static const char *formats[] = {"nvfp4", "mxfp8", "bf16"};
        std::string label;
        long long from = times[first];
        for (int n = first; n < last; n++) {
            const Op &op = ops[n];
            if (op.skipped(tokens)) continue;
            label += (label.empty() ? "" : " + ") + (op.kind != MAT ? std::string(kinds[op.kind]) :
                std::string(formats[op.format]) + " " + std::to_string(op.rows) + "x" + std::to_string(op.cols));
            if (!op.wait && n + 1 < last) continue;
            auto &s = spent[tokens].on[label];
            s.first += double(times[n + 1] - from);
            s.second++;
            from = times[n + 1];
            label.clear();
        }
        if (first == 0) spent[tokens].passes++;
    }
    void report() {
        for (auto &[tokens, all] : spent) {
            std::vector<std::pair<double, std::string>> v;
            double total = 0;
            for (auto &[name, s] : all.on) {
                total += s.first;
                char line[400];
                snprintf(line, sizeof line, "%8.0f kcycles %5d x %7.0f cycles  %s", s.first / all.passes / 1e3, s.second / all.passes, s.first / s.second, name.c_str());
                v.push_back({s.first, line});
            }
            std::sort(v.rbegin(), v.rend());
            fprintf(stderr, "%d passes of %.0f kcycles for %d tokens\n", all.passes, total / all.passes / 1e3, tokens);
            for (auto &[t, line] : v) fprintf(stderr, "%5.1f%% %s\n", 100 * t / total, line.c_str());
        }
        spent.clear();
    }

    // Reads the prompt and scores its last token.
    void read_prompt(const std::vector<int> &prompt) {
        for (int at = 0, T; at < int(prompt.size()); at += T) {
            const int left = int(prompt.size()) - at;
            T = std::min<int>(CHUNK, left);
            if (left > T && left - T <= FEW) T -= FEW;      // taking notes needs more than a few tokens
            Pass p = prepare(&prompt[at], T);
            if (T > FEW) {
                p.notes = T - (left == T);
                std::copy_n(&prompt[at + 1], p.notes, next);
            }
            else p.noted = noted = pos - 1;
            p.score_from = T - 1;
            p.scored = 1;
            pass(p, at + T == int(prompt.size()));
            if (profile) add_times(T, 0, body);
        }
    }

    // Chat is opt-in; the fixed-count benchmark instantiation has no timers or stop checks.
    template<bool Chat = false>
    void generate(const std::vector<int> &prompt, int n, const std::vector<int> &stop_ids = {}) {
        std::chrono::steady_clock::time_point start;
        if constexpr (Chat) start = std::chrono::steady_clock::now();
        reset();
        read_prompt(prompt);
        if constexpr (Chat) {
            // read_prompt finishes the last-token GPU logits before CPU winner selection.
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            printf("{\"prefill\": true, \"prompt_tokens\": %zu, \"seconds\": %.9f}\n", prompt.size(), seconds);
            fflush(stdout);
        }
        bool stopped = false;
        std::vector<int> text = prompt;
        auto say = [&](int token) {
            words_to_print += "{\"token\": " + std::to_string(token) + "}\n";
            text.push_back(token);
            n--;
            if constexpr (Chat) stopped = std::find(stop_ids.begin(), stop_ids.end(), token) != stop_ids.end();
            if (n == 0 || stopped) print_words();       // there is no next pass
        };
        say(best(0));
        if constexpr (Chat) if (stopped) return;
        int right = 0;          // the row of the last pass that chose the latest token
        while (n > 0) {
            std::vector<int> ids = {text.back()};
            draft(text, right, std::min({n, ctx - pos, int(FEW)}) - 1, ids);
            const int T = int(ids.size());
            Pass p = prepare(ids.data(), T);
            p.scored = T;
            p.stored = 1;
            pass(p, true);
            if (profile) add_times(T, 0, ready);
            for (right = 0;; right++) {
                say(best(right));
                if constexpr (Chat) if (stopped) return; // no speculative tail is emitted
                if (right + 1 >= T || ids[right + 1] != text.back()) break;
            }
            pos -= T - 1 - right;
            replay = right;
        }
    }

    // Adds up to `room` guesses of the next words. There are two sources: the guesser, and copying on from the latest
    // earlier place where the last 3 tokens occurred, or the last 2. Compare expected accepted guesses with the
    // extra verification time in tokens (3 times the fractional overhead measured in 031). The first token and its
    // cost are common to every choice. The model checks every guess, so guesses affect speed but never the answer.
    void draft(const std::vector<int> &text, int row, int room, std::vector<int> &ids) {
        if (!room) return;
        Pass chosen = previous;
        chosen.pos += previous.score_from;
        chosen.noted = std::max(previous.noted, chosen.pos + previous.scored - RECALL);
        chosen.score_from = row;
        chosen.tokens = chosen.scored = 1;
        launch(on_gpu, ops.data(), ready, early, chosen, true, true);
        if (profile) add_times(previous.tokens, ready, early);
        static constexpr float extra_cost[] = {0.09f, 0.15f, 0.21f, 1.29f, 1.38f, 1.41f, 1.47f};
        static_assert(std::size(extra_cost) == GUESSES);
        int words[GUESSES];
        float sure[GUESSES];
        int count = 3;
        for (int g = 0; g < count; g++) {
            const Odds *o = guesser.seen + g * cores, *top = std::max_element(o, o + cores, [](auto &a, auto &b) { return a.top < b.top; });
            float sum = 0;
            for (int i = 0; i < cores; i++) sum += o[i].sum * expf(o[i].top - top->top);
            words[g] = known[top->row];
            sure[g] = chance[g][std::upper_bound(edges[g], edges[g] + BINS - 1, 1 / sum) - edges[g]];
            if (g == 2 && room > 3 && sure[0] * sure[1] * sure[2] >= 0.55f) {
                launch(on_gpu, ops.data(), early, end, chosen, true, true);
                if (profile) add_times(previous.tokens, early, end);
                count = GUESSES;
            }
        }
        std::vector<int> pick;
        float most = 0;
        auto consider = [&](const int *guess, int count, auto chance_of) {
            float all_right = 1, expected = 0;
            for (int i = 0; i < std::min(room, count); i++) {
                expected += all_right *= chance_of(i);
                if (const float gain = expected - extra_cost[i]; gain > most) {
                    most = gain;
                    pick.assign(guess, guess + i + 1);
                }
            }
        };
        consider(words, count, [&](int i) { return sure[i]; });
        [&] {
            for (size_t len = 3; len >= 2; len--)
                for (size_t at = text.size() - 1; at >= len; at--) {    // `at` is where the copy would start
                    if (!std::equal(text.end() - len, text.end(), text.begin() + (at - len))) continue;
                    const float wrong = (len == 3 ? 0.4f : 0.65f) * (text[at] == words[0] ? 1 - sure[0] : 1);
                    return consider(&text[at], int(text.size() - at), [&](int i) { return i ? 0.85f : 1 - wrong; });
                }
        }();
        ids.insert(ids.end(), pick.begin(), pick.end());
    }

    static FILE *create(const std::string &path) {
        FILE *f = fopen(path.c_str(), "wb");
        if (!f) fail("cannot write " + path);
        return f;
    }
    static void write(FILE *f, const float *from, size_t n) {
        Vec v(n);
        check(cudaMemcpy(v.data(), from, n * 4, cudaMemcpyDeviceToHost));
        fwrite(v.data(), 4, n, f);
    }

    void write_logits(const std::vector<int> &prompt, const std::vector<int> &want, const std::string &path) {
        FILE *f = create(path);
        if (!ops.back().w) {
            const Mat head = w.mat("lm_head");
            ops.back().w = head.w; ops.back().s = head.s;
            check(cudaMemcpy(on_gpu + ops.size() - 1, &ops.back(), sizeof(Op), cudaMemcpyHostToDevice));
        }
        reset();
        size_t next = 0;
        for (int at = 0, T; at < int(prompt.size()); at += T) {
            T = std::min<int>(CHUNK, int(prompt.size()) - at);
            Pass p = prepare(&prompt[at], T);
            launch_body(p, true);
            for (; next < want.size() && want[next] < at + T; next++) {
                p.score_from = want[next] - at;
                p.scored = 1;
                launch(on_gpu, ops.data(), end, int(ops.size()), p, true);
                write(f, logits, VOCAB);
            }
        }
        fclose(f);
    }

    // Writes the result of every layer, for tools/compare_trace.py.
    void trace(const std::vector<int> &prompt, const std::string &dir) {
        reset();
        const Pass p = prepare(prompt.data(), int(prompt.size()));
        int from = 0;
        for (auto &[name, m] : marks) {
            launch(on_gpu, ops.data(), from, m.first, p, true);
            from = m.first;
            FILE *f = create(dir + "/" + name + ".f32");
            write(f, m.second, prompt.size() * WIDTH);
            fclose(f);
        }
        std::vector<int> all(prompt.size());
        for (size_t i = 0; i < all.size(); i++) all[i] = int(i);
        write_logits(prompt, all, dir + "/logits.f32");
    }
};

int main(int argc, char **argv) {
    std::map<std::string, std::string> opt;
    for (int i = 1; i + 1 < argc; i += 2) opt[argv[i]] = argv[i + 1];
    check(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
    check(cudaDeviceSetLimit(cudaLimitStackSize, 0));   // CUDA would reserve 1 KB for each of 94,208 threads. It adds what a kernel needs
    Engine engine(opt["--model"], std::stoi(opt["--loops"]), std::stoi(opt["--ctx"]));
    const bool chat = opt["--chat"] == "1";
    puts(chat ? "{\"ready\": true, \"chat_v1\": true}" : "{\"ready\": true}");
    fflush(stdout);
    for (std::string line; std::getline(std::cin, line);) {
        const Json r = Json::parse(line);
        const std::string &op = r["op"].text;
        if (chat && op == "chat_generate") {
            if (!r["prompt"].is_array || !r["stop_ids"].is_array) fail("invalid chat token arrays");
            for (const Json &j : r["prompt"].list)
                if (!j.is_number || !std::isfinite(j.number) || std::floor(j.number) != j.number || j.number < 0 || j.number >= VOCAB)
                    fail("invalid prompt token");
        }
        const std::vector<int> prompt = r["prompt"].ints();
        if (prompt.empty()) fail("empty prompt");
        if (op == "generate") engine.generate(prompt, int(r["n"].number));
        else if (chat && op == "chat_generate") {
            const double n = r["n"].number;
            if (!r["n"].is_number || !std::isfinite(n) || n < 1 || std::floor(n) != n ||
                double(prompt.size()) + n > engine.ctx) fail("chat generation exceeds context or has invalid n");
            const auto valid_id = [](const Json &j) {
                return j.is_number && std::isfinite(j.number) && std::floor(j.number) == j.number &&
                       j.number >= 0 && j.number < VOCAB;
            };
            for (const Json &j : r["stop_ids"].list) if (!valid_id(j)) fail("invalid stop token");
            engine.generate<true>(prompt, int(n), r["stop_ids"].ints());
        }
        else if (op == "logits") engine.write_logits(prompt, r["positions"].ints(), r["out"].text);
        else if (op == "trace") engine.trace(prompt, r["dir"].text);
        else fail("unknown op");
        if (engine.profile) engine.report();
        puts("{\"done\": true}");
        fflush(stdout);
    }
}
