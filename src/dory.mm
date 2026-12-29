// Dory2.0 engine: loads the weights, precomputes the loop conditioning, and queues kernels on the GPU.
// The maths is in docs/MODEL.md, the JSON contract with the judge in SPEC.md section 7.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "shared.h"

static const char kSource[] = {
#embed "shared.h"
    , '\n',
#embed "kernels.metal"
    , 0};

constexpr uint kLayers = 52, kInput = 14, kLoop = 24, kVocab = 131072, kChunk = 256, kLogitRows = 16, kFfn = 12288;

[[noreturn]] static void fail(const std::string &why) {
    fprintf(stderr, "dory: %s\n", why.c_str());
    exit(1);
}

typedef std::vector<float> Vec;

// ---------- weights ----------

struct Buf {
    id<MTLBuffer> b = nil;
    size_t off = 0;
    Buf at(size_t floats) const { return {b, off + floats * 4}; }
    float *f() const { return (float *)((char *)b.contents + off); }
};

enum Format { NVFP4, MXFP8, BF16 };

struct Mat {
    Format fmt = BF16;
    uint rows = 0, cols = 0;
    bool by_column = false;
    Buf w, s;
    float scale2 = 1;
};

struct Tensor {
    int shard;
    size_t off, size;
    std::string dtype;
    std::vector<uint> shape;
};

static float bf16(uint16_t v) {
    uint32_t u = uint32_t(v) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static float e4m3(uint8_t b) {
    int e = (b >> 3) & 15, m = b & 7;
    float v = e ? ldexpf(1 + m / 8.0f, e - 7) : ldexpf(m / 8.0f, -6);
    return b & 128 ? -v : v;
}

struct Weights {
    id<MTLDevice> dev;
    std::vector<uint8_t *> base;
    std::vector<size_t> length;
    std::map<std::string, Tensor> t;
    mutable std::map<std::string, Buf> views;

    // Maps a file, so that it is read straight from the page cache.
    static uint8_t *map(const std::string &path, size_t &len) {
        int fd = open(path.c_str(), O_RDONLY);
        struct stat st;
        if (fd < 0 || fstat(fd, &st)) fail("cannot open " + path);
        const size_t page = getpagesize();
        len = (st.st_size + page - 1) / page * page;
        void *p = mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) fail("cannot map " + path);
        close(fd);
        return (uint8_t *)p;
    }

    // Lets the GPU read mapped memory in place. It makes the whole buffer resident, so map no more than it needs.
    id<MTLBuffer> share(uint8_t *p, size_t len) const {
        id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:p length:len options:MTLResourceStorageModeShared deallocator:nil];
        if (!b) fail("cannot give the GPU a mapped file");
        return b;
    }

    void open_all(const std::string &dir) {
        for (int i = 1; i <= 2; i++) {
            size_t len;
            uint8_t *p = map(dir + "/model-0000" + std::to_string(i) + "-of-00002.safetensors", len);
            uint64_t n;
            memcpy(&n, p, 8);
            NSData *json = [NSData dataWithBytesNoCopy:(char *)p + 8 length:n freeWhenDone:NO];
            NSDictionary *head = [NSJSONSerialization JSONObjectWithData:json options:0 error:nil];
            for (NSString *name in head) {
                if ([name isEqualToString:@"__metadata__"]) continue;
                NSDictionary *d = head[name];
                size_t a = [d[@"data_offsets"][0] unsignedLongLongValue], b = [d[@"data_offsets"][1] unsignedLongLongValue];
                Tensor x{int(base.size()), 8 + n + a, b - a, [d[@"dtype"] UTF8String], {}};
                for (NSNumber *k in d[@"shape"]) x.shape.push_back(k.unsignedIntValue);
                t[name.UTF8String] = x;
            }
            base.push_back(p);
            length.push_back(len);
        }
    }

    // Maps a file of rearranged weights, writing it first if it does not exist yet.
    template <typename Fn>
    std::pair<id<MTLBuffer>, uint8_t *> repacked(const std::string &path, size_t size, Fn fill) const {
        struct stat st;
        if (stat(path.c_str(), &st) || size_t(st.st_size) != size) {
            fprintf(stderr, "dory: writing %s, once\n", path.c_str());
            mkdir(path.substr(0, path.rfind('/')).c_str(), 0755);
            std::vector<uint8_t> out(size);
            fill(out.data());
            const std::string tmp = path + "." + std::to_string(getpid());
            FILE *f = fopen(tmp.c_str(), "wb");
            if (!f || fwrite(out.data(), 1, size, f) != size || fclose(f) || rename(tmp.c_str(), path.c_str())) fail("cannot write " + path);
        }
        size_t len;
        uint8_t *p = map(path, len);
        return {share(p, len), p};
    }

    // Moves matrices to a file that stores them by column.
    void store_by_column(const std::vector<Mat *> &mats, const std::string &dir) {
        std::vector<size_t> at;
        size_t size = 0;
        for (Mat *m : mats) {
            at.push_back(size);
            const size_t n = size_t(m->rows) * m->cols;
            size += m->fmt == NVFP4 ? n / 2 + n / 16 : n + n / 32;
        }
        const auto [file, p] = repacked(dir + "/by_column.bin", size, [&](uint8_t *out) {
            for (size_t i = 0; i < mats.size(); i++) transpose(*mats[i], out + at[i]);
        });
        for (size_t i = 0; i < mats.size(); i++) {
            Mat &m = *mats[i];
            std::erase_if(views, [&](auto &v) { return v.second.b == m.w.b || v.second.b == m.s.b; });
            m.w = {file, at[i]};
            m.s = {file, at[i] + size_t(m.rows) * m.cols / (m.fmt == NVFP4 ? 2 : 1)};
            m.by_column = true;
        }
    }

    static void transpose(const Mat &m, uint8_t *out) {
        const uint8_t *w = (uint8_t *)m.w.b.contents + m.w.off, *s = (uint8_t *)m.s.b.contents + m.s.off;
        const uint rows = m.rows, cols = m.cols, share = m.fmt == NVFP4 ? 16 : 32;
        const bool four = m.fmt == NVFP4;
        uint8_t *scales = out + size_t(rows) * cols / (four ? 2 : 1);
        dispatch_apply(cols / share, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t block) {
            for (uint r = 0; r < rows; r++) {
                scales[block * rows + r] = s[size_t(r) * (cols / share) + block];
                for (size_t c = block * share; c < (block + 1) * share; c++) {
                    const size_t from = size_t(r) * cols + c, to = c * rows + r;
                    if (four) out[to / 2] |= (w[from / 2] >> (from % 2 * 4) & 15) << (to % 2 * 4);
                    else out[to] = w[from];
                }
            }
        });
    }

    const Tensor &get(const std::string &name) const {
        auto it = t.find(name);
        if (it == t.end()) fail("missing tensor " + name);
        return it->second;
    }
    const uint8_t *data(const Tensor &x) const { return base[x.shard] + x.off; }

    // A GPU buffer over the pages of one tensor.
    Buf view(const std::string &name) const {
        auto it = views.find(name);
        if (it != views.end()) return it->second;
        const Tensor &x = get(name);
        const size_t page = getpagesize(), start = x.off / page * page, end = (x.off + x.size + page - 1) / page * page;
        id<MTLBuffer> b = share(base[x.shard] + start, end - start);
        return views[name] = {b, x.off - start};
    }

    // Drops the pages of everything the GPU has no view of, such as matrices that were only needed while loading.
    void drop_unused() {
        const size_t page = getpagesize();
        std::vector<std::vector<bool>> used;
        for (size_t len : length) used.emplace_back(len / page);
        for (auto &[name, v] : views) {
            const Tensor &x = get(name);
            for (size_t p = x.off / page; p <= (x.off + x.size - 1) / page; p++) used[x.shard][p] = true;
        }
        for (size_t s = 0; s < used.size(); s++)
            for (size_t p = 0, q; p < used[s].size(); p = q) {
                for (q = p; q < used[s].size() && used[s][q] == used[s][p]; q++) {}
                if (!used[s][p]) msync(base[s] + p * page, (q - p) * page, MS_INVALIDATE);
            }
    }

    Mat mat(const std::string &name) const {
        const Tensor &x = get(name + ".weight");
        Mat m;
        m.rows = x.shape[0];
        m.w = m.s = view(name + ".weight");
        if (x.dtype == "BF16") {
            m.cols = x.shape[1];
            return m;
        }
        m.s = view(name + ".weight_scale");
        m.fmt = x.dtype == "U8" ? NVFP4 : MXFP8;
        m.cols = x.shape[1] * (m.fmt == NVFP4 ? 2 : 1);
        if (m.fmt == NVFP4) memcpy(&m.scale2, data(get(name + ".weight_scale_2")), 4);
        return m;
    }

    Vec vec(const std::string &name) const {
        const Tensor &x = get(name);
        const uint16_t *p = (const uint16_t *)data(x);
        Vec v(x.size / 2);
        for (size_t i = 0; i < v.size(); i++) v[i] = bf16(p[i]);
        return v;
    }

    // W x + b on the CPU, only used once at load for the small conditioning matrices.
    Vec affine(const std::string &name, const Vec &x) const {
        static const float two[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
        const Tensor &t = get(name + ".weight");
        const uint rows = t.shape[0], cols = x.size();
        Vec y = vec(name + ".bias");
        const uint8_t *w = data(t), *s = t.dtype == "BF16" ? nullptr : data(get(name + ".weight_scale"));
        float scale2 = 1;
        if (t.dtype == "U8") memcpy(&scale2, data(get(name + ".weight_scale_2")), 4);
        for (uint r = 0; r < rows; r++) {
            double sum = 0;
            for (uint c = 0; c < cols; c++) {
                size_t i = size_t(r) * cols + c;
                float v;
                if (!s) v = bf16(((const uint16_t *)w)[i]);
                else if (t.dtype != "U8") v = e4m3(w[i]) * ldexpf(1, s[i / 32] - 127);
                else {
                    int n = i & 1 ? w[i / 2] >> 4 : w[i / 2] & 15;
                    v = (n & 8 ? -two[n & 7] : two[n & 7]) * e4m3(s[i / 16]) * scale2;
                }
                sum += v * x[c];
            }
            y[r] += float(sum);
        }
        return y;
    }
};

// ---------- the output head ----------
// Finds the word with the highest score exactly, without computing every score exactly. A 4-bit copy of the matrix
// gives rough scores. Since |exact - rough| <= |weights lost by rounding| * |x|, most words can be ruled out.
// The limit is only useful if it is tight where x is large, so the columns are sorted by the final norm's weights,
// and the first kFine of them get a second 4-bit layer that stores most of what the first one lost.

constexpr uint kFine = 512;

struct Head {
    uint rows;
    const uint8_t *w, *s;       // the exact MXFP8 weights, read only by the CPU
    std::vector<uint> order;    // column i of the copies is column order[i] of the model
    Mat rough, fine;
    const float *lost;          // two per row: length of what is still lost, in the first kFine columns and the rest
    float table[256];

    void row(uint r, float *out) const {
        for (uint b = 0; b < WIDTH / 32; b++) {
            const float scale = ldexpf(1, s[size_t(r) * (WIDTH / 32) + b] - 127);
            for (uint c = b * 32; c < b * 32 + 32; c++) out[c] = table[w[size_t(r) * WIDTH + c]] * scale;
        }
    }

    float exact(uint r, const float *x) const {
        float v[WIDTH];
        row(r, v);
        double sum = 0;
        for (uint c = 0; c < WIDTH; c++) sum += double(v[c]) * x[c];
        return sum;
    }

    // Rounds n values to NVFP4 (16 share an E4M3 scale; tries a few scales and keeps the closest), and leaves in v
    // what was lost.
    void round(float *v, uint n, float unit, uint8_t *w4, uint8_t *s4) const {
        static const float level[8] = {0, .5, 1, 1.5, 2, 3, 4, 6}, edge[7] = {.25, .75, 1.25, 1.75, 2.5, 3.5, 5};
        for (; n; n -= 16, v += 16, w4 += 8, s4++) {
            float top = 0, best = INFINITY, rest[16];
            for (uint i = 0; i < 16; i++) top = std::max(top, fabsf(v[i]));
            for (float div : {6.0f, 5.0f, 4.4f, 4.0f}) {
                const uint code = std::clamp<long>(std::lower_bound(table, table + 127, top / div / unit) - table, 1, 126);
                const float scale = table[code] * unit;
                uint8_t q[16];
                float left[16], err = 0;
                for (uint i = 0; i < 16; i++) {
                    uint k = 0;
                    while (k < 7 && fabsf(v[i]) > edge[k] * scale) k++;
                    q[i] = k | (v[i] < 0 ? 8 : 0);
                    left[i] = v[i] - copysignf(level[k] * scale, v[i]);
                    err += left[i] * left[i];
                }
                if (err >= best) continue;
                best = err;
                *s4 = code;
                memcpy(rest, left, sizeof rest);
                for (uint i = 0; i < 8; i++) w4[i] = q[2 * i] | q[2 * i + 1] << 4;
            }
            memcpy(v, rest, sizeof rest);
        }
    }

    static float length(const float *v, uint n) {
        double sum = 0;
        for (uint i = 0; i < n; i++) sum += double(v[i]) * v[i];
        return sqrt(sum) * 1.0001;
    }

    void open(const Weights &all, const std::string &dir, const Vec &final_norm) {
        const Tensor &t = all.get("lm_head.weight");
        if (t.dtype == "U8" || t.dtype == "BF16" || t.shape[1] != WIDTH) fail("unexpected lm_head format");
        rows = t.shape[0];
        w = all.data(t);
        s = all.data(all.get("lm_head.weight_scale"));
        for (uint i = 0; i < 256; i++) table[i] = e4m3(i);
        for (uint i = 0; i < WIDTH; i++) order.push_back(i);
        std::stable_sort(order.begin(), order.end(), [&](uint a, uint b) { return fabsf(final_norm[a]) > fabsf(final_norm[b]); });
        // weights, scales, the same for the fine layer, two lengths per row, and the unit of the scales
        const size_t at[] = {0, size_t(rows) * WIDTH / 2, size_t(rows) * WIDTH / 16, size_t(rows) * kFine / 2, size_t(rows) * kFine / 16, size_t(rows) * 8};
        size_t o[6] = {};
        for (uint i = 1; i < 6; i++) o[i] = o[i - 1] + at[i];
        const size_t *off = o;
        const auto [file, p] = all.repacked(dir + "/head_rough_fine.bin", o[5] + 4, [&](uint8_t *out) {
            float top = 0;
            Vec h(WIDTH);
            for (uint r = 0; r < rows; r++) {
                row(r, h.data());
                for (float v : h) top = std::max(top, fabsf(v));
            }
            const float unit = top / 4 / table[126];
            *(float *)(out + off[5]) = unit;
            dispatch_apply(rows, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
                float h[WIDTH], v[WIDTH], *len = (float *)(out + off[4]) + r * 2;
                row(r, h);
                for (uint i = 0; i < WIDTH; i++) v[i] = h[order[i]];
                round(v, WIDTH, unit, out + r * (WIDTH / 2), out + off[1] + r * (WIDTH / 16));
                round(v, kFine, unit / 16, out + off[2] + r * (kFine / 2), out + off[3] + r * (kFine / 16));
                len[0] = length(v, kFine);
                len[1] = length(v + kFine, WIDTH - kFine);
            });
        });
        const float unit = *(const float *)(p + o[5]);
        lost = (const float *)(p + o[4]);
        rough = Mat{NVFP4, rows, WIDTH, false, {file, 0}, {file, o[1]}, unit};
        fine = Mat{NVFP4, rows, kFine, false, {file, o[2]}, {file, o[3]}, unit / 16};
    }

    // sorted: the final state in the copies' column order. score: rough + fine scores.
    int best(const float *sorted, const float *score) const {
        Vec original(WIDTH);
        for (uint i = 0; i < WIDTH; i++) original[order[i]] = sorted[i];
        const float *x = original.data(), a = length(sorted, kFine), b = length(sorted + kFine, WIDTH - kFine);
        const float bar = exact(std::max_element(score, score + rows) - score, x) - 0.01f;  // 0.01 covers float rounding
        std::vector<uint> left;
        for (uint r = 0; r < rows; r++)
            if (score[r] + lost[2 * r] * a + lost[2 * r + 1] * b >= bar) left.push_back(r);
        Vec value(left.size());
        const uint *ids = left.data();
        float *out = value.data();
        const size_t n = left.size(), part = 16;
        dispatch_apply((n + part - 1) / part, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) {
            for (size_t j = i * part; j < std::min(n, (i + 1) * part); j++) out[j] = exact(ids[j], x);
        });
        if (getenv("DORY_HEAD")) fprintf(stderr, "head: %zu words left\n", n);
        return left[std::max_element(value.begin(), value.end()) - value.begin()];
    }
};

// ---------- the model on the GPU ----------

struct Layer {
    char kind;  // 'G'DP, 'M'LP or 'A'ttention
    Vec norm;
    Mat up, down, q, k, v, o, z, a, b, ad_down, ad_up;
    Buf conv, rate, bias, gnorm;
};

struct Step {  // one execution of a layer: the shared block has one per loop
    uint layer;
    Buf scale, shift, gate, ad_gate;     // precomputed conditioning; empty in the input block
    Buf hist, state, kc, vc;
};

struct Engine {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    id<MTLLibrary> lib;
    std::map<std::string, id<MTLComputePipelineState>> pipes;
    Weights w;
    uint loops, ctx, pos = 0;
    std::vector<Layer> layers;
    std::vector<Step> steps;
    std::vector<Buf> state_bufs;
    Mat upd, head;
    Head shortcut;
    Buf upd_bias, final_norm, sorted_norm, seam_scale, seam_shift, seam_mix;
    std::vector<Buf> gate_alpha;
    Buf hin, u, x, h, big, mixed, z, ga, gb, o, adapter, wu, rows, logits;

    // ----- setup -----

    Buf alloc(size_t floats) {
        id<MTLBuffer> b = [dev newBufferWithLength:floats * 4 options:MTLResourceStorageModeShared];
        if (!b) fail("out of GPU memory");
        return {b, 0};
    }
    Buf upload(const Vec &v) {
        Buf b = alloc(v.size());
        memcpy(b.f(), v.data(), v.size() * 4);
        return b;
    }

    // flags are the kernels' function constants 0 to 4
    id<MTLComputePipelineState> pipe(const std::string &name, uint flags = 0) {
        std::string key = name + "/" + std::to_string(flags);
        auto it = pipes.find(key);
        if (it != pipes.end()) return it->second;
        MTLFunctionConstantValues *c = [MTLFunctionConstantValues new];
        for (uint i = 0; i < 5; i++) {
            bool on = flags >> i & 1;
            [c setConstantValue:&on type:MTLDataTypeBool atIndex:i];
        }
        NSError *e = nil;
        id<MTLFunction> f = [lib newFunctionWithName:@(name.c_str()) constantValues:c error:&e];
        id<MTLComputePipelineState> p = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!p) fail("kernel " + name + ": " + e.localizedDescription.UTF8String);
        return pipes[key] = p;
    }

    Engine(const std::string &dir, uint loops_, uint ctx_) : loops(loops_), ctx(ctx_) {
        NSError *e = nil;
        lib = [dev newLibraryWithSource:@(kSource) options:nil error:&e];
        if (!lib) fail(e.localizedDescription.UTF8String);
        w.dev = dev;
        w.open_all(dir);
        load_layers(dir);
        load_steps();
        Vec last = w.vec("model.norm_f.weight"), sorted;
        shortcut.open(w, dir + "/../repack", last);
        for (uint i : shortcut.order) sorted.push_back(last[i]);
        sorted_norm = upload(sorted);
        w.drop_unused();
        const size_t T = kChunk;
        hin = alloc(T * WIDTH); u = alloc(T * WIDTH); x = alloc(T * WIDTH); h = alloc(T * WIDTH);
        big = alloc(T * kFfn); mixed = alloc(T * CONV); z = alloc(T * WIDTH); o = alloc(T * WIDTH);
        ga = alloc(T * VHEADS); gb = alloc(T * STEPS * VHEADS); adapter = alloc(T * 256); wu = alloc(T * WIDTH);
        rows = alloc(kLogitRows * WIDTH); logits = alloc(kLogitRows * size_t(kVocab));
    }

    void load_layers(const std::string &dir) {
        NSData *json = [NSData dataWithContentsOfFile:@((dir + "/config.json").c_str())];
        NSArray *types = [NSJSONSerialization JSONObjectWithData:json options:0 error:nil][@"layer_types"];
        if (types.count != kLayers) fail("unexpected config.json");
        for (uint i = 0; i < kLayers; i++) {
            std::string p = "model.layers." + std::to_string(i) + ".", m = p + "mixer.";
            Layer l;
            NSString *type = types[i];
            l.kind = [type isEqualToString:@"mlp"] ? 'M' : [type isEqualToString:@"full_attention"] ? 'A' : 'G';
            l.norm = w.vec(p + "norm.weight");
            if (l.kind == 'M') {
                l.up = w.mat(m + "up_proj");
                l.down = w.mat(m + "down_proj");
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
                l.conv = upload(w.vec(m + "conv1d.weight"));
                Vec rate = w.vec(m + "A_log");
                for (float &r : rate) r = expf(r);
                l.rate = upload(rate);
                l.bias = upload(w.vec(m + "dt_bias"));
                l.gnorm = upload(w.vec(m + "norm.weight"));
            }
            if (i >= kInput) {
                l.ad_down = w.mat(p + "loop_conditioning.down_proj");
                l.ad_up = w.mat(p + "loop_conditioning.up_proj");
            }
            layers.push_back(l);
        }
        std::vector<Mat *> down;
        for (Layer &l : layers)
            if (l.kind == 'M') down.push_back(&l.down);
        w.store_by_column(down, dir + "/../repack");
    }

    Vec condition(uint k) {
        Vec e(512);
        const float v[2] = {float(k + 1) / loops, std::min(loops, 4u) / 4.0f};
        for (int j = 0; j < 2; j++)
            for (int i = 0; i < 128; i++) {
                double a = 100.0 * v[j] * pow(100.0, -i / 128.0);
                e[j * 256 + i] = cos(a);
                e[j * 256 + 128 + i] = sin(a);
            }
        Vec y = w.affine("model.loop_conditioner.mlp.0", e);
        for (float &f : y) f = f / (1 + expf(-f));
        return w.affine("model.loop_conditioner.mlp.2", y);
    }

    void add_step(uint i, const Vec *c) {
        Step s;
        s.layer = i;
        const Layer &l = layers[i];
        Vec scale = l.norm;
        if (c) {
            std::string p = "model.layers." + std::to_string(i) + ".loop_conditioning.";
            Vec g = w.affine(p + "gamma_head", *c), gate = w.affine(p + "gate_head", *c);
            for (uint j = 0; j < WIDTH; j++) { scale[j] *= 1 + g[j]; gate[j] += 1; }
            s.shift = upload(w.affine(p + "beta_head", *c));
            s.gate = upload(gate);
            s.ad_gate = upload(w.affine(p + "adapter_gate", *c));
        }
        s.scale = upload(scale);
        if (l.kind == 'G') {
            s.hist = alloc(3 * CONV);
            s.state = alloc(VHEADS * VDIM * KDIM);
            state_bufs.push_back(s.hist);
            state_bufs.push_back(s.state);
        } else if (l.kind == 'A') {
            s.kc = alloc(size_t(ctx) * KVHEADS * HDIM / 2);  // half precision
            s.vc = alloc(size_t(ctx) * KVHEADS * HDIM / 2);
        }
        steps.push_back(s);
    }

    void load_steps() {
        const std::string seam = "model.loop_seam.";
        for (uint i = 0; i < kInput; i++) add_step(i, nullptr);
        Vec alpha = w.vec("model.state_update.base_alpha_raw"), c, en = w.vec(seam + "entry_norm.weight");
        for (float &a : alpha) a = log1pf(expf(a));
        // With K=2 there is one seam between loops, so its conditioning is stored back to back per loop.
        Vec sc, sh, mx;
        for (uint k = 0; k < loops; k++) {
            c = condition(k);
            Vec g = w.affine(seam + "exit_gate", c), a = w.affine(seam + "entry_gamma", c);
            Vec b = w.affine(seam + "entry_beta", c), m = w.affine(seam + "input_mix", c);
            for (uint j = 0; j < WIDTH; j++) { g[j] = (g[j] + (k == 0)) * alpha[j]; a[j] = (1 + a[j]) * en[j]; }
            gate_alpha.push_back(upload(g));
            sc.insert(sc.end(), a.begin(), a.end());
            sh.insert(sh.end(), b.begin(), b.end());
            mx.insert(mx.end(), m.begin(), m.end());
            for (uint i = 0; i < kLoop; i++) add_step(kInput + i, &c);
        }
        seam_scale = upload(sc); seam_shift = upload(sh); seam_mix = upload(mx);
        for (uint i = kInput + kLoop; i < kLayers; i++) add_step(i, &c);
        upd = w.mat("model.state_update.proj");
        upd_bias = upload(w.vec("model.state_update.proj.bias"));
        head = w.mat("lm_head");
        final_norm = upload(w.vec("model.norm_f.weight"));
    }

    // ----- queueing work -----

    id<MTLCommandBuffer> cmd = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    bool profile = getenv("DORY_PROFILE") != nullptr;
    std::map<std::string, std::pair<double, int>> times;

    void begin() {
        cmd = [queue commandBuffer];
        enc = [cmd computeCommandEncoder];
    }
    void end() {
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) fail(cmd.error.localizedDescription.UTF8String);
    }
    void bind(uint i, const Buf &b) { [enc setBuffer:b.b offset:b.off atIndex:i]; }

    // When profiling, every kernel gets its own command buffer. That is slower overall but times each one.
    void go(const std::string &label, MTLSize grid, MTLSize group, bool groups) {
        if (groups) [enc dispatchThreadgroups:grid threadsPerThreadgroup:group];
        else [enc dispatchThreads:grid threadsPerThreadgroup:group];
        if (!profile) return;
        end();
        auto &t = times[label];
        t.first += cmd.GPUEndTime - cmd.GPUStartTime;
        t.second++;
        begin();
    }

    enum { ACT = 1, MUL = 2, ADD = 4, SHIFT = 8, MIX = 16 };

    void mat(const Mat &m, Buf in, uint in_stride, Buf out, uint out_stride, uint T, bool act = false, Buf mul = {}, Buf add = {}) {
        static const char *formats[] = {"nvfp4", "mxfp8", "bf16"};
        std::string name = std::string(T > 1 ? (m.by_column ? "matc_" : "mat_") : m.by_column ? "skip_" : "vec_") + formats[m.fmt];
        [enc setComputePipelineState:pipe(name, (act ? ACT : 0) | (mul.b ? MUL : 0) | (add.b ? ADD : 0))];
        bind(0, m.w); bind(1, m.s); bind(2, in); bind(3, out);
        MatArgs a{m.rows, m.cols, in_stride, out_stride, m.scale2};
        [enc setBytes:&a length:sizeof a atIndex:4];
        if (mul.b) bind(5, mul);
        if (add.b) bind(6, add);
        std::string label = name + " " + std::to_string(m.rows) + "x" + std::to_string(m.cols);
        if (T == 1 && m.by_column) {
            [enc setThreadgroupMemoryLength:SKIP_ROWS * SKIP_GROUPS * 4 atIndex:0];
            go(label, MTLSizeMake(m.rows / SKIP_ROWS, 1, 1), MTLSizeMake(32 * SKIP_GROUPS, 1, 1), true);
        } else if (T == 1) go(label, MTLSizeMake(m.rows / ROWS, 1, 1), MTLSizeMake(32, 1, 1), true);
        else {
            const uint groups = (T + TILE_TOKENS - 1) / TILE_TOKENS;
            [enc setThreadgroupMemoryLength:TILE_ROWS * TILE_COLS * 4 atIndex:0];
            [enc setThreadgroupMemoryLength:groups * 64 * 4 atIndex:1];
            go(label, MTLSizeMake(m.rows / TILE_ROWS, 1, 1), MTLSizeMake(32 * groups, 1, 1), true);
        }
    }

    void norm(Buf in, Buf out, Buf scale, uint T, Buf shift = {}, Buf extra = {}, Buf mix = {}) {
        [enc setComputePipelineState:pipe("norm", (shift.b ? SHIFT : 0) | (mix.b ? MIX : 0))];
        bind(0, in); bind(1, out); bind(2, scale);
        if (shift.b) bind(3, shift);
        if (mix.b) { bind(4, extra); bind(5, mix); }
        [enc setThreadgroupMemoryLength:NORM_THREADS / 32 * 4 atIndex:0];
        go("norm", MTLSizeMake(T, 1, 1), MTLSizeMake(NORM_THREADS, 1, 1), true);
    }

    void args(uint i, uint T) {
        RunArgs r{T, pos, ctx};
        [enc setBytes:&r length:sizeof r atIndex:i];
    }

    void layer(const Step &s, Buf io, uint T) {
        const Layer &l = layers[s.layer];
        norm(io, h, s.scale, T, s.shift);
        if (s.gate.b) {
            mat(l.ad_down, h, WIDTH, adapter, 256, T, false, s.ad_gate);
            mat(l.ad_up, adapter, 256, h, WIDTH, T, false, {}, h);
        }
        if (l.kind == 'M') {
            mat(l.up, h, WIDTH, big, kFfn, T, true);
            mat(l.down, big, kFfn, io, WIDTH, T, false, s.gate, io);
        } else if (l.kind == 'A') {
            Buf kv = big, vv = big.at(kChunk * 1024), out = big.at(kChunk * 2048);
            mat(l.q, h, WIDTH, o, WIDTH, T);
            mat(l.k, h, WIDTH, kv, 1024, T);
            mat(l.v, h, WIDTH, vv, 1024, T);
            for (int i = 0; i < 2; i++) {
                [enc setComputePipelineState:pipe("kv_store")];
                bind(0, i ? vv : kv); bind(1, i ? s.vc : s.kc); args(2, T);
                go("kv_store", MTLSizeMake(1024, T, 1), MTLSizeMake(32, 1, 1), false);
            }
            [enc setComputePipelineState:pipe("attention")];
            bind(0, o); bind(1, s.kc); bind(2, s.vc); bind(3, out); args(4, T);
            go("attention", MTLSizeMake(QHEADS, T, 1), MTLSizeMake(32, 1, 1), true);
            mat(l.o, out, WIDTH, io, WIDTH, T, false, s.gate, io);
        } else {
            mat(l.v, h, WIDTH, mixed, CONV, T);
            mat(l.k, h, WIDTH, mixed.at(9216), CONV, T);
            mat(l.q, h, WIDTH, mixed.at(10752), CONV, T);
            mat(l.z, h, WIDTH, z, WIDTH, T);
            mat(l.a, h, WIDTH, ga, VHEADS, T);
            mat(l.b, h, WIDTH, gb, STEPS * VHEADS, T);
            [enc setComputePipelineState:pipe("conv")];
            bind(0, mixed); bind(1, s.hist); bind(2, l.conv); args(3, T);
            go("conv", MTLSizeMake(CONV, 1, 1), MTLSizeMake(32, 1, 1), false);
            [enc setComputePipelineState:pipe("gdp")];
            bind(0, mixed); bind(1, ga); bind(2, gb); bind(3, l.rate); bind(4, l.bias); bind(5, s.state); bind(6, o); args(7, T);
            go("gdp", MTLSizeMake(VHEADS, 1, 1), MTLSizeMake(32, 1, 1), true);
            [enc setComputePipelineState:pipe("gdp_gate")];
            bind(0, o); bind(1, z); bind(2, l.gnorm);
            go("gdp_gate", MTLSizeMake(8, T, 1), MTLSizeMake(32, 1, 1), true);
            mat(l.o, o, WIDTH, io, WIDTH, T, false, s.gate, io);
        }
    }

    void sum(Buf a, Buf b, Buf out, uint T) {
        [enc setComputePipelineState:pipe("add")];
        bind(0, a); bind(1, b); bind(2, out);
        go("add", MTLSizeMake(T * WIDTH, 1, 1), MTLSizeMake(32, 1, 1), false);
    }

    typedef std::function<void(const std::string &, Buf)> Watch;

    void embed(const int *ids, uint T) {
        const Tensor &e = w.get("model.embed_tokens.weight");
        const uint16_t *table = (const uint16_t *)w.data(e);
        for (uint t = 0; t < T; t++)
            for (uint i = 0; i < WIDTH; i++) hin.f()[t * WIDTH + i] = bf16(table[size_t(ids[t]) * WIDTH + i]);
    }

    // Runs up to kChunk tokens. The final hidden states end up in `u`, which holds the loop state by then.
    void forward(const int *ids, uint T, const Watch &watch = nullptr) {
        if (pos + T > ctx) fail("context is full");
        embed(ids, T);
        if (watch) watch("embed", hin);
        auto see = [&](const std::string &n, Buf b) {
            if (watch) { end(); watch(n, b); begin(); }
        };
        begin();
        uint n = 0;
        for (; n < kInput; n++) {
            layer(steps[n], hin, T);
            see("in" + std::to_string(n), hin);
        }
        Buf state = hin, in = u, cur = x;
        for (uint k = 0; k < loops; k++) {
            sum(state, hin, in, T);
            if (k == 0) sum(in, zero(), cur, T);
            else norm(in, cur, seam_scale.at(k * WIDTH), T, seam_shift.at(k * WIDTH), hin, seam_mix.at(k * WIDTH));
            for (uint i = 0; i < kLoop; i++, n++) {
                layer(steps[n], cur, T);
                see("loop" + std::to_string(k) + "." + std::to_string(kInput + i), cur);
            }
            mat(upd, in, WIDTH, wu, WIDTH, T);
            if (k == 0) {  // keep the input block's result, the loops still need it
                sum(hin, zero(), loop_state(), T);
                state = loop_state();
            }
            [enc setComputePipelineState:pipe("update")];
            bind(0, state); bind(1, cur); bind(2, wu); bind(3, upd_bias); bind(4, gate_alpha[k]);
            go("update", MTLSizeMake(WIDTH, T, 1), MTLSizeMake(32, 1, 1), false);
            see("state" + std::to_string(k), state);
        }
        for (; n < steps.size(); n++) {
            layer(steps[n], state, T);
            see("out" + std::to_string(steps[n].layer), state);
        }
        end();
        pos += T;
    }

    Buf zero_buf, state_buf;
    Buf zero() { return zero_buf.b ? zero_buf : zero_buf = alloc(kChunk * WIDTH); }
    Buf loop_state() { return state_buf.b ? state_buf : state_buf = alloc(kChunk * WIDTH); }

    // Scores up to kLogitRows hidden states that the caller has copied into `rows`.
    void score(uint n) {
        begin();
        norm(rows, rows, final_norm, n);
        mat(head, rows, WIDTH, logits, kVocab, n);
        end();
    }
    void take_row(uint from, uint to) { memcpy(rows.at(to * WIDTH).f(), loop_state().at(from * WIDTH).f(), WIDTH * 4); }

    void reset() {
        pos = 0;
        for (Buf &b : state_bufs) memset(b.b.contents, 0, b.b.length);
    }

    int best() {
        const Vec x(rows.f(), rows.f() + WIDTH);
        for (uint i = 0; i < WIDTH; i++) rows.f()[i] = x[shortcut.order[i]];
        begin();
        norm(rows, rows, sorted_norm, 1);
        mat(shortcut.rough, rows, WIDTH, logits, kVocab, 1);
        mat(shortcut.fine, rows, WIDTH, logits, kVocab, 1, false, {}, logits);
        end();
        return shortcut.best(rows.f(), logits.f());
    }

    // ----- commands -----

    void generate(const std::vector<int> &prompt, uint n) {
        reset();
        for (uint at = 0, T; at < prompt.size(); at += T) {
            T = std::min<uint>(kChunk, prompt.size() - at);
            forward(&prompt[at], T);
            if (at + T == prompt.size()) take_row(T - 1, 0);
        }
        if (profile) times.clear();
        for (uint i = 0; i < n; i++) {
            int token = best();
            printf("{\"token\": %d}\n", token);
            fflush(stdout);
            if (i + 1 == n) break;
            forward(&token, 1);
            take_row(0, 0);
        }
    }

    void write_logits(const std::vector<int> &prompt, const std::vector<uint> &want, const char *path) {
        FILE *f = fopen(path, "wb");
        if (!f) fail(std::string("cannot write ") + path);
        reset();
        uint next = 0;
        for (uint at = 0, T; at < prompt.size(); at += T) {
            T = std::min<uint>(kChunk, prompt.size() - at);
            forward(&prompt[at], T);
            while (next < want.size() && want[next] < at + T) {
                uint n = 0;
                for (; n < kLogitRows && next < want.size() && want[next] < at + T; n++) take_row(want[next++] - at, n);
                score(n);
                fwrite(logits.f(), 4, size_t(n) * kVocab, f);
            }
        }
        fclose(f);
    }

    void trace(const std::vector<int> &prompt, const std::string &dir) {
        reset();
        const uint T = prompt.size();
        auto save = [&](const std::string &name, Buf b) {
            FILE *f = fopen((dir + "/" + name + ".f32").c_str(), "wb");
            fwrite(b.f(), 4, size_t(T) * WIDTH, f);
            fclose(f);
        };
        forward(prompt.data(), T, save);
        std::vector<uint> all(T);
        for (uint i = 0; i < T; i++) all[i] = i;
        write_logits(prompt, all, (dir + "/logits.f32").c_str());
    }

    void report() {
        std::vector<std::pair<double, std::string>> v;
        double total = 0;
        for (auto &[name, t] : times) { v.push_back({t.first, name + "  x" + std::to_string(t.second)}); total += t.first; }
        std::sort(v.rbegin(), v.rend());
        for (auto &[s, name] : v) fprintf(stderr, "%6.1f%%  %8.2f ms  %s\n", 100 * s / total, s * 1e3, name.c_str());
    }
};

static std::vector<int> ints(NSArray *a) {
    std::vector<int> v;
    for (NSNumber *n in a) v.push_back(n.intValue);
    return v;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        std::map<std::string, std::string> opt;
        for (int i = 1; i + 1 < argc; i += 2) opt[argv[i]] = argv[i + 1];
        Engine engine(opt["--model"], std::stoi(opt["--loops"]), std::stoi(opt["--ctx"]));
        puts("{\"ready\": true}");
        fflush(stdout);
        char *line = nullptr;
        size_t cap = 0;
        ssize_t len;
        while ((len = getline(&line, &cap, stdin)) > 0) {
            @autoreleasepool {
                NSDictionary *r = [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytes:line length:len] options:0 error:nil];
                NSString *op = r[@"op"];
                std::vector<int> prompt = ints(r[@"prompt"]);
                if (prompt.empty()) fail("empty prompt");
                if ([op isEqualToString:@"generate"]) engine.generate(prompt, [r[@"n"] unsignedIntValue]);
                else if ([op isEqualToString:@"logits"]) {
                    std::vector<int> p = ints(r[@"positions"]);
                    engine.write_logits(prompt, std::vector<uint>(p.begin(), p.end()), [r[@"out"] UTF8String]);
                } else if ([op isEqualToString:@"trace"]) engine.trace(prompt, [r[@"dir"] UTF8String]);
                else fail("unknown op");
                if (engine.profile) engine.report();
                puts("{\"done\": true}");
                fflush(stdout);
            }
        }
    }
}
