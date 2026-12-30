// Dory2.0 engine: loads the weights, precomputes the loop conditioning, and queues kernels on the GPU.
// The maths is in docs/MODEL.md, the JSON contract with the judge in SPEC.md section 7.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "guesser.h"
#include "shared.h"

static const char kSource[] = {
#embed "shared.h"
    , '\n',
#embed "kernels.metal"
    , 0};

static const unsigned char kGuesser[] = {
#embed "guesser.bin"
};

constexpr uint kLayers = 52, kInput = 14, kLoop = 24, kVocab = 131072, kChunk = 256, kLogitRows = DRAFT, kFfn = 12288;
constexpr uint kPeek = 44;      // the guesser reads the state after this layer, the one after the last loop and the final one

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

enum Format { NVFP4, MXFP8, BF16, FIVE, INT8 };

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
    id<MTLBuffer> repacked(const std::string &path, size_t size, const std::function<void(uint8_t *)> &fill) const {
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
        return share(p, len);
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
        id<MTLBuffer> file = repacked(dir + "/by_column.bin", size, [&](uint8_t *out) {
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
// Finds the word with the highest score exactly, without computing every score exactly. The GPU scores all words with a
// 5-bit copy of the matrix. The copy lost something of every row, and by the Cauchy-Schwarz inequality that changes a
// score by at most |lost| * |x|. So the CPU reads the exact rows of only those words that could still win.

struct Head {
    static constexpr uint BLOCK = 32, BYTES = 20;    // weights that share a scale, and what they take in the copy
    Mat rough;
    const float *lost;                  // the length of what each row lost
    const uint8_t *w;                   // the exact MXFP8 weights
    const uint8_t *scales;              // of the copy, a byte per block. They contain the exact ones: see step()
    float value[256];

    // A scale byte of the copy: the exact block's scale in four bits (they are all powers of two, and few), and in the
    // other four the size of the copy's levels, 8 to 30 times that. So an exact row takes one read from disk, not two.
    static float step(uint8_t b) { return ldexpf(8 + (b & 7), (HEAD_SCALE + (b >> 4) - 127) + (b >> 3 & 1)); }
    static float exact_scale(uint8_t b) { return ldexpf(1, HEAD_SCALE + (b >> 4) - 127); }

    void row(uint r, float *out) const {
        for (uint b = 0; b < WIDTH / BLOCK; b++) {
            const float scale = exact_scale(scales[size_t(r) * (WIDTH / BLOCK) + b]);
            for (uint c = b * BLOCK; c < (b + 1) * BLOCK; c++) out[c] = value[w[size_t(r) * WIDTH + c]] * scale;
        }
    }

    float exact(uint r, const float *x) const {
        float v[WIDTH], sum = 0;
        row(r, v);
        for (uint c = 0; c < WIDTH; c++) sum += v[c] * x[c];
        return sum;
    }

    static float length(const float *v) {
        double sum = 0;
        for (uint i = 0; i < WIDTH; i++) sum += double(v[i]) * v[i];
        return sqrt(sum) * 1.0001;
    }

    // Rounds a block to 32 even levels and returns the squared error. Tries every step size: cutting off a few large
    // weights can cost less than rounding all of them coarsely. The upper bits of the scale byte are given.
    static float pack(const float *v, uint8_t *out, uint8_t *scale_byte) {
        float least = INFINITY;
        const uint8_t exact = *scale_byte;
        for (uint code = exact; code < exact + 16u; code++) {
            const float scale = step(code);
            float error = 0;
            uint8_t q[BLOCK];
            for (uint i = 0; i < BLOCK; i++) {
                q[i] = uint8_t(std::clamp(v[i] / scale + 16, 0.0f, 31.0f));
                const float e = v[i] - scale * (q[i] - 15.5f);
                error += e * e;
            }
            if (error >= least) continue;
            least = error;
            *scale_byte = code;
            memset(out, 0, BYTES);
            for (uint i = 0; i < BLOCK; i++) {      // groups of four weights, one in each byte of a uint
                const uint group = i / 4, byte = i % 4;
                out[group / 2 * 4 + byte] |= (q[i] >> 1) << (group % 2 * 4);
                out[BLOCK / 2 + byte] |= (q[i] & 1) << group;
            }
        }
        return least;
    }

    void open(const Weights &all, const std::string &path) {
        const Tensor &t = all.get("lm_head.weight");
        if (t.dtype == "U8" || t.dtype == "BF16" || t.shape[1] != WIDTH) fail("unexpected lm_head format");
        w = all.data(t);
        const uint8_t *s = all.data(all.get("lm_head.weight_scale"));
        for (uint i = 0; i < 256; i++) value[i] = e4m3(i);
        const size_t rows = t.shape[0], blocks = uint(WIDTH) / BLOCK, at = rows * blocks * BYTES, lengths = at + rows * blocks;
        id<MTLBuffer> file = all.repacked(path, lengths + rows * 4, [&](uint8_t *out) {
            scales = out + at;
            for (size_t i = 0; i < rows * blocks; i++) {
                if (s[i] < HEAD_SCALE || s[i] > HEAD_SCALE + 15) fail("unexpected lm_head scale");
                out[at + i] = uint8_t((s[i] - HEAD_SCALE) << 4);
            }
            dispatch_apply(rows, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
                float v[WIDTH];
                double error = 0;
                row(r, v);
                for (size_t b = 0; b < blocks; b++) error += pack(v + b * BLOCK, out + (r * blocks + b) * BYTES, out + at + r * blocks + b);
                ((float *)(out + lengths))[r] = sqrt(error) * 1.0001;
            });
        });
        rough = Mat{FIVE, uint(rows), WIDTH, false, {file, 0}, {file, at}};
        scales = (const uint8_t *)file.contents + at;
        lost = (const float *)((const uint8_t *)file.contents + lengths);
        madvise((void *)(w - uintptr_t(w) % getpagesize()), t.size, MADV_RANDOM);     // else a row brings its neighbours into memory
    }

    static constexpr float SLACK = 0.005f;      // far more than the rounding of the sums can add up to

    // The words that can have the highest exact score, given the rough scores and the state x that they come from.
    struct Doubt {
        std::vector<uint> left;
        Vec most, x;        // the highest exact score each can have, and the state
        uint likely;        // the one with the highest rough score
        bool close;         // another one comes near it
    };
    Doubt contenders(const float *score, const float *x) const {
        const float far = length(x);
        // The best rough score minus its limit is certain, so any word that cannot reach it is out.
        const uint n = rough.rows, step = 16;
        float32x4_t most[4] = {vdupq_n_f32(-INFINITY), vdupq_n_f32(-INFINITY), vdupq_n_f32(-INFINITY), vdupq_n_f32(-INFINITY)};
        for (uint r = 0; r < n; r += step)
            for (uint k = 0; k < 4; k++)
                most[k] = vmaxq_f32(most[k], vfmsq_n_f32(vld1q_f32(score + r + k * 4), vld1q_f32(lost + r + k * 4), far));
        const float sure = vmaxvq_f32(vmaxq_f32(vmaxq_f32(most[0], most[1]), vmaxq_f32(most[2], most[3]))) - SLACK;
        const float32x4_t bar4 = vdupq_n_f32(sure);
        Doubt d{};
        for (uint r = 0; r < n; r += step) {
            uint32x4_t any = vdupq_n_u32(0);
            for (uint k = 0; k < 4; k++)
                any = vorrq_u32(any, vcgeq_f32(vfmaq_n_f32(vld1q_f32(score + r + k * 4), vld1q_f32(lost + r + k * 4), far), bar4));
            if (vmaxvq_u32(any))
                for (uint i = r; i < r + step; i++)
                    if (score[i] + lost[i] * far >= sure) d.left.push_back(i);
        }
        d.likely = *std::max_element(d.left.begin(), d.left.end(), [&](uint a, uint b) { return score[a] < score[b]; });
        if (d.left.size() == 1) return d;               // proven without reading a single exact row
        // What a row lost adds up like noise, to about 1/55 of its limit (the square root of WIDTH). A tenth is a safe lead.
        for (uint r : d.left) {
            d.most.push_back(score[r] + lost[r] * far);
            d.close |= r != d.likely && score[d.likely] - score[r] < lost[r] * far / 10;
        }
        d.x.assign(x, x + WIDTH);
        return d;
    }

    // Reads exact rows to find the winner.
    int settle(const Doubt &d) const {
        if (d.left.size() == 1) return d.likely;
        const float *x = d.x.data(), bar = exact(d.likely, x) - SLACK;
        std::vector<uint> left;
        for (size_t i = 0; i < d.left.size(); i++)
            if (d.most[i] >= bar) left.push_back(d.left[i]);
        Vec value(left.size());
        const uint *ids = left.data();
        float *out = value.data();
        dispatch_apply(left.size(), dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) { out[i] = exact(ids[i], x); });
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

constexpr size_t kPast = KVHEADS * HDIM * 2;     // bytes that attention keeps per token for its keys, and again for its values

struct Step {  // one execution of a layer: the shared block has one per loop
    uint layer;
    Buf scale, shift, gate, ad_gate;     // precomputed conditioning; empty in the input block
    Buf hist, state, kc, vc;
    uint8_t *keys = nullptr, *values = nullptr;     // the addresses behind kc and vc
    Buf mixed, ga, gb;                   // the state's inputs while guesses are being checked
};

struct Engine {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    id<MTLLibrary> lib;
    std::map<std::string, id<MTLComputePipelineState>> pipes;
    Weights w;
    uint loops, ctx, pos = 0, room = 0;  // room: past tokens that attention has memory for
    Guesser guesser{kGuesser};
    std::vector<Layer> layers;
    std::vector<Step> steps;
    std::vector<Buf> state_bufs;
    Mat upd;
    Head head;
    Buf upd_bias, final_norm, seam_scale, seam_shift, seam_mix;
    std::vector<Buf> gate_alpha;
    Buf live;                            // the columns that matter in a matrix with many zero inputs: how many, which, and their inputs
    Buf shares;                          // what each share of them adds to the result
    Buf hin, u, x, h, big, mixed, z, ga, gb, o, adapter, wu, loop_state, rows, logits;
    Mat eye[Guesser::DEPTHS];            // the guesser's matrix V: the part for each hidden state that it reads,
    Buf eye_in[Guesser::DEPTHS], eye_out; // the scales of its columns and rows,
    Buf seen;                            // and V h for each token of the pass

    // ----- setup -----

    Buf alloc(size_t floats) {
        id<MTLBuffer> b = [dev newBufferWithLength:floats * 4 options:MTLResourceStorageModeShared];
        if (!b) fail("out of GPU memory");
        return {b, 0};
    }
    static uint8_t *reserve(size_t len) {
        void *p = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) fail("cannot reserve addresses");
        return (uint8_t *)p;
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
        head.open(w, dir + "/../repack/head.bin");
        w.drop_unused();
        const size_t T = kChunk;
        hin = alloc(T * WIDTH); u = alloc(T * WIDTH); x = alloc(T * WIDTH); h = alloc(T * WIDTH);
        live = alloc(4 + kFfn / 2 + DRAFT * kFfn); shares = alloc(SHARES * DRAFT * WIDTH);
        big = alloc(T * kFfn); z = alloc(T * WIDTH); o = alloc(T * WIDTH);
        mixed = big; ga = big.at(T * CONV); gb = ga.at(T * VHEADS);      // never needed at the same time as the MLP's `big`
        static_assert(CONV + VHEADS + STEPS * VHEADS <= kFfn);
        adapter = alloc(T * 256); wu = alloc(T * WIDTH); loop_state = alloc(T * WIDTH);
        rows = alloc(kLogitRows * WIDTH); logits = alloc(kLogitRows * size_t(kVocab));
        open_eyes();
    }

    void open_eyes() {
        const uint rank = guesser.head.rank;
        const Guesser::Matrix &V = guesser.V;
        seen = alloc(kChunk * size_t(rank));
        eye_out = upload(V.row);
        for (uint d = 0; d < Guesser::DEPTHS; d++) {
            Vec scale(V.col.begin() + d * WIDTH, V.col.begin() + (d + 1) * WIDTH);
            if (d == 0) for (uint i = 0; i < WIDTH; i++) scale[i] *= final_norm.f()[i];
            eye_in[d] = upload(scale);
            Buf w = alloc(size_t(rank) * WIDTH / 4);
            for (uint r = 0; r < rank; r++) memcpy((int8_t *)w.f() + r * WIDTH, V.q + r * V.cols + d * WIDTH, WIDTH);
            eye[d] = Mat{INT8, rank, WIDTH, false, w, w};
        }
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
            s.hist = alloc(RING * CONV);
            s.mixed = alloc(DRAFT * CONV);
            s.ga = alloc(DRAFT * VHEADS);
            s.gb = alloc(DRAFT * STEPS * VHEADS);
            s.state = alloc(VHEADS * VDIM * KDIM);
            state_bufs.push_back(s.hist);
            state_bufs.push_back(s.state);
        } else if (l.kind == 'A') {
            s.keys = reserve(ctx * kPast);
            s.values = reserve(ctx * kPast);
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
        final_norm = upload(w.vec("model.norm_f.weight"));
    }

    // ----- queueing work -----

    id<MTLCommandBuffer> cmd = nil, early = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    bool profile = getenv("DORY_PROFILE") != nullptr;
    std::map<std::string, std::pair<double, int>> times;

    void begin() {
        cmd = [queue commandBuffer];
        enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    }
    // Sends what is queued so far, so that the GPU can start while the CPU queues the rest.
    void flush() {
        [enc endEncoding];
        [cmd commit];
        early = cmd;
        begin();
    }
    // `meanwhile` is work for the CPU while the GPU is busy.
    void end(const std::function<void()> &meanwhile = nullptr) {
        [enc endEncoding];
        [cmd commit];
        if (meanwhile) meanwhile();
        [cmd waitUntilCompleted];
        for (id<MTLCommandBuffer> c : {early, cmd})
            if (c.error) fail(c.error.localizedDescription.UTF8String);
        early = nil;
    }
    void bind(uint i, const Buf &b) { [enc setBuffer:b.b offset:b.off atIndex:i]; }

    // Kernels run one after another, except those queued inside together(), which must not depend on each other.
    bool overlap = false;
    void barrier() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
    template <typename Fn> void together(Fn queue_all) {
        overlap = true;
        queue_all();
        overlap = false;
        barrier();
    }

    // When profiling, every kernel gets its own command buffer. That is slower overall but times each one.
    void go(const std::string &label, MTLSize grid, MTLSize group, bool groups) {
        if (groups) [enc dispatchThreadgroups:grid threadsPerThreadgroup:group];
        else [enc dispatchThreads:grid threadsPerThreadgroup:group];
        if (!overlap) barrier();
        if (!profile) return;
        end();
        auto &t = times[label];
        t.first += cmd.GPUEndTime - cmd.GPUStartTime;
        t.second++;
        begin();
    }

    enum { ACT = 1, MUL = 2, ADD = 4, SHIFT = 8, MIX = 16 };

    // For a few tokens with many zeros: lists the columns that matter, multiplies equal shares of them, and adds those up.
    void skip(const Mat &m, Buf in, Buf out, uint T, const MatArgs &a, const std::string &name, const std::string &wide, uint finishing, Buf mul, Buf add) {
        const Buf column = live.at(4), input = live.at(4 + kFfn / 2);
        [enc setComputePipelineState:pipe("list" + wide)];
        bind(0, in); bind(1, live); bind(2, column); bind(3, input);
        [enc setBytes:&a length:sizeof a atIndex:4];
        [enc setBytes:&T length:4 atIndex:5];
        [enc setThreadgroupMemoryLength:32 * 4 atIndex:0];
        go("list", MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1), true);
        [enc setComputePipelineState:pipe(name)];
        bind(0, m.w); bind(1, m.s); bind(2, input); bind(3, shares); bind(5, live); bind(6, column);
        go(name, MTLSizeMake(SHARES, 1, 1), MTLSizeMake(WIDTH / 8, 1, 1), true);
        [enc setComputePipelineState:pipe("gather" + wide, finishing)];
        bind(2, shares); bind(3, out);
        if (mul.b) bind(5, mul);
        if (add.b) bind(6, add);
        [enc setBytes:&T length:4 atIndex:7];
        go("gather", MTLSizeMake(WIDTH, 1, 1), MTLSizeMake(32, 1, 1), false);
    }

    void mat(const Mat &m, Buf in, uint in_stride, Buf out, uint out_stride, uint T, bool act = false, Buf mul = {}, Buf add = {}) {
        static const char *formats[] = {"nvfp4", "mxfp8", "bf16", "five", "int8"};
        const bool few = T <= DRAFT;
        const std::string wide = T == 1 ? "1" : T == 2 ? "2" : "4";    // tokens that the kernels for few tokens work on
        MatArgs a{m.rows, m.cols, in_stride, out_stride, m.scale2};
        const std::string name = std::string(m.by_column ? (few ? "skip" : "matc") : few ? "vec" : "mat") + (few ? wide : "") + "_" + formats[m.fmt];
        const uint finishing = (act ? ACT : 0) | (mul.b ? MUL : 0) | (add.b ? ADD : 0);
        if (few && m.by_column) return skip(m, in, out, T, a, name, wide, finishing, mul, add);
        [enc setComputePipelineState:pipe(name, finishing)];
        bind(0, m.w); bind(1, m.s); bind(2, in); bind(3, out);
        [enc setBytes:&a length:sizeof a atIndex:4];
        if (mul.b) bind(5, mul);
        if (add.b) bind(6, add);
        std::string label = name + " " + std::to_string(m.rows) + "x" + std::to_string(m.cols);
        if (few) go(label, MTLSizeMake(m.rows / ROWS, 1, 1), MTLSizeMake(32, 1, 1), true);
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

    // Attention remembers every token. Its memory grows with the text: the addresses are reserved for all of it, and the
    // GPU gets a longer view of them when it needs one. Nothing is copied, and pages that nobody wrote to take no memory.
    // The CPU writes to new pages first: macOS doesn't count a page as ours if only the GPU has ever touched it.
    void grow() {
        const size_t page = getpagesize(), old = room * kPast;
        room = std::min(room + kChunk, ctx);
        const size_t len = (room * kPast + page - 1) / page * page;
        for (Step &s : steps)
            if (s.keys) {
                memset(s.keys + old, 0, len - old); memset(s.values + old, 0, len - old);
                s.kc = {w.share(s.keys, len), 0}; s.vc = {w.share(s.values, len), 0};
            }
    }

    void args(uint i, uint T) {
        RunArgs r{T, pos, !checking};
        [enc setBytes:&r length:sizeof r atIndex:i];
    }

    // Passes that check guesses leave the recurrent state alone, because it could not be undone. Afterwards the first
    // `confirmed` tokens are replayed from the saved inputs, at the start of the next pass.
    bool checking = false;
    uint confirmed = 0;

    void update_state(const Layer &l, const Step &s, Buf mixed, Buf ga, Buf gb, uint T) {
        [enc setComputePipelineState:pipe("gdp")];
        bind(0, mixed); bind(1, ga); bind(2, gb); bind(3, l.rate); bind(4, l.bias); bind(5, s.state); bind(6, o); args(7, T);
        go("gdp", MTLSizeMake(VHEADS * VDIM / 8, 1, 1), MTLSizeMake(32, 1, 1), true);
    }

    void replay_confirmed() {
        if (confirmed) together([&] {
            for (const Step &s : steps)
                if (layers[s.layer].kind == 'G') update_state(layers[s.layer], s, s.mixed, s.ga, s.gb, confirmed);
        });
        confirmed = 0;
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
            together([&] {
                mat(l.q, h, WIDTH, o, WIDTH, T);
                mat(l.k, h, WIDTH, kv, 1024, T);
                mat(l.v, h, WIDTH, vv, 1024, T);
            });
            together([&] {
                for (int i = 0; i < 2; i++) {
                    [enc setComputePipelineState:pipe("kv_store")];
                    bind(0, i ? vv : kv); bind(1, i ? s.vc : s.kc); args(2, T);
                    go("kv_store", MTLSizeMake(1024, T, 1), MTLSizeMake(32, 1, 1), false);
                }
            });
            [enc setComputePipelineState:pipe("attention")];
            bind(0, o); bind(1, s.kc); bind(2, s.vc); bind(3, out); args(4, T);
            const uint groups = T <= DRAFT ? 8 : 1;  // with few tokens there are only 24 heads each to spread over the GPU
            [enc setThreadgroupMemoryLength:groups * 32 * 16 atIndex:0];
            [enc setThreadgroupMemoryLength:groups * 16 atIndex:1];
            go("attention", MTLSizeMake(QHEADS, T, 1), MTLSizeMake(32 * groups, 1, 1), true);
            mat(l.o, out, WIDTH, io, WIDTH, T, false, s.gate, io);
        } else {
            const Buf mixed = checking ? s.mixed : this->mixed, ga = checking ? s.ga : this->ga, gb = checking ? s.gb : this->gb;
            together([&] {
                mat(l.v, h, WIDTH, mixed, CONV, T);
                mat(l.k, h, WIDTH, mixed.at(9216), CONV, T);
                mat(l.q, h, WIDTH, mixed.at(10752), CONV, T);
                mat(l.a, h, WIDTH, ga, VHEADS, T);
                mat(l.b, h, WIDTH, gb, STEPS * VHEADS, T);
            });
            [enc setComputePipelineState:pipe("conv")];
            bind(0, mixed); bind(1, s.hist); bind(2, l.conv); args(3, T);
            go("conv", MTLSizeMake(CONV, 1, 1), MTLSizeMake(32, 1, 1), false);
            together([&] {
                update_state(l, s, mixed, ga, gb, T);
                mat(l.z, h, WIDTH, z, WIDTH, T);
            });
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
    // With `score_all`, the logits of all T tokens are computed in the same go, which saves a round trip to the CPU.
    void forward(const int *ids, uint T, bool check = false, bool score_all = false, const Watch &watch = nullptr,
                 const std::function<void()> &meanwhile = nullptr) {
        if (pos + T > ctx) fail("context is full");
        while (pos + T > room) grow();
        embed(ids, T);
        if (watch) watch("embed", hin);
        auto see = [&](const std::string &n, Buf b) {
            if (watch) { end(); watch(n, b); begin(); }
        };
        begin();
        checking = false;
        replay_confirmed();
        checking = check;
        // The guesser reads three states: 0 is the final one, 1 comes after the last loop, and 2 after layer kPeek.
        auto show = [&](Buf state, uint depth) {
            norm(state, h, eye_in[depth], T);
            mat(eye[depth], h, WIDTH, seen, guesser.head.rank, T, false, eye_out, depth == 1 ? Buf{} : seen);
        };
        uint n = 0;
        for (; n < kInput; n++) {
            layer(steps[n], hin, T);
            if (n == 0 && !profile) flush();
            see("in" + std::to_string(n), hin);
        }
        Buf state = hin, in = u, cur = x;
        for (uint k = 0; k < loops; k++) {
            sum(state, hin, in, T);
            if (k == 0) sum(state, hin, cur, T);
            else norm(in, cur, seam_scale.at(k * WIDTH), T, seam_shift.at(k * WIDTH), hin, seam_mix.at(k * WIDTH));
            for (uint i = 0; i < kLoop; i++, n++) {
                layer(steps[n], cur, T);
                see("loop" + std::to_string(k) + "." + std::to_string(kInput + i), cur);
            }
            mat(upd, in, WIDTH, wu, WIDTH, T);
            [enc setComputePipelineState:pipe("update")];
            bind(0, state); bind(1, cur); bind(2, wu); bind(3, upd_bias); bind(4, gate_alpha[k]);
            bind(5, state = loop_state);         // not in place: the loops still need the input block's result
            go("update", MTLSizeMake(WIDTH, T, 1), MTLSizeMake(32, 1, 1), false);
            see("state" + std::to_string(k), state);
            if (k == loops - 1) show(state, 1);
        }
        for (; n < steps.size(); n++) {
            layer(steps[n], state, T);
            see("out" + std::to_string(steps[n].layer), state);
            if (steps[n].layer == kPeek) show(state, 2);
        }
        show(state, 0);
        if (score_all) queue_head(state, T);
        end(meanwhile);
        checking = false;
        pos += T;
    }


    // Scores up to kLogitRows hidden states that the caller has copied into `rows`.
    void score(uint n, bool exact = false) {
        begin();
        queue_head(rows, n, exact);
        end();
    }
    void queue_head(Buf from, uint n, bool exact = false) {
        norm(from, rows, final_norm, n);
        mat(exact ? w.mat("lm_head") : head.rough, rows, WIDTH, logits, kVocab, n);
    }
    // What the guesser saw of the states that chose a word from this row.
    Vec sight(uint row) const {
        const float *x = seen.at(row * guesser.head.rank).f();
        return Vec(x, x + guesser.head.rank);
    }
    void take_row(uint from, uint to) { memcpy(rows.at(to * WIDTH).f(), loop_state.at(from * WIDTH).f(), WIDTH * 4); }

    void reset() {
        pos = confirmed = 0;
        for (Buf &b : state_bufs) memset(b.b.contents, 0, b.b.length);
    }

    Head::Doubt contenders(uint row) const {
        return head.contenders(logits.f() + size_t(row) * kVocab, rows.at(row * WIDTH).f());
    }

    // ----- commands -----

    template<bool Chat = false>
    void generate(const std::vector<int> &prompt, uint n, const std::vector<int> &stop_ids = {}) {
        std::chrono::steady_clock::time_point start;
        if constexpr (Chat) start = std::chrono::steady_clock::now();
        reset();
        for (uint at = 0, T; at < prompt.size(); at += T) {
            T = std::min<uint>(kChunk, prompt.size() - at);
            forward(&prompt[at], T);
            if (at + T == prompt.size()) take_row(T - 1, 0);
            // The guesser makes a note on every word, except those that it will have forgotten by the end of the prompt.
            const size_t from = std::max<size_t>(at + 1, prompt.size() > Guesser::NOTES ? prompt.size() - Guesser::NOTES : 0);
            const size_t to = std::min<size_t>(at + T + 1, prompt.size());
            if (from < to) dispatch_apply(to - from, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) {
                guesser.note(from + i, seen.at((from + i - 1 - at) * guesser.head.rank).f(), prompt[from + i]);
            });
        }
        if (profile) times.clear();
        score(1);
        if constexpr (Chat) {
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            printf("{\"prefill\": true, \"prompt_tokens\": %zu, \"seconds\": %.9f}\n", prompt.size(), seconds);
            fflush(stdout);
        }
        bool stopped = false;
        auto emit = [&](int token) {
            say(token);
            if constexpr (Chat) stopped = std::find(stop_ids.begin(), stop_ids.end(), token) != stop_ids.end();
        };
        std::vector<int> text = prompt, ids;
        text.push_back(head.settle(contenders(0)));
        emit(text.back());
        if constexpr (Chat) if (stopped) return;
        Vec behind = sight(prompt.size() - 1 - (prompt.size() - 1) / kChunk * kChunk);   // what the guesser saw when the latest token was chosen
        // If the rough scores leave a small doubt about the latest token, the next pass starts with the likely one, and
        // the exact rows are read while the GPU is busy. If another token wins, that pass is thrown away.
        Head::Doubt doubt;
        bool open = false;
        for (uint said = 1; said < n;) {
            ids = {text.back()};
            const uint room = std::min({n - said, ctx - pos, uint(DRAFT)}) - 1;
            for (int guess : draft(text, behind, room)) ids.push_back(guess);
            const uint T = ids.size();
            const bool check = T > 1 || open;
            forward(ids.data(), T, check, true, nullptr, [&] {
                if (open) emit(text.back() = head.settle(doubt));
            });
            if constexpr (Chat) if (stopped) return; // the deferred winner, never the speculative candidate
            if (std::exchange(open, false) && text.back() != ids[0]) {
                pos -= T;
                continue;
            }
            uint right = 0;
            do {
                doubt = contenders(right);
                const bool more = right + 1 < T && ids[right + 1] == int(doubt.likely);
                open = doubt.left.size() > 1 && !doubt.close && !more && said + 1 < n;
                text.push_back(open ? doubt.likely : head.settle(doubt));
                if (!open) emit(text.back());
                if constexpr (Chat) if (stopped) return;
                if (right) guesser.note(text.size() - 2, behind.data(), ids[right]);
                behind = sight(right);
                said++;
            } while (++right < T && !open && ids[right] == text.back());
            if (check) {
                pos -= T - right;
                confirmed = right;
            }
        }
    }

    static void say(int token) {
        printf("{\"token\": %d}\n", token);
        fflush(stdout);
    }

    // Guesses up to n of the next tokens. There are two sources: the learned guesser, and copying on from the latest
    // earlier place where the last 3 (or 2) tokens occurred. A pass takes longer the more guesses it checks, so this
    // returns the number of guesses that should gain the most time, which may be none.
    std::vector<int> draft(const std::vector<int> &text, const Vec &hidden, uint n) {
        static constexpr float kPass[] = {35, 36.9, 43.1, 44.1};    // ms with 0 to 3 guesses, measured on an M4
        static constexpr float kPerMs = 1 / 18.0f;                  // tokens a millisecond is worth, about the engine's speed
        int words[Guesser::WORDS];
        float chance[Guesser::WORDS];
        guesser.guess(text.size() - 1, hidden.data(), text.back(), words, chance);
        std::vector<int> best;
        float most = 1 - kPerMs * kPass[0];
        auto consider = [&](const int *guess, uint count, auto chance_of) {
            float all_right = 1, expected = 1;
            for (uint i = 0; i < std::min(n, count); i++) {
                expected += all_right *= chance_of(i);
                if (const float gain = expected - kPerMs * kPass[i + 1]; gain > most) {
                    most = gain;
                    best.assign(guess, guess + i + 1);
                }
            }
        };
        consider(words, Guesser::WORDS, [&](uint i) { return chance[i]; });
        for (size_t len = 3; len >= 2; len--)
            for (size_t at = text.size() - 1; at >= len; at--) {    // `at` is where the copy would start
                if (!std::equal(text.end() - len, text.end(), text.begin() + (at - len))) continue;
                const float wrong = (len == 3 ? 0.4f : 0.65f) * (text[at] == words[0] ? 1 - chance[0] : 1);
                consider(&text[at], text.size() - at, [&](uint i) { return i ? 0.85f : 1 - wrong; });
                return best;
            }
        return best;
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
                score(n, true);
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
        forward(prompt.data(), T, false, false, save);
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
        const bool chat = opt["--chat"] == "1";
        puts(chat ? "{\"ready\": true, \"chat_v1\": true}" : "{\"ready\": true}");
        fflush(stdout);
        char *line = nullptr;
        size_t cap = 0;
        ssize_t len;
        while ((len = getline(&line, &cap, stdin)) > 0) {
            @autoreleasepool {
                NSDictionary *r = [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytes:line length:len] options:0 error:nil];
                NSString *op = r[@"op"];
                if (chat && [op isEqualToString:@"chat_generate"]) {
                    NSArray *source = r[@"prompt"];
                    if (![source isKindOfClass:[NSArray class]]) fail("invalid prompt");
                    for (id value in source) {
                        if (![value isKindOfClass:[NSNumber class]]) fail("invalid prompt token");
                        const double token = [value doubleValue];
                        if (!std::isfinite(token) || std::floor(token) != token || token < 0 || token >= kVocab)
                            fail("invalid prompt token");
                    }
                }
                std::vector<int> prompt = ints(r[@"prompt"]);
                if (prompt.empty()) fail("empty prompt");
                if ([op isEqualToString:@"generate"]) engine.generate(prompt, [r[@"n"] unsignedIntValue]);
                else if (chat && [op isEqualToString:@"chat_generate"]) {
                    NSNumber *n = r[@"n"];
                    if (![n isKindOfClass:[NSNumber class]]) fail("invalid chat n");
                    const double count = n.doubleValue;
                    if (!std::isfinite(count) || count < 1 || std::floor(count) != count ||
                        double(prompt.size()) + count > engine.ctx) fail("chat generation exceeds context or has invalid n");
                    NSArray *stop = r[@"stop_ids"];
                    if (![stop isKindOfClass:[NSArray class]]) fail("invalid stop_ids");
                    for (id value in stop) {
                        if (![value isKindOfClass:[NSNumber class]]) fail("invalid stop token");
                        const double token = [value doubleValue];
                        if (!std::isfinite(token) || std::floor(token) != token || token < 0 || token >= kVocab)
                            fail("invalid stop token");
                    }
                    engine.generate<true>(prompt, uint(count), ints(stop));
                }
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
