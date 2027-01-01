// Included inside Engine in a disposable instrumented 061 build only.
// Added NORM operations read the residual stream without writing into it.
// Keep the actual verifier rows at all positions where they are available.
const bool capture = getenv("DORY_STUDY_STATES") != nullptr;
const bool single = getenv("DORY_STUDY_SINGLE") != nullptr;
float *shadow = nullptr;
FILE *packed_out = nullptr;
std::vector<float> scale, history;
std::vector<int> seen_tokens;
int history_start, prompt_size, choices, origin, first_neural;
float first_chance;
using Clock = std::chrono::steady_clock;
Clock::time_point begun, drafted;

void study_init() {
    if (!capture) return;
    shadow = gpu.floats(DEPTHS * CHUNK * WIDTH);
    FILE *s = fopen(getenv("DORY_STUDY_SCALE"), "rb");
    scale.resize(DEPTHS * WIDTH);
    if (!s || fread(scale.data(), 4, scale.size(), s) != scale.size()) fail("study scale missing");
    fclose(s);
    for (float x : scale) if (!(x > 0) || !std::isfinite(x)) fail("invalid scale");
    packed_out = create(getenv("DORY_STUDY_STATES"));
}

void study_start(int n) {
    prompt_size = n;
    if (!capture) return;
    history_start = std::max(0, n - RECALL - 1);
    history.resize(size_t(ctx - history_start) * DEPTHS * WIDTH);
    seen_tokens.assign(ctx, -1);
}

void study_take(const Pass &p, const int *ids, bool scores) {
    if (!capture) return;
    const int offset = std::max(0, history_start - p.pos);
    if (offset >= p.tokens) return;
    for (int i = offset; i < p.tokens; i++) seen_tokens[p.pos + i] = ids[i];
    // Store separate depth-major arrays. A rejected suffix is overwritten from p.pos next time.
    for (int d = 0; d < DEPTHS; d++) {
        float *dest = history.data() + (size_t(d) * (ctx - history_start) + p.pos + offset - history_start) * WIDTH;
        if (!scores || p.score_from > offset) {
            const int count = (scores ? p.score_from : p.tokens) - offset;
            check(cudaMemcpy(dest, shadow + (d * CHUNK + offset) * WIDTH,
                             size_t(count) * WIDTH * 4, cudaMemcpyDeviceToHost));
        }
        if (scores) {
            if (p.score_from < offset || p.score_from + p.scored != p.tokens) fail("invalid scored range");
            check(cudaMemcpy(dest + (p.score_from - offset) * WIDTH, rows + d * SCORED * WIDTH,
                             size_t(p.scored) * WIDTH * 4, cudaMemcpyDeviceToHost));
        }
    }
}

void study_store(const std::vector<int> &text) {
    if (!capture) return;
    const int n = int(text.size()) - 1 - history_start;
    const int header[] = {n, prompt_size - history_start, history_start};
    if (fwrite(header, 4, 3, packed_out) != 3) fail("cannot write header");
    std::vector<unsigned char> bytes(size_t(n) * DEPTHS * WIDTH / 2);
    for (int i = 0; i < n; i++) {
        if (text[i + history_start] != seen_tokens[i + history_start]) fail("unverified token in history");
        for (int d = 0; d < DEPTHS; d++) {
            const float *h = history.data() + (size_t(d) * (ctx - history_start) + i) * WIDTH;
            const float *s = scale.data() + d * WIDTH;
            auto quant = [&](int j) {
                if (!std::isfinite(h[j])) fail("non-finite teacher row");
                float v = std::max(-127.f, std::min(127.f, h[j] / s[j]));
                int q = int(v + 128.5f - 128);
                return std::clamp((q + (q < 0 ? -3 : 3)) / 7, -7, 7) + 8;
            };
            auto *b = bytes.data() + (i * DEPTHS + d) * WIDTH / 2;
            for (int j = 0; j < WIDTH; j += 2) b[j / 2] = (unsigned char)(quant(j) | (quant(j + 1) << 4));
        }
    }
    if (fwrite(bytes.data(), 1, bytes.size(), packed_out) != bytes.size() || fflush(packed_out)) fail("cannot write rows");
}

void study_pass(const Pass &p, const std::vector<int> &ids) {
    auto finished = Clock::now();
    auto seconds = [](auto duration) { return std::chrono::duration<double>(duration).count(); };
    printf("{\"pass\":%d,\"replay\":%d,\"choices\":%d,\"source\":%d,\"neural\":%d,"
           "\"prob\":%.7g,\"draft\":%.8f,\"check\":%.8f,\"pick\":[",
           p.pos + 1 - prompt_size, p.replayed, choices, origin, first_neural, first_chance,
           seconds(drafted - begun), seconds(finished - drafted));
    for (size_t i = 1; i < ids.size(); i++) printf("%s%d", i == 1 ? "" : ",", ids[i]);
    puts("]}");
}
