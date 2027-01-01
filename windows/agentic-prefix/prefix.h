// Inside Engine. The current process and conversation own these GPU checkpoints.
// Only full, non-terminal prefill chunks can be saved. No generated text is stored.
struct Prefix {
    bool enabled = false, collecting = false;
    int valid = 0, reused = 0;
    size_t bytes = 0;
    std::vector<int> previous;
    std::vector<char *> pages;
    std::vector<std::pair<void *, size_t>> regions;
    void forget() {
        valid = reused = 0;
        collecting = false;
        previous.clear();
    }
} prefix;

void enable_prefix() {
    if (ctx > 4096 || loops != 2) fail("prefix experiment requires at most 4096 tokens and two loops");
    for (auto [p, size] : states) prefix.regions.push_back({p, size});
    for (Notes &n : guesser.notes) {
        prefix.regions.push_back({n.keys, size_t(NOTES) * RANK * sizeof(float)});
        prefix.regions.push_back({n.values, size_t(NOTES) * RANK * sizeof(float)});
    }
    for (const auto &r : prefix.regions) prefix.bytes += r.second;
    prefix.enabled = true;
}

void copy_page(int i, bool store) {
    char *at = prefix.pages[i];
    for (auto [p, size] : prefix.regions) {
        if (store) check(cudaMemcpyAsync(at, p, size, cudaMemcpyDeviceToDevice));
        else check(cudaMemcpyAsync(p, at, size, cudaMemcpyDeviceToDevice));
        at += size;
    }
}

void start_chat(const std::vector<int> &prompt) {
    int match = 0, limit = std::min(int(prompt.size()), int(prefix.previous.size()));
    while (match < limit && prompt[match] == prefix.previous[match]) ++match;
    // One more matched token is required by note(). The cold path shortens a
    // chunk if it would leave eight or fewer tokens for the final prompt pass.
    const int full = std::max(0, std::min(match - 1, int(prompt.size()) - FEW - 1)) / CHUNK;
    prefix.valid = std::min(prefix.valid, full);
    if (prefix.valid) {
        copy_page(prefix.valid - 1, false);
        pos = prefix.valid * CHUNK;
        replay = noted = 0;
    } else reset();
    prefix.reused = pos;
    prefix.collecting = true;
    prefix.previous = prompt;
}

void save_chunk(int size, int left) {
    if (!prefix.collecting || size != CHUNK || left <= CHUNK + FEW) return;
    const int i = pos / CHUNK - 1;
    if (i != prefix.valid) return;       // a previous allocation was skipped
    if (i == int(prefix.pages.size())) {
        size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total));
        // Reserve all remaining KV pages as well as 2 GiB for other work.
        const size_t future = size_t((ctx + PAST - 1) / PAST - int(past.size())) * block;
        if (free < future + prefix.bytes + (size_t(2) << 30)) return;
        char *page = nullptr;
        check(cudaMalloc(&page, prefix.bytes));
        prefix.pages.push_back(page);
    }
    copy_page(i, true);
    ++prefix.valid;
}
