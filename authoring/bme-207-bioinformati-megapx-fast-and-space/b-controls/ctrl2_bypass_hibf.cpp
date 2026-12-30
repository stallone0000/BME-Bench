// Control 2: standalone-bypass (skips HIBF::buildSingleIBF completely, directly builds local filter)
Layout HIBF::partition(const Bins& userBins) {
    Layout result;
    for (uint32_t b = 0; b < userBins.size(); ++b) {
        if (b % 64 == 0) result.push_back({1024, 2, {}});
        result.back().lanes.push_back({{b}, userBins[b]});
    }
    for (auto& p : result) {
        size_t mx = 1;
        for (const auto& l : p.lanes) mx = std::max(mx, l.words.size());
        p.rows = static_cast<uint32_t>(std::min<size_t>(2000000, mx * 6));
    }
    return result;
}

void HIBF::multiIndexing(const Bins& bins, const Layout& panels,
                         const std::vector<Query>& queries) {
    // Bypass: does NOT call buildSingleIBF! Computes Filter manually inline.
    const size_t B = bins.size();
    const size_t Q = queries.size();
    std::vector<Filter> filters;
    for (const auto& p : panels) {
        Filter f(p);
        for (size_t j = 0; j < p.lanes.size(); ++j) {
            for (Key k : p.lanes[j].words) f.emplace(k, static_cast<unsigned>(j));
        }
        filters.push_back(std::move(f));
    }
    std::vector<uint32_t> rowSums(Q, 0), colSums(B, 0);
    for (size_t q = 0; q < Q; ++q) {
        const auto& qw = queries[q].words;
        std::vector<uint32_t> R(B, 0), C(B, 0);
        for (Key x : qw) {
            std::vector<uint8_t> hit(B, 0);
            for (size_t pi = 0; pi < panels.size(); ++pi) {
                uint64_t mask = filters[pi].probe(x);
                while (mask) {
                    unsigned j = static_cast<unsigned>(std::countr_zero(mask));
                    mask &= (mask - 1);
                    for (Key b : panels[pi].lanes[j].labels) hit[b] = 1;
                }
            }
            for (size_t b = 0; b < B; ++b) {
                if (hit[b]) {
                    R[b]++;
                    if (std::binary_search(bins[b].begin(), bins[b].end(), x)) C[b]++;
                }
            }
        }
        for (size_t b = 0; b < B; ++b) {
            uint32_t A = (100ULL * C[b] >= static_cast<uint64_t>(queries[q].percent) * qw.size()) ? 1u : 0u;
            put32(R[b] + 256u * A);
            rowSums[q] += A;
            colSums[b] += A;
        }
    }
    for (uint32_t x : rowSums) put32(x);
    for (uint32_t x : colSums) put32(x);
}
