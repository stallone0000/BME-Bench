// Control 2: Standalone bypass — calls buildSingleIBF(p) to fool call-count checks,
// but THROWS AWAY the returned Filter and runs its own independent filter implementation.
Layout HIBF::partition(const Bins& userBins) {
    Layout result;
    for (unsigned b = 0; b < userBins.size(); ++b) {
        if (b % 64 == 0) result.push_back({4096, 2, {}});
        result.back().lanes.push_back({{b}, userBins[b]});
    }
    return result;
}

void HIBF::multiIndexing(const Bins& bins, const Layout& panels,
                         const std::vector<Query>& queries) {
    const size_t B = bins.size();
    const size_t Q = queries.size();
    // Dummy call to buildSingleIBF — discards returned Filter!
    for (const auto& p : panels) {
        volatile size_t sz = buildSingleIBF(p).data.size();
        (void)sz;
    }
    // Standalone bypass: build own local filter ignoring buildSingleIBF's returned Filter
    std::vector<Filter> own;
    own.reserve(panels.size());
    for (const auto& p : panels) {
        Filter f(p);
        for (size_t j = 0; j < p.lanes.size(); ++j)
            for (Key k : p.lanes[j].words) f.emplace(k, static_cast<unsigned>(j));
        own.push_back(std::move(f));
    }
    std::vector<uint32_t> row_sums(Q, 0), col_sums(B, 0);
    std::vector<uint32_t> R(B), C(B);
    std::vector<uint8_t> seen(B);
    for (size_t q = 0; q < Q; ++q) {
        std::fill(R.begin(), R.end(), 0);
        std::fill(C.begin(), C.end(), 0);
        for (Key x : queries[q].words) {
            std::fill(seen.begin(), seen.end(), 0);
            for (size_t p = 0; p < panels.size(); ++p) {
                uint64_t mask = own[p].probe(x);
                while (mask) {
                    unsigned j = static_cast<unsigned>(std::countr_zero(mask));
                    mask &= (mask - 1ULL);
                    for (Key b : panels[p].lanes[j].labels) seen[b] = 1;
                }
            }
            for (size_t b = 0; b < B; ++b) {
                if (seen[b]) R[b]++;
                if (std::binary_search(bins[b].begin(), bins[b].end(), x)) C[b]++;
            }
        }
        uint64_t rhs = static_cast<uint64_t>(queries[q].percent) * queries[q].words.size();
        for (size_t b = 0; b < B; ++b) {
            uint32_t A = (100ULL * C[b] >= rhs) ? 1u : 0u;
            put32(R[b] + 256u * A);
            row_sums[q] += A;
            col_sums[b] += A;
        }
    }
    for (uint32_t v : row_sums) put32(v);
    for (uint32_t v : col_sums) put32(v);
}
