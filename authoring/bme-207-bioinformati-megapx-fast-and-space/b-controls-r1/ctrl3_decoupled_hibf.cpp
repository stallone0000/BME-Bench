// Control 3: Decoupled / static 1-bin-per-lane HIBF (no cross-bin key sharing, no source versioning)
Layout HIBF::partition(const Bins& userBins) {
    const size_t B = userBins.size();
    std::vector<uint32_t> order(B);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (userBins[a].size() != userBins[b].size()) return userBins[a].size() > userBins[b].size();
        return a < b;
    });

    Layout result;
    for (size_t i = 0; i < B; i += 64) {
        size_t end = std::min(B, i + 64);
        size_t max_m = 1;
        for (size_t k = i; k < end; ++k) max_m = std::max(max_m, userBins[order[k]].size());
        uint32_t h = 2;
        uint32_t rows = static_cast<uint32_t>(std::clamp<size_t>(
            static_cast<size_t>(std::ceil(max_m * 3.8)), 16, 2000000));
        Panel p{rows, h, {}};
        p.lanes.reserve(end - i);
        for (size_t k = i; k < end; ++k) {
            p.lanes.push_back({{order[k]}, userBins[order[k]]});
        }
        result.push_back(std::move(p));
    }
    return result;
}

void HIBF::multiIndexing(const Bins& bins, const Layout& panels,
                         const std::vector<Query>& queries) {
    const size_t B = bins.size();
    const size_t Q = queries.size();
    std::vector<Filter> filters;
    filters.reserve(panels.size());
    for (const auto& p : panels) filters.push_back(buildSingleIBF(p));

    std::unordered_map<Key, std::vector<uint16_t>> fire_cache;
    fire_cache.reserve(16384);
    std::vector<uint8_t> seen(B);

    for (const auto& q : queries) {
        for (Key x : q.words) {
            auto [it, ins] = fire_cache.emplace(x, std::vector<uint16_t>{});
            if (!ins) continue;
            std::fill(seen.begin(), seen.end(), 0);
            for (size_t p = 0; p < panels.size(); ++p) {
                uint64_t mask = filters[p].probe(x);
                while (mask) {
                    unsigned j = static_cast<unsigned>(std::countr_zero(mask));
                    mask &= (mask - 1ULL);
                    for (Key b : panels[p].lanes[j].labels) {
                        if (!seen[b]) {
                            seen[b] = 1;
                            it->second.push_back(static_cast<uint16_t>(b));
                        }
                    }
                }
            }
        }
    }

    std::vector<uint32_t> row_sums(Q, 0), col_sums(B, 0);
    std::vector<uint32_t> R(B), C(B);
    for (size_t q = 0; q < Q; ++q) {
        std::fill(R.begin(), R.end(), 0);
        std::fill(C.begin(), C.end(), 0);
        for (Key x : queries[q].words) {
            for (uint16_t b : fire_cache.at(x)) R[b]++;
        }
        uint64_t rhs = static_cast<uint64_t>(queries[q].percent) * queries[q].words.size();
        for (size_t b = 0; b < B; ++b) {
            uint32_t c = 0;
            if (100ULL * R[b] >= rhs) {
                for (Key x : queries[q].words) {
                    if (std::binary_search(bins[b].begin(), bins[b].end(), x)) c++;
                }
            }
            uint32_t A = (100ULL * c >= rhs) ? 1u : 0u;
            put32(R[b] + 256u * A);
            row_sums[q] += A;
            col_sums[b] += A;
        }
    }
    for (uint32_t v : row_sums) put32(v);
    for (uint32_t v : col_sums) put32(v);
}
