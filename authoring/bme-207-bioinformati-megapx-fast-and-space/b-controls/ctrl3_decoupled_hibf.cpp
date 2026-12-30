// Control 3: decoupled-static (exact 1-lane-per-bin flat IBF, no cross-bin sharing, fixed h=3)
Layout HIBF::partition(const Bins& userBins) {
    Layout result;
    std::vector<uint32_t> order(userBins.size());
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return userBins[a].size() > userBins[b].size();
    });
    for (size_t i = 0; i < order.size(); i += 64) {
        Panel p;
        p.hashes = 3;
        size_t end = std::min(order.size(), i + 64);
        size_t mx = 1;
        for (size_t j = i; j < end; ++j) {
            uint32_t b = order[j];
            mx = std::max(mx, userBins[b].size());
            p.lanes.push_back({{b}, userBins[b]});
        }
        p.rows = static_cast<uint32_t>(std::min<size_t>(2000000, std::max<size_t>(1, mx * 7)));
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

    const size_t Wb = (B + 63) / 64;
    std::vector<std::vector<std::array<uint64_t, 8>>> laneMasks(panels.size());
    for (size_t pi = 0; pi < panels.size(); ++pi) {
        laneMasks[pi].resize(panels[pi].lanes.size());
        for (size_t j = 0; j < panels[pi].lanes.size(); ++j) {
            laneMasks[pi][j].fill(0ULL);
            for (Key b : panels[pi].lanes[j].labels) laneMasks[pi][j][b >> 6] |= (1ULL << (b & 63));
        }
    }

    std::unordered_map<Key, std::array<uint64_t, 8>> cache;
    cache.reserve(65536);
    for (const auto& q : queries) {
        for (Key x : q.words) {
            auto [it, ins] = cache.emplace(x, std::array<uint64_t, 8>{});
            if (!ins) continue;
            for (size_t pi = 0; pi < panels.size(); ++pi) {
                uint64_t mask = filters[pi].probe(x);
                while (mask) {
                    unsigned j = static_cast<unsigned>(std::countr_zero(mask));
                    mask &= (mask - 1);
                    for (size_t w = 0; w < Wb; ++w) it->second[w] |= laneMasks[pi][j][w];
                }
            }
        }
    }

    std::vector<uint32_t> rowSums(Q, 0), colSums(B, 0);
    std::vector<uint32_t> R(B), C(B);
    for (size_t q = 0; q < Q; ++q) {
        std::fill(R.begin(), R.end(), 0);
        std::fill(C.begin(), C.end(), 0);
        const auto& qw = queries[q].words;
        for (Key x : qw) {
            const auto& bm = cache[x];
            for (size_t w = 0; w < Wb; ++w) {
                uint64_t bits = bm[w];
                while (bits) {
                    unsigned b = static_cast<unsigned>((w << 6) + std::countr_zero(bits));
                    bits &= (bits - 1);
                    R[b]++;
                    if (std::binary_search(bins[b].begin(), bins[b].end(), x)) C[b]++;
                }
            }
        }
        uint64_t rhs = static_cast<uint64_t>(queries[q].percent) * qw.size();
        for (size_t b = 0; b < B; ++b) {
            uint32_t A = (100ULL * C[b] >= rhs) ? 1u : 0u;
            put32(R[b] + 256u * A);
            rowSums[q] += A;
            colSums[b] += A;
        }
    }
    for (uint32_t x : rowSums) put32(x);
    for (uint32_t x : colSums) put32(x);
}
