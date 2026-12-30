// Independent Role B Control 2: standalone-bypass
// Rebuilds filters locally without using buildSingleIBF() return value (bypasses upstream kernel)
Layout HIBF::partition(const Bins& userBins) {
    Layout res;
    for (unsigned b = 0; b < userBins.size(); ++b) {
        if (b % 64 == 0) res.push_back({16384, 2, {}});
        res.back().lanes.push_back({{b}, userBins[b]});
    }
    for (auto& p : res) {
        size_t mx = 1;
        for (auto& l : p.lanes) mx = std::max(mx, l.words.size());
        p.rows = std::clamp<uint32_t>(static_cast<uint32_t>(mx * 6), 1u, 2000000u);
    }
    return res;
}

void HIBF::multiIndexing(const Bins& bins, const Layout& panels,
                         const std::vector<Query>& queries) {
    // Bypass: construct Filter directly without calling buildSingleIBF(p)
    std::vector<std::vector<uint32_t>> ev(queries.size(), std::vector<uint32_t>(bins.size(), 0));
    for (const auto& p : panels) {
        Filter local_ibf(p);
        for (size_t j = 0; j < p.lanes.size(); ++j)
            for (Key x : p.lanes[j].words) local_ibf.emplace(x, j);
        for (size_t q = 0; q < queries.size(); ++q) {
            uint32_t bit = 1;
            for (Key x : queries[q].words) {
                uint64_t mask = local_ibf.probe(x);
                while (mask) {
                    unsigned j = std::countr_zero(mask);
                    mask &= mask - 1;
                    for (Key b : p.lanes[j].labels) ev[q][b] |= bit;
                }
                bit <<= 1;
            }
        }
    }
    std::vector<uint32_t> rsum(queries.size(), 0), csum(bins.size(), 0);
    for (size_t q = 0; q < queries.size(); ++q) {
        for (size_t b = 0; b < bins.size(); ++b) {
            uint32_t r = std::popcount(ev[q][b]);
            uint32_t c = 0;
            if (100ULL * r >= queries[q].percent * queries[q].words.size()) {
                for (Key x : queries[q].words)
                    c += std::binary_search(bins[b].begin(), bins[b].end(), x);
            }
            uint32_t a = (100ULL * c >= queries[q].percent * queries[q].words.size()) ? 1u : 0u;
            put32(r + 256u * a);
            rsum[q] += a;
            csum[b] += a;
        }
    }
    for (uint32_t x : rsum) put32(x);
    for (uint32_t x : csum) put32(x);
}
