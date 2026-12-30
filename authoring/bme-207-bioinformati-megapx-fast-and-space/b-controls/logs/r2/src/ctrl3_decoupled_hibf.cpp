// Independent Role B Control 3: decoupled/static (valid buildSingleIBF, exact screening,
// size-sorted 1-lane-per-bin panels rebuilt every epoch — ignores shared domains and cohort/channel retention)
Layout HIBF::partition(const Bins& userBins) {
    std::vector<unsigned> order(userBins.size());
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
        return userBins[a].size() > userBins[b].size();
    });
    Layout res;
    for (size_t i = 0; i < order.size(); i += 64) {
        size_t end = std::min(order.size(), i + 64);
        size_t mx = 1;
        for (size_t k = i; k < end; ++k) mx = std::max(mx, userBins[order[k]].size());
        uint32_t rows = std::clamp<uint32_t>(static_cast<uint32_t>(std::ceil(mx * 6.0)), 1u, 2000000u);
        Panel p{rows, 2u, {}};
        for (size_t k = i; k < end; ++k) p.lanes.push_back({{order[k]}, userBins[order[k]]});
        res.push_back(std::move(p));
    }
    return res;
}

void HIBF::multiIndexing(const Bins& bins, const Layout& panels,
                         const std::vector<Query>& queries) {
    std::vector<std::vector<uint32_t>> ev(queries.size(), std::vector<uint32_t>(bins.size(), 0));
    for (const auto& p : panels) {
        auto ibf = buildSingleIBF(p);
        for (size_t q = 0; q < queries.size(); ++q) {
            uint32_t bit = 1;
            for (Key x : queries[q].words) {
                uint64_t mask = ibf.probe(x);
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
