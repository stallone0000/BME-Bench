// Control 4: strong-competent-baseline
// A genuinely competent, bug-free classical C++20 implementation:
// - 64-hash MinHash sketching to discover similarity across permuted bins
// - Greedy flat clustering (groups up to size 16 with Jaccard >= 0.25)
// - Exact lossless shared-core extraction for each cluster + per-bin private residual
// - Size-sorted 64-lane panel packing with standard classical BF sizing (h=3, n=ceil(7.5*max_m))
// - Exact buildSingleIBF probing, confirmation, and binary output
// Does NOT do multi-level/biclique factorization, adaptive per-panel (h, n) joint optimization,
// or peak-panel-aware lane splitting.
Layout HIBF::partition(const Bins& userBins) {
    const uint32_t B = static_cast<uint32_t>(userBins.size());
    constexpr int K_MINHASH = 64;

    // 1. MinHash signatures for similarity clustering
    std::vector<std::array<uint32_t, K_MINHASH>> sigs(B);
    for (uint32_t b = 0; b < B; ++b) {
        sigs[b].fill(0xFFFFFFFFu);
        for (Key x : userBins[b]) {
            uint64_t h = x * 0x9e3779b97f4a7c15ULL;
            for (int k = 0; k < K_MINHASH; ++k) {
                h ^= h >> 30;
                h *= 0xbf58476d1ce4e5b9ULL;
                h ^= h >> 27;
                uint32_t v = static_cast<uint32_t>(h);
                if (v < sigs[b][k]) sigs[b][k] = v;
            }
        }
    }

    auto jaccard = [&](uint32_t a, uint32_t b) -> double {
        int eq = 0;
        for (int k = 0; k < K_MINHASH; ++k) eq += (sigs[a][k] == sigs[b][k]);
        return static_cast<double>(eq) / K_MINHASH;
    };

    // 2. Greedy flat clustering into groups of up to 16 similar bins
    std::vector<uint8_t> used(B, 0);
    std::vector<std::vector<uint32_t>> clusters;
    std::vector<uint32_t> order(B);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return userBins[a].size() > userBins[b].size();
    });

    for (uint32_t seed : order) {
        if (used[seed]) continue;
        std::vector<std::pair<double, uint32_t>> nbrs;
        for (uint32_t j = 0; j < B; ++j) {
            if (!used[j] && j != seed) {
                double sim = jaccard(seed, j);
                if (sim >= 0.20) nbrs.push_back({sim, j});
            }
        }
        std::sort(nbrs.begin(), nbrs.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        std::vector<uint32_t> cl{seed};
        used[seed] = 1;
        for (const auto& [sim, j] : nbrs) {
            if (cl.size() >= 16) break;
            cl.push_back(j);
            used[j] = 1;
        }
        std::sort(cl.begin(), cl.end());
        clusters.push_back(std::move(cl));
    }

    // 3. Extract exact intersection of each cluster + private residual lanes
    std::vector<Lane> allLanes;
    for (const auto& cl : clusters) {
        if (cl.size() == 1) {
            allLanes.push_back({cl, userBins[cl[0]]});
            continue;
        }
        Keys inter = userBins[cl[0]];
        Keys tmp;
        for (size_t i = 1; i < cl.size() && !inter.empty(); ++i) {
            tmp.clear();
            std::set_intersection(inter.begin(), inter.end(),
                                  userBins[cl[i]].begin(), userBins[cl[i]].end(),
                                  std::back_inserter(tmp));
            inter.swap(tmp);
        }
        if (inter.size() >= 64) {
            allLanes.push_back({cl, inter});
            for (uint32_t b : cl) {
                Keys diff;
                std::set_difference(userBins[b].begin(), userBins[b].end(),
                                    inter.begin(), inter.end(),
                                    std::back_inserter(diff));
                if (!diff.empty()) allLanes.push_back({{b}, std::move(diff)});
            }
        } else {
            for (uint32_t b : cl) {
                allLanes.push_back({{b}, userBins[b]});
            }
        }
    }

    // 4. Size-sorted 64-lane panel packing with classical Bloom filter parameters (h=3, 7.5 bpk)
    std::sort(allLanes.begin(), allLanes.end(), [](const Lane& a, const Lane& b) {
        if (a.words.size() != b.words.size()) return a.words.size() > b.words.size();
        return a.labels < b.labels;
    });

    Layout result;
    for (size_t i = 0; i < allLanes.size(); i += 64) {
        Panel p;
        p.hashes = 3;
        size_t end = std::min(allLanes.size(), i + 64);
        size_t max_m = 1;
        for (size_t j = i; j < end; ++j) {
            max_m = std::max(max_m, allLanes[j].words.size());
            p.lanes.push_back(std::move(allLanes[j]));
        }
        uint64_t n = static_cast<uint64_t>(std::ceil(7.5 * static_cast<double>(max_m)));
        p.rows = static_cast<uint32_t>(std::clamp<uint64_t>(n, 1, 2000000));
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
