// Control 5: super-strong-exact-support-baseline (no subset-DP retiling)
// Uses reciprocal containment clustering (same caliber as a strong 40-turn LLM solver),
// exact support grouping above a tuned threshold, residual singletons, fanout-adjusted
// sorting, and joint per-panel (h, rows) density optimization — WITHOUT subset-DP retiling!
Layout HIBF::partition(const Bins& bins) {
    const uint32_t B = static_cast<uint32_t>(bins.size());
    double E = 0.0;
    for (const auto& b : bins) E += static_cast<double>(b.size());
    const double avg = E / B;

    // 1. Sampled-posting reciprocal containment clustering
    std::vector<std::vector<uint32_t>> cnt(B, std::vector<uint32_t>(B, 0));
    {
        Bins posting(3200000);
        for (uint32_t b = 0; b < B; ++b) {
            for (Key x : bins[b]) {
                if (x % 23 == 0) posting[x].push_back(b);
            }
        }
        for (const auto& lst : posting) {
            for (Key a : lst)
                for (Key b : lst) cnt[a][b]++;
        }
    }
    std::vector<uint8_t> taken(B, 0);
    std::vector<Keys> groups;
    for (uint32_t b = 0; b < B; ++b) {
        if (taken[b]) continue;
        Keys g{b};
        taken[b] = 1;
        for (uint32_t a = b + 1; a < B; ++a) {
            if (!taken[a] && cnt[b][a] * 100 > std::max(cnt[b][b], cnt[a][a]) * 42 && g.size() < 10) {
                taken[a] = 1;
                g.push_back(a);
            }
        }
        groups.push_back(std::move(g));
    }

    // 2. Exact support grouping without subset-DP retiling:
    // Keep exact support masks with (popcount-1)*size >= thresh; spill rest to singletons.
    auto build_lanes = [&](double thresh) {
        std::vector<Lane> lanes;
        std::vector<uint32_t> mask(3200000, 0);
        for (const auto& g : groups) {
            const uint32_t N = 1u << g.size();
            Bins parts(N);
            Keys seen;
            for (uint32_t i = 0; i < g.size(); ++i) {
                for (Key x : bins[g[i]]) {
                    if (!mask[x]) seen.push_back(x);
                    mask[x] |= (1u << i);
                }
            }
            for (Key x : seen) {
                parts[mask[x]].push_back(x);
                mask[x] = 0;
            }
            Bins singles(g.size());
            for (uint32_t m = 1; m < N; ++m) {
                if (parts[m].empty()) continue;
                uint32_t pc = static_cast<uint32_t>(std::popcount(m));
                if (pc >= 2 && static_cast<double>(pc - 1) * parts[m].size() >= thresh) {
                    Keys lbls;
                    for (uint32_t i = 0; i < g.size(); ++i)
                        if ((m >> i) & 1u) lbls.push_back(g[i]);
                    lanes.push_back({std::move(lbls), std::move(parts[m])});
                } else {
                    for (uint32_t i = 0; i < g.size(); ++i)
                        if ((m >> i) & 1u)
                            singles[i].insert(singles[i].end(), parts[m].begin(), parts[m].end());
                }
            }
            for (uint32_t i = 0; i < g.size(); ++i) {
                if (!singles[i].empty()) lanes.push_back({{g[i]}, std::move(singles[i])});
            }
        }
        return lanes;
    };

    auto pack_eval = [&](std::vector<Lane> lanes) {
        auto weight = [](const Lane& l) { return l.words.size() * std::cbrt(l.labels.size()); };
        std::sort(lanes.begin(), lanes.end(), [&](const Lane& a, const Lane& b) {
            return weight(a) > weight(b);
        });
        Layout lay;
        double sum_n = 0, sum_meta = 0, sum_hm = 0, sum_h = 0, sum_t = 0, max_n = 0, pred_fd = 0;
        for (size_t p = 0; p < lanes.size(); p += 64) {
            size_t end = std::min(lanes.size(), p + 64);
            double sum_m = 0;
            for (size_t i = p; i < end; ++i) sum_m += lanes[i].words.size();
            double best = 1e30;
            uint32_t best_rows = 1, best_h = 2;
            for (uint32_t h = 1; h <= 5; ++h) {
                for (double dens = 3.0; dens <= 24.0; dens += 0.5) {
                    uint32_t rows = std::min<uint32_t>(
                        static_cast<uint32_t>(std::max(1.0, 3.35 * E / B)),
                        static_cast<uint32_t>(std::max(1.0, std::ceil(dens * sum_m / (end - p))))
                    );
                    double loss = 0;
                    for (size_t i = p; i < end; ++i) {
                        double sat = -std::expm1(-static_cast<double>(h) * lanes[i].words.size() / rows);
                        loss += std::pow(sat, h) * lanes[i].labels.size();
                    }
                    double cost = (64.0 * rows + 2.8 * sum_m * h) / E + (10.0 * loss + 0.26 * 64.0 * h) / B;
                    if (cost < best) {
                        best = cost;
                        best_rows = rows;
                        best_h = h;
                    }
                }
            }
            Panel pan{best_rows, best_h, {}};
            sum_n += best_rows;
            sum_h += best_h;
            max_n = std::max<double>(max_n, best_rows);
            for (size_t i = p; i < end; ++i) {
                double sat = -std::expm1(-static_cast<double>(best_h) * lanes[i].words.size() / best_rows);
                pred_fd += std::pow(sat, best_h) * lanes[i].labels.size();
                sum_t += lanes[i].labels.size();
                sum_meta += 64.0 + 16.0 * lanes[i].labels.size();
                sum_hm += best_h * lanes[i].words.size();
                pan.lanes.push_back(std::move(lanes[i]));
            }
            lay.push_back(std::move(pan));
        }
        double score = std::max({
            (64.0 * sum_n + sum_meta) / E / 2.89,
            sum_hm / E / 0.705,
            (64.0 * sum_h) / B / 3.80,
            (pred_fd / B) / 0.210,
            (B * max_n / E) / 3.95,
            (sum_t / B) / 4.73,
        });
        return std::make_pair(score, std::move(lay));
    };

    double best_score = 1e30;
    Layout best_lay;
    for (double mult : {0.10, 0.18, 0.26, 0.36, 0.50, 0.70}) {
        auto [sc, lay] = pack_eval(build_lanes(avg * mult));
        if (sc < best_score) {
            best_score = sc;
            best_lay = std::move(lay);
        }
    }
    return best_lay;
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
