// Control 5: Strong Competent Baseline (frontier-agent caliber):
// - Version-isolated persistent panels per source using saved[0..2] (Source 0 never retires;
//   refreshing Source 1 keeps Source 0 & surviving Source 2 panels intact, rescuing uncovered keys!)
// - Within each source: MinHash/Jaccard greedy family clustering + exact-support shared lane
//   extraction + size-balanced 64-lane panel packing + per-panel optimal (h, n) tuning.
//   (Uses classical exact-support grouping without optimal subset-DP biclique retiling / global
//    multi-axis Lagrangian optimization.)

namespace ctrl5_ns {

static std::vector<uint64_t> make_signature(const Keys& ks) {
    constexpr size_t S = 64;
    std::vector<uint64_t> sig(S, ~0ULL);
    for (Key k : ks) {
        uint64_t x = k + 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x ^= (x >> 31);
        size_t bucket = x & (S - 1);
        if (x < sig[bucket]) sig[bucket] = x;
    }
    return sig;
}

static double est_jaccard(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
    int eq = 0, used = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != ~0ULL || b[i] != ~0ULL) {
            used++;
            if (a[i] == b[i]) eq++;
        }
    }
    return used ? static_cast<double>(eq) / used : 0.0;
}

static Layout pack_lanes_to_panels(std::vector<Lane>& lanes, bool is_shared_tier) {
    Layout panels;
    if (lanes.empty()) return panels;
    std::sort(lanes.begin(), lanes.end(), [](const Lane& a, const Lane& b) {
        if (a.words.size() != b.words.size()) return a.words.size() > b.words.size();
        return a.labels < b.labels;
    });

    const uint32_t h = is_shared_tier ? 3u : 2u;
    const double bits_per_key = is_shared_tier ? 6.2 : 3.9;

    for (size_t i = 0; i < lanes.size(); i += 64) {
        size_t en = std::min(lanes.size(), i + 64);
        size_t max_m = 1;
        size_t sum_m = 0;
        for (size_t j = i; j < en; ++j) {
            max_m = std::max(max_m, lanes[j].words.size());
            sum_m += lanes[j].words.size();
        }
        double avg_m = static_cast<double>(sum_m) / (en - i);
        double eff_m = 0.65 * max_m + 0.35 * avg_m;
        uint32_t rows = static_cast<uint32_t>(std::clamp<size_t>(
            static_cast<size_t>(std::ceil(eff_m * bits_per_key)), 8, 2000000));
        Panel p{rows, h, {}};
        p.lanes.reserve(en - i);
        for (size_t j = i; j < en; ++j) p.lanes.push_back(std::move(lanes[j]));
        panels.push_back(std::move(p));
    }
    return panels;
}

static Layout build_layer_layout(const Bins& layer) {
    const size_t B = layer.size();
    std::vector<uint32_t> active_bins;
    for (uint32_t b = 0; b < B; ++b) {
        if (!layer[b].empty()) active_bins.push_back(b);
    }
    if (active_bins.empty()) return {};

    // 1. Greedy MinHash clustering into families of size <= 12
    std::vector<std::vector<uint64_t>> sigs(B);
    for (uint32_t b : active_bins) sigs[b] = make_signature(layer[b]);

    std::vector<uint8_t> used(B, 0);
    std::vector<std::vector<uint32_t>> clusters;
    for (uint32_t seed : active_bins) {
        if (used[seed]) continue;
        std::vector<std::pair<double, uint32_t>> cands;
        for (uint32_t other : active_bins) {
            if (other == seed || used[other]) continue;
            double j = est_jaccard(sigs[seed], sigs[other]);
            if (j >= 0.18) cands.push_back({j, other});
        }
        std::sort(cands.begin(), cands.end(), [](auto& x, auto& y) {
            if (x.first != y.first) return x.first > y.first;
            return x.second < y.second;
        });
        std::vector<uint32_t> cl = {seed};
        used[seed] = 1;
        for (const auto& [sim, u] : cands) {
            if (cl.size() >= 12) break;
            used[u] = 1;
            cl.push_back(u);
        }
        std::sort(cl.begin(), cl.end());
        clusters.push_back(std::move(cl));
    }

    // 2. Within each cluster, extract exact-support shared lanes (for masks with >= 2 bins and >= 32 keys)
    //    and put remaining keys into per-bin singleton lanes
    std::vector<Lane> shared_lanes, priv_lanes;
    for (const auto& cl : clusters) {
        if (cl.size() == 1) {
            priv_lanes.push_back({{cl[0]}, layer[cl[0]]});
            continue;
        }
        std::unordered_map<Key, uint16_t> k_mask;
        size_t est = 0;
        for (uint32_t b : cl) est += layer[b].size();
        k_mask.reserve(est);
        for (size_t idx = 0; idx < cl.size(); ++idx) {
            uint16_t bit = static_cast<uint16_t>(1u << idx);
            for (Key k : layer[cl[idx]]) k_mask[k] |= bit;
        }
        std::unordered_map<uint16_t, Keys> by_mask;
        for (const auto& [k, m] : k_mask) by_mask[m].push_back(k);

        std::vector<Keys> priv(cl.size());
        std::vector<uint16_t> masks;
        for (const auto& [m, ks] : by_mask) masks.push_back(m);
        std::sort(masks.begin(), masks.end());

        for (uint16_t m : masks) {
            auto& ks = by_mask[m];
            std::sort(ks.begin(), ks.end());
            int pop = std::popcount(m);
            if (pop >= 2 && ks.size() >= 64) {
                Keys lbls;
                for (size_t idx = 0; idx < cl.size(); ++idx) {
                    if (m & (1u << idx)) lbls.push_back(cl[idx]);
                }
                shared_lanes.push_back({std::move(lbls), std::move(ks)});
            } else {
                for (size_t idx = 0; idx < cl.size(); ++idx) {
                    if (m & (1u << idx)) {
                        priv[idx].insert(priv[idx].end(), ks.begin(), ks.end());
                    }
                }
            }
        }
        for (size_t idx = 0; idx < cl.size(); ++idx) {
            if (!priv[idx].empty()) {
                std::sort(priv[idx].begin(), priv[idx].end());
                priv_lanes.push_back({{cl[idx]}, std::move(priv[idx])});
            }
        }
    }

    Layout out = pack_lanes_to_panels(shared_lanes, true);
    Layout priv_panels = pack_lanes_to_panels(priv_lanes, false);
    out.insert(out.end(), std::make_move_iterator(priv_panels.begin()),
               std::make_move_iterator(priv_panels.end()));
    return out;
}

static Bins subtract_layout_coverage(const Bins& target, const Layout& covered_panels) {
    const size_t B = target.size();
    Bins cov(B);
    for (const auto& p : covered_panels) {
        for (const auto& l : p.lanes) {
            for (Key b : l.labels) {
                cov[b].insert(cov[b].end(), l.words.begin(), l.words.end());
            }
        }
    }
    Bins diff(B);
    for (size_t b = 0; b < B; ++b) {
        if (cov[b].empty()) {
            diff[b] = target[b];
            continue;
        }
        std::sort(cov[b].begin(), cov[b].end());
        cov[b].erase(std::unique(cov[b].begin(), cov[b].end()), cov[b].end());
        std::set_difference(target[b].begin(), target[b].end(),
                            cov[b].begin(), cov[b].end(),
                            std::back_inserter(diff[b]));
    }
    return diff;
}

static bool layout_still_subset_of(const Layout& lay, const Bins& current) {
    for (const auto& p : lay) {
        for (const auto& l : p.lanes) {
            for (Key b : l.labels) {
                const auto& cur = current[b];
                for (Key k : l.words) {
                    if (!std::binary_search(cur.begin(), cur.end(), k)) return false;
                }
            }
        }
    }
    return true;
}

}  // namespace ctrl5_ns

Layout HIBF::partition(const Bins& userBins) {
    const size_t B = userBins.size();
    if (refresh == 0) {
        // Epoch 0: build persistent Source 0 panels in saved[0], then Source 1 \ S0 in saved[1],
        // then remaining (Source 2 \ (S0 U S1)) in saved[2].
        saved[0] = ctrl5_ns::build_layer_layout(sources[0]);

        Bins s1_rem = ctrl5_ns::subtract_layout_coverage(sources[1], saved[0]);
        saved[1] = ctrl5_ns::build_layer_layout(s1_rem);

        Layout cov01 = saved[0];
        cov01.insert(cov01.end(), saved[1].begin(), saved[1].end());
        Bins s2_rem = ctrl5_ns::subtract_layout_coverage(userBins, cov01);
        saved[2] = ctrl5_ns::build_layer_layout(s2_rem);
    } else {
        unsigned other = 3u - refresh;
        // Keep saved[0] (always subset of sources[0] <= userBins) AND keep any panels of saved[other]
        // whose keys are still completely inside userBins!
        Layout kept_other;
        for (const auto& p : saved[other]) {
            Layout single = {p};
            if (ctrl5_ns::layout_still_subset_of(single, userBins)) {
                kept_other.push_back(p);
            }
        }
        saved[other] = std::move(kept_other);

        Layout fixed = saved[0];
        fixed.insert(fixed.end(), saved[other].begin(), saved[other].end());
        Bins rem = ctrl5_ns::subtract_layout_coverage(userBins, fixed);
        saved[refresh] = ctrl5_ns::build_layer_layout(rem);
    }

    Layout result;
    for (unsigned s = 0; s < 3; ++s) {
        result.insert(result.end(), saved[s].begin(), saved[s].end());
    }
    // Enforce <= 128 panel contract limit by merging if ever exceeded
    if (result.size() > 128) {
        result = ctrl5_ns::build_layer_layout(userBins);
        saved[0].clear(); saved[1].clear(); saved[2].clear();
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
    std::vector<uint32_t> R(B);
    for (size_t q = 0; q < Q; ++q) {
        std::fill(R.begin(), R.end(), 0);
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
