namespace packing {
using namespace std;
struct Choice { int l, r, skew; };
struct Node {
    int child[5]{}, uses = 0, cost = 0, depth = 0;
    bool cached = false;
};

static long long calc_idle(vector<int> lengths) {
    sort(lengths.begin(), lengths.end(), greater<int>());
    long long w = 0;
    for (size_t i = 0; i < lengths.size(); ++i)
        w += lengths[i - i % 4] - lengths[i];
    return w;
}
} // namespace packing

class StreamPlanner {
    int cap_;
    int epoch_idx_ = 0;
    std::map<FragmentKey, double> util_;
    std::set<FragmentKey> cache_;

public:
    explicit StreamPlanner(int cache_cap) : cap_(cache_cap) {}

    EpochPlan plan_epoch(const std::vector<std::string>& h) {
        using namespace std;
        using namespace packing;
        const int H = int(h.size());
        vector<Node> pool(2);
        vector<vector<Choice>> menu(H);
        static constexpr int baseCost = 5;

        auto arc = [&](int id, char c, int depth) {
            int j = (c == 'N') ? 4 : ((c >> 1) & 3);
            int to = pool[id].child[j];
            if (!to) {
                to = pool[id].child[j] = int(pool.size());
                pool.emplace_back();
                pool.back().depth = depth;
                pool.back().cost = 600 + baseCost * depth;
            }
            return to;
        };

        long long sum_n = 0;
        for (int i = 0; i < H; ++i) {
            const auto& s = h[i];
            const int n = int(s.size());
            sum_n += n;
            menu[i].resize(n);
            int u = 0, v = 1;
            for (int j = 1; j < n; ++j) {
                u = arc(u, s[j - 1], j);
                v = arc(v, s[n - j], j);
                menu[i][j].l = u;
                menu[i][n - j].r = v;
                menu[i][j].skew = abs(n - 2 * j);
            }
        }
        const double avg_half = 0.5 * double(sum_n) / max(1, H);

        // Mark currently resident GPU cache entries as zero-cost hits in the directional tries.
        for (const auto& fk : cache_) {
            int cur = fk.right ? 1 : 0;
            bool ok = true;
            if (!fk.right) {
                for (char c : fk.seq) {
                    int j = (c == 'N') ? 4 : ((c >> 1) & 3);
                    cur = pool[cur].child[j];
                    if (!cur) { ok = false; break; }
                }
            } else {
                for (int idx = int(fk.seq.size()) - 1; idx >= 0; --idx) {
                    char c = fk.seq[idx];
                    int j = (c == 'N') ? 4 : ((c >> 1) & 3);
                    cur = pool[cur].child[j];
                    if (!cur) { ok = false; break; }
                }
            }
            if (ok && cur >= 2) {
                pool[cur].cached = true;
                pool[cur].cost = 0;
            }
        }

        vector<int> x(H), best(H);
        int value = 0;
        long long bestScore = LLONG_MAX;

        auto price = [&](int id) { return (pool[id].cached || pool[id].uses > 0) ? 0 : pool[id].cost; };
        auto edgeCost = [&](Choice a) { return price(a.l) + price(a.r) + a.skew; };
        auto remove_i = [&](int i) {
            auto a = menu[i][x[i]];
            --pool[a.l].uses; --pool[a.r].uses;
            value -= edgeCost(a);
        };
        auto add_i = [&](int i, int k) {
            auto a = menu[i][k];
            x[i] = k;
            value += edgeCost(a);
            ++pool[a.l].uses; ++pool[a.r].uses;
        };
        auto start = [&](const vector<int>& cuts) {
            for (auto& node : pool) node.uses = 0;
            value = 0;
            for (int i = 0; i < H; ++i) add_i(i, cuts[i]);
        };
        auto eval_score = [&]() {
            vector<int> ml, mr;
            unordered_set<int> seen;
            long long skew = 0, miss_l = 0, miss_r = 0;
            for (int i = 0; i < H; ++i) {
                auto a = menu[i][x[i]];
                skew += a.skew;
                if (!pool[a.l].cached && seen.insert(a.l).second) {
                    ml.push_back(x[i]); miss_l += x[i];
                }
                if (!pool[a.r].cached && seen.insert(a.r).second) {
                    int rl = int(menu[i].size()) - x[i];
                    mr.push_back(rl); miss_r += rl;
                }
            }
            long long idle = calc_idle(ml) + calc_idle(mr);
            long long lr_diff = llabs(miss_l - miss_r);
            return (long long)value + (baseCost - 1) * skew + 12LL * baseCost * idle + 2LL * lr_diff;
        };
        auto save = [&]() {
            long long sc = eval_score();
            if (sc < bestScore) { bestScore = sc; best = x; }
        };
        auto descend = [&](mt19937& rng) {
            vector<int> ids(H);
            iota(ids.begin(), ids.end(), 0);
            int prev;
            do {
                prev = value;
                shuffle(ids.begin(), ids.end(), rng);
                for (int i : ids) {
                    remove_i(i);
                    int k = x[i], low = edgeCost(menu[i][k]);
                    for (int j = 1; j < int(menu[i].size()); ++j) {
                        int v = edgeCost(menu[i][j]);
                        if (v < low) { low = v; k = j; }
                    }
                    add_i(i, k);
                }
            } while (value < prev);
            save();
        };

        vector<int> balanced(H);
        for (int i = 0; i < H; ++i) balanced[i] = int(menu[i].size()) / 2;
        start(balanced);
        save();

        // Build filtered connected components over non-trivial shared or cached edges.
        vector<int> sup(pool.size(), 0);
        for (int i = 0; i < H; ++i) {
            for (int j = 1; j < int(menu[i].size()); ++j) {
                ++sup[menu[i][j].l];
                ++sup[menu[i][j].r];
            }
        }
        vector<int> root(pool.size(), -1);
        auto findroot = [&](int u) {
            int v = u;
            while (root[v] >= 0) v = root[v];
            while (u != v) { int t = root[u]; root[u] = v; u = t; }
            return v;
        };
        auto is_nontrivial = [&](int i, int j) {
            int n = int(menu[i].size());
            int min_len = min(8, n / 4);
            if (j < min_len || n - j < min_len) return false;
            auto e = menu[i][j];
            return pool[e.l].cached || pool[e.r].cached || (sup[e.l] >= 2 && sup[e.r] >= 2);
        };
        for (int i = 0; i < H; ++i) {
            for (int j = 1; j < int(menu[i].size()); ++j) {
                if (!is_nontrivial(i, j)) continue;
                int a = findroot(menu[i][j].l), b = findroot(menu[i][j].r);
                if (a == b) continue;
                if (root[a] > root[b]) swap(a, b);
                root[a] += root[b]; root[b] = a;
            }
        }
        struct Block {
            vector<pair<int, int>> members;
            long long fixed = 0, var = 0;
        };
        vector<Block> blocks(pool.size());
        vector<uint8_t> node_in_block(pool.size(), 0);
        for (int i = 0; i < H; ++i) {
            for (int j = 1; j < int(menu[i].size()); ++j) {
                if (!is_nontrivial(i, j)) continue;
                auto edge = menu[i][j];
                int r = findroot(edge.l);
                auto& b = blocks[r];
                b.members.emplace_back(i, j);
                b.var += edge.skew;
                if (!node_in_block[edge.l]) { node_in_block[edge.l] = 1; b.fixed += pool[edge.l].cost; }
                if (!node_in_block[edge.r]) { node_in_block[edge.r] = 1; b.fixed += pool[edge.r].cost; }
            }
        }
        vector<int> ids;
        for (int u = 2; u < int(pool.size()); ++u)
            if (!blocks[u].members.empty()) ids.push_back(u);

        vector<int> cache_seed(H, 0);
        for (int i = 0; i < H; ++i) {
            int best_j = 0, best_hits = 0, best_sk = INT_MAX;
            for (int j = 1; j < int(menu[i].size()); ++j) {
                int hits = int(pool[menu[i][j].l].cached) + int(pool[menu[i][j].r].cached);
                if (hits > best_hits || (hits == best_hits && hits > 0 && menu[i][j].skew < best_sk)) {
                    best_hits = hits; best_j = j; best_sk = menu[i][j].skew;
                }
            }
            if (best_hits == 2) cache_seed[i] = best_j;
        }

        mt19937 rng(1729 + epoch_idx_);
        for (double w : {1.0, 0.35, 2.0}) {
            auto rate = [&](int u) {
                auto& b = blocks[u];
                return (b.fixed + w * b.var) / double(b.members.size());
            };
            sort(ids.begin(), ids.end(), [&](int a, int b) {
                return make_pair(rate(a), a) < make_pair(rate(b), b);
            });
            vector<int> init = cache_seed;
            for (int u : ids)
                for (auto [i, j] : blocks[u].members)
                    if (!init[i]) init[i] = j;
            for (int i = 0; i < H; ++i)
                if (!init[i]) init[i] = int(menu[i].size()) / 2;
            start(init);
            descend(rng);
            for (int sweep = 0; sweep < 3; ++sweep) {
                int old = value;
                vector<pair<int, int>> undo;
                for (int u : ids) {
                    auto& b = blocks[u];
                    if (b.members.size() < 2) continue;
                    undo.clear();
                    int before = value;
                    for (auto [i, j] : b.members) {
                        undo.emplace_back(i, x[i]);
                        remove_i(i); add_i(i, j);
                    }
                    if (value >= before) {
                        for (auto it = undo.rbegin(); it != undo.rend(); ++it) {
                            remove_i(it->first); add_i(it->first, it->second);
                        }
                    }
                }
                descend(rng);
                if (value == old) break;
            }
        }

        // Simultaneously recenter uncached active components without breaking cached seams.
        start(best);
        map<int, vector<int>> active;
        for (int i = 0; i < H; ++i) {
            auto c = menu[i][x[i]];
            if (!pool[c.l].cached && !pool[c.r].cached)
                active[findroot(c.l)].push_back(i);
        }
        auto centerShift = [&](const vector<int>& group) {
            map<int, int> lm, rm;
            for (int i : group) {
                auto c = menu[i][x[i]];
                lm[c.l] = x[i];
                rm[c.r] = int(menu[i].size()) - x[i];
            }
            auto avg = [](const map<int, int>& mp) {
                double s = 0; for (auto [k, v] : mp) s += v; return s / mp.size();
            };
            return int(lround((avg(rm) - avg(lm)) / 2.0));
        };
        auto translate = [&](const vector<int>& group, const vector<int>& origin, int shift) {
            for (int i : group) {
                int k = origin[i] + shift;
                if (k <= 0 || k >= int(menu[i].size())) return;
            }
            for (int i : group) { remove_i(i); add_i(i, origin[i] + shift); }
        };
        for (auto& [id, group] : active)
            if (group.size() >= 2) translate(group, best, centerShift(group));
        save();
        start(best);
        for (auto& [id, group] : active) {
            if (group.size() < 2) continue;
            auto origin = best;
            int mid = centerShift(group);
            for (int d = -8; d <= 8; ++d) {
                translate(group, origin, mid + d);
                save();
            }
            for (int shift : {-2, -1, 1, 2}) {
                translate(group, origin, shift);
                save();
            }
            translate(group, best, 0);
        }

        // Pack unshared miss singletons to minimize 4-warp miss block idle waste and balance.
        start(best);
        vector<int> singletons;
        for (int i = 0; i < H; ++i) {
            auto c = menu[i][x[i]];
            if (!pool[c.l].cached && !pool[c.r].cached && pool[c.l].uses == 1 && pool[c.r].uses == 1)
                singletons.push_back(i);
        }
        if (!singletons.empty()) {
            for (int pass = 0; pass < 4; ++pass) {
                bool improved = false;
                if (pass % 2 == 1) reverse(singletons.begin(), singletons.end());
                for (int i : singletons) {
                    int n = int(menu[i].size());
                    int cur_k = x[i];
                    long long cur_sc = eval_score();
                    int best_k = cur_k;
                    int lo = max(1, n / 2 - 30), hi = min(n - 1, n / 2 + 30);
                    for (int k = lo; k <= hi; ++k) {
                        if (k == cur_k) continue;
                        remove_i(i); add_i(i, k);
                        long long sc = eval_score();
                        if (sc < cur_sc) { cur_sc = sc; best_k = k; }
                    }
                    remove_i(i); add_i(i, best_k);
                    if (best_k != cur_k) improved = true;
                }
                save();
                if (!improved) break;
            }
        }

        // Causal admission-gated sublinear EMA-GDSF cache retention.
        map<FragmentKey, int> deg;
        for (int i = 0; i < H; ++i) {
            int c = best[i];
            ++deg[{false, h[i].substr(0, c)}];
            ++deg[{true, h[i].substr(c)}];
        }
        for (const auto& fk : cache_) util_[fk] *= 0.35;
        const double admit_floor = 2.0 * avg_half;
        auto gain_of = [&](int d, size_t len) {
            return sqrt(double(d)) * (0.5 + 0.5 * double(len) / max(1.0, avg_half));
        };
        vector<pair<double, FragmentKey>> scored;
        for (const auto& fk : cache_) {
            auto it = deg.find(fk);
            if (it != deg.end()) {
                util_[fk] += 0.65 * gain_of(it->second, fk.seq.size());
            }
            scored.push_back({util_[fk], fk});
        }
        for (const auto& [fk, d] : deg) {
            if (cache_.count(fk)) continue;
            if (d >= 2 && double(d) * double(fk.seq.size()) >= admit_floor) {
                scored.push_back({gain_of(d, fk.seq.size()), fk});
            }
        }
        sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        if (int(scored.size()) > cap_) scored.resize(cap_);

        vector<FragmentKey> retain;
        retain.reserve(scored.size());
        cache_.clear();
        for (const auto& [sc, fk] : scored) {
            retain.push_back(fk);
            cache_.insert(fk);
            util_[fk] = sc;
        }
        ++epoch_idx_;
        return {best, retain};
    }
};
