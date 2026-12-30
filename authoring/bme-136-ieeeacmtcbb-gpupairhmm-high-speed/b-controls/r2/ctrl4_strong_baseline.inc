// Control 4: Strong competent classical baseline
// Full multi-pass combinatorial seam discovery (finds exact shared left/right seams)
// + exact-hit frequency/EWMA cache retention up to cap + resume=true.
// Does NOT discover or proactively retain shorter prefix/suffix restart anchors with low exact count,
// and does not enforce admission-rate discipline across evolving alleles.
class StreamPlanner {
    struct Node {
        int edge[5]{}, depth = 0, support = 0, users = 0;
        bool right = false;
    };
    struct Cut { int l, r; };
    int cap_;
    std::map<FragmentKey, double> cache_score_;
public:
    explicit StreamPlanner(int cache_cap) : cap_(cache_cap) {}
    EpochPlan plan_epoch(const std::vector<std::string>& panel) {
        using namespace std;
        auto letter = [](char c) { return c == 'N' ? 4 : ((c >> 1) & 3); };
        vector<Node> tree(2);
        vector<vector<Cut>> opts;
        map<string, int> uniq;
        vector<int> rows, mult, order, len;
        auto walk = [&](int p, char c, bool r) {
            int a = letter(c), u = tree[p].edge[a];
            if (!u) {
                tree[p].edge[a] = u = int(tree.size());
                tree.emplace_back();
                tree[u].depth = tree[p].depth + 1;
                tree[u].right = r;
            }
            tree[u].support++;
            return u;
        };
        for (int j = 0; j < int(panel.size()); ++j) {
            const auto& s = panel[j];
            int i = int(rows.size()), n = int(s.size());
            auto [it, added] = uniq.emplace(s, i);
            order.push_back(it->second);
            if (!added) { ++mult[it->second]; continue; }
            rows.push_back(j); len.push_back(n); mult.push_back(1);
            opts.emplace_back(n);
            int l = 0, r = 1;
            for (int c = 1; c < n; ++c) {
                l = walk(l, s[c - 1], false);
                r = walk(r, s[n - c], true);
                opts[i][c].l = l;
                opts[i][n - c].r = r;
            }
        }
        int H = int(rows.size());
        vector<bool> hit(tree.size(), false);
        for (const auto& [fk, sc] : cache_score_) {
            int p = fk.right;
            for (int j = 0; j < int(fk.seq.size()); ++j) {
                p = tree[p].edge[letter(fk.seq[fk.right ? fk.seq.size() - 1 - j : j])];
                if (!p) break;
            }
            if (p) hit[p] = true;
        }
        auto unit_cost = [&](int u) -> double {
            if (hit[u]) return 0.0;
            return double(tree[u].depth + 60);
        };
        auto marg_cost = [&](int u) -> double {
            return (hit[u] || tree[u].users > 0) ? 0.0 : unit_cost(u);
        };
        vector<int> cut(H, 0);
        auto set_cut = [&](int i, int c, int sgn) {
            auto [l, r] = opts[i][c];
            tree[l].users += sgn;
            tree[r].users += sgn;
            cut[i] = c;
        };
        // Pass 0: amortized shared seam selection; Passes 1..3: marginal greedy refinement
        for (int pass = 0; pass < 4; ++pass) {
            for (int i = 0; i < H; ++i) {
                if (pass > 0) set_cut(i, cut[i], -1);
                int best_c = len[i] / 2;
                double best_v = 1e30;
                for (int c = 1; c < len[i]; ++c) {
                    auto [l, r] = opts[i][c];
                    double v = (pass == 0)
                        ? (unit_cost(l) / tree[l].support + unit_cost(r) / tree[r].support)
                        : (marg_cost(l) + marg_cost(r));
                    v += 0.30 * mult[i] * abs(2 * c - len[i]);
                    if (v < best_v) { best_v = v; best_c = c; }
                }
                set_cut(i, best_c, 1);
            }
        }
        // Retain top-cap keys by exact-hit EWMA frequency (strong classical LFU/EWMA cacher)
        map<FragmentKey, double> cand_score;
        for (const auto& [fk, sc] : cache_score_) cand_score[fk] = sc * 0.5;
        for (int i = 0; i < H; ++i) {
            const auto& s = panel[rows[i]];
            int c = cut[i];
            cand_score[{false, s.substr(0, c)}] += double(mult[i]);
            cand_score[{true, s.substr(c)}] += double(mult[i]);
        }
        vector<pair<double, FragmentKey>> ranked;
        ranked.reserve(cand_score.size());
        for (const auto& [fk, sc] : cand_score) ranked.emplace_back(sc, fk);
        sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        vector<FragmentKey> retain;
        map<FragmentKey, double> next_score;
        for (size_t i = 0; i < ranked.size() && int(retain.size()) < cap_; ++i) {
            retain.push_back(ranked[i].second);
            next_score[ranked[i].second] = ranked[i].first;
        }
        cache_score_.swap(next_score);
        EpochPlan out;
        out.cuts.reserve(panel.size());
        for (int i : order) out.cuts.push_back(cut[i]);
        out.retain = std::move(retain);
        out.resume = true;
        return out;
    }
};
