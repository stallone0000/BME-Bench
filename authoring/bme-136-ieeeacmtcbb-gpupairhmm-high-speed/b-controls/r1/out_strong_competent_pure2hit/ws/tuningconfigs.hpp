// Modified extract: fixed layout and causal streaming panel planning interface. Apache-2.0.
template<int blocksize_, int groupsize_, int numItems_>
struct AlignmentThreadLayout{
    static constexpr int blocksize = blocksize_;
    static constexpr int groupsize = groupsize_;
    static constexpr int numItems = numItems_;
    static constexpr int tileSize = groupsize * numItems;
    static constexpr int groupsPerBlock = blocksize / groupsize;
};

template<int blocksize_, int groupsize_, int numItems_>
struct PairHMMKernelConfig{
    using AlignmentThreadLayout = AlignmentThreadLayout<blocksize_, groupsize_, numItems_>;

    static constexpr int blocksize = AlignmentThreadLayout::blocksize;
    static constexpr int groupsize = AlignmentThreadLayout::groupsize;
    static constexpr int numItems = AlignmentThreadLayout::numItems;
    static constexpr int tileSize = AlignmentThreadLayout::tileSize;
    static constexpr int groupsPerBlock = AlignmentThreadLayout::groupsPerBlock;
};

using Layout = PairHMMKernelConfig<32,32,4>;

// BEGIN EDIT
// Control: Strong competent baseline C — CD amortized cuts + strict 2-hit admission filter.
class StreamPlanner {
    int cap_;
    std::set<FragmentKey> cache_;
    std::map<FragmentKey, double> ema_;
    std::map<FragmentKey, int> seen_ep_;
public:
    explicit StreamPlanner(int cache_cap) : cap_(cache_cap) {}
    EpochPlan plan_epoch(const std::vector<std::string>& panel) {
        const int H = int(panel.size());
        std::unordered_map<std::string, int> pref, suf;
        std::vector<std::pair<int,int>> rngs(H);
        for (int i = 0; i < H; ++i) {
            int n = int(panel[i].size()), mid = n / 2, rad = std::max(2, n / 9);
            int lo = std::max(1, mid - rad), hi = std::min(n - 1, mid + rad);
            rngs[i] = {lo, hi};
            for (int c = lo; c <= hi; ++c) {
                ++pref[panel[i].substr(0, c)];
                ++suf[panel[i].substr(c)];
            }
        }
        std::vector<int> cuts(H);
        for (int i = 0; i < H; ++i) {
            int n = int(panel[i].size());
            auto [lo, hi] = rngs[i];
            int best_c = n / 2; double best_sc = 1e18;
            for (int c = lo; c <= hi; ++c) {
                std::string ls = panel[i].substr(0, c), rs = panel[i].substr(c);
                double lc = cache_.count({false, ls}) ? 0.0 : (c + 120.0) / pref[ls];
                double rc = cache_.count({true, rs}) ? 0.0 : (n - c + 120.0) / suf[rs];
                double sc = lc + rc + 0.03 * std::abs(2 * c - n);
                if (sc < best_sc) { best_sc = sc; best_c = c; }
            }
            cuts[i] = best_c;
        }
        for (int pass = 0; pass < 2; ++pass) {
            std::unordered_map<std::string, int> lcnt, rcnt;
            for (int i = 0; i < H; ++i) {
                ++lcnt[panel[i].substr(0, cuts[i])];
                ++rcnt[panel[i].substr(cuts[i])];
            }
            for (int i = 0; i < H; ++i) {
                int n = int(panel[i].size());
                auto [lo, hi] = rngs[i];
                --lcnt[panel[i].substr(0, cuts[i])];
                --rcnt[panel[i].substr(cuts[i])];
                int best_c = cuts[i]; double best_sc = 1e18;
                for (int c = lo; c <= hi; ++c) {
                    std::string ls = panel[i].substr(0, c), rs = panel[i].substr(c);
                    double lc = cache_.count({false, ls}) ? 0.0 : (c + 120.0) / (lcnt[ls] + 1);
                    double rc = cache_.count({true, rs}) ? 0.0 : (n - c + 120.0) / (rcnt[rs] + 1);
                    double sc = lc + rc + 0.03 * std::abs(2 * c - n);
                    if (sc < best_sc) { best_sc = sc; best_c = c; }
                }
                cuts[i] = best_c;
                ++lcnt[panel[i].substr(0, cuts[i])];
                ++rcnt[panel[i].substr(cuts[i])];
            }
        }
        std::map<FragmentKey, int> deg;
        for (int i = 0; i < H; ++i) {
            ++deg[{false, panel[i].substr(0, cuts[i])}];
            ++deg[{true, panel[i].substr(cuts[i])}];
        }
        for (auto& [k, v] : ema_) v *= 0.70;
        for (const auto& [k, d] : deg) { seen_ep_[k]++; ema_[k] += d; }
        std::vector<std::pair<double, FragmentKey>> cands;
        std::set<FragmentKey> avail = cache_;
        for (const auto& [k, d] : deg) avail.insert(k);
        for (const auto& k : avail) {
            if (cache_.count(k) || seen_ep_[k] >= 2) {
                cands.push_back({ema_[k] + (cache_.count(k) ? 1.0 : 0.0), k});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b){
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        if (int(cands.size()) > cap_) cands.resize(cap_);
        std::vector<FragmentKey> retain;
        cache_.clear();
        for (const auto& [sc, k] : cands) { retain.push_back(k); cache_.insert(k); }
        return {std::move(cuts), std::move(retain)};
    }
};
// END EDIT
