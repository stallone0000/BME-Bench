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
// Control: Strong competent baseline A — CD amortized cuts with cache-hit awareness + LRU cache.
class StreamPlanner {
    int cap_;
    std::set<FragmentKey> cache_;
    std::vector<FragmentKey> lru_;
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
        std::vector<FragmentKey> used;
        std::set<FragmentKey> seen;
        for (int i = 0; i < H; ++i) {
            FragmentKey lk{false, panel[i].substr(0, cuts[i])};
            FragmentKey rk{true, panel[i].substr(cuts[i])};
            if (seen.insert(lk).second) used.push_back(lk);
            if (seen.insert(rk).second) used.push_back(rk);
        }
        std::vector<FragmentKey> nxt;
        for (const auto& k : lru_) if (cache_.count(k) && !seen.count(k)) nxt.push_back(k);
        for (const auto& k : used) nxt.push_back(k);
        std::vector<FragmentKey> retain;
        if (int(nxt.size()) > cap_) retain.assign(nxt.end() - cap_, nxt.end());
        else retain = nxt;
        lru_ = retain;
        cache_.clear();
        cache_.insert(retain.begin(), retain.end());
        return {std::move(cuts), std::move(retain)};
    }
};
// END EDIT
