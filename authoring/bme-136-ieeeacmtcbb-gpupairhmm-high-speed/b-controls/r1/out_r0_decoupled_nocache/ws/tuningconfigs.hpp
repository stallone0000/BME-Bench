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
// Control: Round-0 style single-epoch trie+CD planner (no persistent GPU cache, retain={}).
class StreamPlanner {
    int cap_;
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
                double sc = (c + 120.0) / pref[panel[i].substr(0, c)]
                          + (n - c + 120.0) / suf[panel[i].substr(c)]
                          + 0.03 * std::abs(2 * c - n);
                if (sc < best_sc) { best_sc = sc; best_c = c; }
            }
            cuts[i] = best_c;
        }
        for (int pass = 0; pass < 2; ++pass) {
            std::unordered_map<std::string, int> lc, rc;
            for (int i = 0; i < H; ++i) {
                ++lc[panel[i].substr(0, cuts[i])];
                ++rc[panel[i].substr(cuts[i])];
            }
            for (int i = 0; i < H; ++i) {
                int n = int(panel[i].size());
                auto [lo, hi] = rngs[i];
                --lc[panel[i].substr(0, cuts[i])];
                --rc[panel[i].substr(cuts[i])];
                int best_c = cuts[i]; double best_sc = 1e18;
                for (int c = lo; c <= hi; ++c) {
                    double sc = (c + 120.0) / (lc[panel[i].substr(0, c)] + 1)
                              + (n - c + 120.0) / (rc[panel[i].substr(c)] + 1)
                              + 0.03 * std::abs(2 * c - n);
                    if (sc < best_sc) { best_sc = sc; best_c = c; }
                }
                cuts[i] = best_c;
                ++lc[panel[i].substr(0, cuts[i])];
                ++rc[panel[i].substr(cuts[i])];
            }
        }
        return {std::move(cuts), {}};
    }
};
// END EDIT
