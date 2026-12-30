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
// Control: Very strong competent baseline D — CD amortized cuts + value-gated EMA-GDSF cache, NO warp packing/recentering.
class StreamPlanner {
    int cap_;
    std::set<FragmentKey> cache_;
    std::map<FragmentKey, double> util_;
public:
    explicit StreamPlanner(int cache_cap) : cap_(cache_cap) {}
    EpochPlan plan_epoch(const std::vector<std::string>& panel) {
        const int H = int(panel.size());
        long long sum_n = 0;
        std::unordered_map<std::string, int> pref, suf;
        std::vector<std::pair<int,int>> rngs(H);
        for (int i = 0; i < H; ++i) {
            int n = int(panel[i].size()), mid = n / 2, rad = std::max(2, n / 9);
            sum_n += n;
            int lo = std::max(1, mid - rad), hi = std::min(n - 1, mid + rad);
            rngs[i] = {lo, hi};
            for (int c = lo; c <= hi; ++c) {
                ++pref[panel[i].substr(0, c)];
                ++suf[panel[i].substr(c)];
            }
        }
        double avg_half = 0.5 * double(sum_n) / std::max(1, H);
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
        for (const auto& fk : cache_) util_[fk] *= 0.35;
        auto gain_of = [&](int d, size_t len) {
            return std::sqrt(double(d)) * (0.5 + 0.5 * double(len) / std::max(1.0, avg_half));
        };
        std::vector<std::pair<double, FragmentKey>> scored;
        for (const auto& fk : cache_) {
            auto it = deg.find(fk);
            if (it != deg.end()) util_[fk] += 0.65 * gain_of(it->second, fk.seq.size());
            scored.push_back({util_[fk], fk});
        }
        for (const auto& [fk, d] : deg) {
            if (cache_.count(fk)) continue;
            if (d >= 2 && double(d) * double(fk.seq.size()) >= 2.0 * avg_half) {
                scored.push_back({gain_of(d, fk.seq.size()), fk});
            }
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b){
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        if (int(scored.size()) > cap_) scored.resize(cap_);
        std::vector<FragmentKey> retain;
        cache_.clear();
        for (const auto& [sc, fk] : scored) { retain.push_back(fk); cache_.insert(fk); util_[fk] = sc; }
        return {std::move(cuts), std::move(retain)};
    }
};
// END EDIT
