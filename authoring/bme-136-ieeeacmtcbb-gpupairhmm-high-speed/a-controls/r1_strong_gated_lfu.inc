class StreamPlanner {
    int cap_;
    std::deque<FragmentKey> lru_;
    std::map<FragmentKey, int> total_hits_;
    std::set<FragmentKey> cache_;
public:
    explicit StreamPlanner(int cache_cap) : cap_(cache_cap) {}
    EpochPlan plan_epoch(const std::vector<std::string>& h) {
        using namespace std;
        int H = int(h.size());
        vector<int> best_cuts(H);
        unordered_map<string, int> fl, fr;
        for (const auto& s : h) {
            int n = int(s.size());
            for (int c = 1; c < n; ++c) { fl[s.substr(0, c)]++; fr[s.substr(c)]++; }
        }
        for (int i = 0; i < H; ++i) {
            int n = int(h[i].size());
            double best_sc = 1e18;
            int bk = n / 2;
            for (int c = 1; c < n; ++c) {
                string L = h[i].substr(0, c), R = h[i].substr(c);
                double cl = cache_.count({false, L}) ? 0.0 : double(c) / fl[L];
                double cr = cache_.count({true, R}) ? 0.0 : double(n - c) / fr[R];
                double sc = cl + cr + 0.18 * abs(2 * c - n);
                if (sc < best_sc) { best_sc = sc; bk = c; }
            }
            best_cuts[i] = bk;
        }
        unordered_map<string, int> ul, ur;
        for (int i = 0; i < H; ++i) { ul[h[i].substr(0, best_cuts[i])]++; ur[h[i].substr(best_cuts[i])]++; }
        for (int pass = 0; pass < 4; ++pass) {
            bool ch = false;
            for (int i = 0; i < H; ++i) {
                int n = int(h[i].size());
                string oL = h[i].substr(0, best_cuts[i]), oR = h[i].substr(best_cuts[i]);
                ul[oL]--; ur[oR]--;
                int bk = best_cuts[i]; double bsc = 1e18;
                for (int c = 1; c < n; ++c) {
                    string L = h[i].substr(0, c), R = h[i].substr(c);
                    double cl = (cache_.count({false, L}) || ul[L] > 0) ? 0.0 : (120.0 + c);
                    double cr = (cache_.count({true, R}) || ur[R] > 0) ? 0.0 : (120.0 + (n - c));
                    double sc = cl + cr + 0.5 * abs(2 * c - n);
                    if (sc < bsc) { bsc = sc; bk = c; }
                }
                if (bk != best_cuts[i]) ch = true;
                best_cuts[i] = bk;
                ul[h[i].substr(0, bk)]++; ur[h[i].substr(bk)]++;
            }
            if (!ch) break;
        }
        map<FragmentKey, int> deg;
        vector<FragmentKey> touched;
        for (int i = 0; i < H; ++i) {
            for (auto k : {FragmentKey{false, h[i].substr(0, best_cuts[i])}, FragmentKey{true, h[i].substr(best_cuts[i])}})
                if (deg[k]++ == 0) touched.push_back(k);
        }
        vector<FragmentKey> ret;
        if (2 == 1) {
            for (const auto& k : touched) {
                auto it = find(lru_.begin(), lru_.end(), k);
                if (it != lru_.end()) { lru_.erase(it); lru_.push_front(k); }
                else if (deg[k] >= 2) lru_.push_front(k);
            }
            while (int(lru_.size()) > cap_) lru_.pop_back();
            ret.assign(lru_.begin(), lru_.end());
        } else {
            for (const auto& [k, d] : deg) total_hits_[k] += d;
            set<FragmentKey> elig = cache_;
            for (const auto& [k, d] : deg) if (d >= 2) elig.insert(k);
            ret.assign(elig.begin(), elig.end());
            sort(ret.begin(), ret.end(), [&](const FragmentKey& a, const FragmentKey& b) {
                int ha = total_hits_[a], hb = total_hits_[b];
                return ha != hb ? ha > hb : a < b;
            });
            if (int(ret.size()) > cap_) ret.resize(cap_);
        }
        cache_.clear();
        for (const auto& k : ret) cache_.insert(k);
        return {std::move(best_cuts), std::move(ret)};
    }
};
