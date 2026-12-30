// Control 3: Decoupled naive midpoint cut + LRU cache + resume=true
class StreamPlanner {
    int cap_;
    int tick_ = 0;
    std::map<FragmentKey, int> last_used_;
public:
    explicit StreamPlanner(int cache_cap) : cap_(cache_cap) {}
    EpochPlan plan_epoch(const std::vector<std::string>& panel) {
        ++tick_;
        std::vector<int> cuts;
        cuts.reserve(panel.size());
        std::set<FragmentKey> avail;
        for (const auto& [k, t] : last_used_) avail.insert(k);
        for (const auto& h : panel) {
            int c = int(h.size()) / 2;
            cuts.push_back(c);
            FragmentKey L{false, h.substr(0, c)};
            FragmentKey R{true, h.substr(c)};
            last_used_[L] = tick_;
            last_used_[R] = tick_;
            avail.insert(L);
            avail.insert(R);
        }
        std::vector<std::pair<int, FragmentKey>> ranked;
        for (const auto& k : avail) ranked.push_back({last_used_[k], k});
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        std::vector<FragmentKey> retain;
        std::map<FragmentKey, int> next_used;
        for (size_t i = 0; i < ranked.size() && int(retain.size()) < cap_; ++i) {
            retain.push_back(ranked[i].second);
            next_used[ranked[i].second] = ranked[i].first;
        }
        last_used_.swap(next_used);
        return {std::move(cuts), std::move(retain), true};
    }
};
