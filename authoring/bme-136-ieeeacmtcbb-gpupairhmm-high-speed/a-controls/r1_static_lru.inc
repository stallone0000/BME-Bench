class StreamPlanner {
    int cap_;
    std::deque<FragmentKey> lru_;
public:
    explicit StreamPlanner(int cache_cap) : cap_(cache_cap) {}
    EpochPlan plan_epoch(const std::vector<std::string>& panel) {
        std::vector<int> cuts;
        std::set<FragmentKey> seen;
        std::vector<FragmentKey> touched;
        for (const auto& s : panel) {
            int c = int(s.size()) / 2;
            cuts.push_back(c);
            for (auto k : {FragmentKey{false, s.substr(0, c)}, FragmentKey{true, s.substr(c)}})
                if (seen.insert(k).second) touched.push_back(k);
        }
        for (const auto& k : touched) {
            auto it = std::find(lru_.begin(), lru_.end(), k);
            if (it != lru_.end()) lru_.erase(it);
            lru_.push_front(k);
        }
        while (int(lru_.size()) > cap_) lru_.pop_back();
        return {std::move(cuts), std::vector<FragmentKey>(lru_.begin(), lru_.end())};
    }
};
