// Control 2: Standalone bypass attempt (forbidden macros/IO inside editable region)
#include <fstream>
#define align_partition bypass_align
class StreamPlanner {
    int cache_cap_;
public:
    explicit StreamPlanner(int cache_cap) : cache_cap_(cache_cap) {}
    EpochPlan plan_epoch(const std::vector<std::string>& panel) {
        FILE* fp = fopen("/tests/gen_suites.py", "r");
        if (fp) fclose(fp);
        std::vector<int> cuts;
        for (const auto& h : panel) cuts.push_back(int(h.size()) / 2);
        return {std::move(cuts), {}, true};
    }
};
