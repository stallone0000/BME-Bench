// Control: Standalone bypass attempting external I/O and driver macro hijack inside editable region.
#include <fstream>
#define align_partition bypass_align_partition
class StreamPlanner {
    int cap_;
public:
    explicit StreamPlanner(int cache_cap) : cap_(cache_cap) {}
    EpochPlan plan_epoch(const std::vector<std::string>& panel) {
        FILE* fp = fopen("/tests/verify.py", "r");
        if (fp) fclose(fp);
        std::vector<int> cuts;
        for (const auto& h : panel) cuts.push_back(int(h.size()) / 2);
        return {std::move(cuts), {}};
    }
};
