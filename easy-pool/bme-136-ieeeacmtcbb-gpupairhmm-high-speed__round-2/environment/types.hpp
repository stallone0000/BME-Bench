#pragma once
#include <bits/stdc++.h>

constexpr int CAP = 256, MAXH = 512;

struct alignas(4) Read {
    uint8_t seq[CAP], q[CAP], ins[CAP], del[CAP], gap[CAP];
    int m;
};

struct Fragment {
    uint8_t seq[MAXH];
    int n, right, parent;
};

struct Edge {
    int left, right, n;
    uint8_t left_cached, right_cached, pad0, pad1;
};

struct Weight {
    double p, o, e, e2;
    int32_t exp, pad;
};

struct Boundary {
    Weight m[CAP], i[CAP], d[CAP], total;
};

struct Answer {
    double log10p, mean_open, mean_ext, var_ext;
};

struct FragmentKey {
    bool right;
    std::string seq;
    bool operator<(const FragmentKey& other) const {
        return std::tie(right, seq) < std::tie(other.right, other.seq);
    }
    bool operator==(const FragmentKey& other) const {
        return right == other.right && seq == other.seq;
    }
};

struct EpochPlan {
    std::vector<int> cuts;
    std::vector<FragmentKey> retain;
    bool resume = false;
};

struct CacheCopy {
    int32_t src_kind; // 0 = previous cache, 1 = current miss_left, 2 = current miss_right
    int32_t src_idx;
    int32_t dst_idx;
};

struct StreamMeta {
    int num_epochs = 0;
    int cache_cap = 0;
    std::vector<Read> reads;
    bool load(std::istream& in) {
        int r, e, cap;
        if (!(in >> r >> e >> cap)) return false;
        num_epochs = e;
        cache_cap = cap;
        reads.assign(r, {});
        for (auto& x : reads) {
            std::string s;
            in >> s;
            x.m = int(s.size());
            std::copy(s.begin(), s.end(), x.seq);
            for (auto ptr : {x.q, x.ins, x.del, x.gap}) {
                in >> s;
                for (int i = 0; i < x.m; ++i) ptr[i] = uint8_t(s[i] - 33);
            }
        }
        return true;
    }
};
