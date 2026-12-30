#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

int32_t lev_bytes(const uint8_t* a, int32_t n, const uint8_t* b, int32_t m) {
    if (n < m) {
        std::swap(a, b);
        std::swap(n, m);
    }
    if (m == 0) {
        return n;
    }
    std::vector<int32_t> prev(static_cast<size_t>(m) + 1);
    std::vector<int32_t> curr(static_cast<size_t>(m) + 1);
    for (int32_t j = 0; j <= m; ++j) {
        prev[j] = j;
    }
    for (int32_t i = 1; i <= n; ++i) {
        curr[0] = i;
        const uint8_t ca = a[i - 1];
        for (int32_t j = 1; j <= m; ++j) {
            const int32_t cost = (ca == b[j - 1]) ? 0 : 1;
            int32_t best = prev[j] + 1;
            const int32_t ins = curr[j - 1] + 1;
            const int32_t sub = prev[j - 1] + cost;
            if (ins < best) best = ins;
            if (sub < best) best = sub;
            curr[j] = best;
        }
        std::swap(prev, curr);
    }
    return prev[m];
}

}  // namespace

extern "C" {

int32_t lev_u8(const uint8_t* a, int32_t n, const uint8_t* b, int32_t m) {
    return lev_bytes(a, n, b, m);
}

void batch_seq_metrics(
    const uint8_t* gapped_s1,
    int32_t n_rows,
    int32_t width,
    int32_t n_paths,
    int32_t n_depths,
    int32_t* out_e,
    int32_t* out_t,
    int32_t* out_l,
    int32_t* out_stop
) {
    std::vector<std::string> seqs(static_cast<size_t>(n_rows));
    for (int32_t r = 0; r < n_rows; ++r) {
        const uint8_t* row = gapped_s1 + static_cast<size_t>(r) * width;
        std::string s;
        s.reserve(static_cast<size_t>(width));
        for (int32_t c = 0; c < width; ++c) {
            if (row[c] != static_cast<uint8_t>('*')) {
                s.push_back(static_cast<char>(row[c]));
            }
        }
        seqs[static_cast<size_t>(r)] = std::move(s);
    }
    const std::string& F = seqs[static_cast<size_t>(n_rows - 1)];
    const int32_t lenF = static_cast<int32_t>(F.size());
    std::unordered_map<std::string, int32_t> cache_F;
    cache_F.reserve(static_cast<size_t>(n_rows) * 2);
    cache_F.emplace(F, 0);

    for (int32_t i = 0; i < n_paths; ++i) {
        const int32_t base = i * n_depths;
        int32_t stop_j = n_depths - 1;
        for (int32_t j = 1; j < n_depths; ++j) {
            if (seqs[static_cast<size_t>(base + j)] == seqs[static_cast<size_t>(base + j - 1)]) {
                stop_j = j;
                break;
            }
        }
        out_stop[i] = stop_j;

        for (int32_t j = 0; j < n_depths; ++j) {
            const int32_t idx = base + j;
            const std::string& S = seqs[static_cast<size_t>(idx)];
            int32_t e = 0;
            auto it = cache_F.find(S);
            if (it != cache_F.end()) {
                e = it->second;
            } else {
                e = lev_bytes(
                    reinterpret_cast<const uint8_t*>(S.data()),
                    static_cast<int32_t>(S.size()),
                    reinterpret_cast<const uint8_t*>(F.data()),
                    lenF
                );
                cache_F.emplace(S, e);
            }
            int32_t t = 0;
            if (j == n_depths - 1) {
                t = e;
            } else {
                const std::string& B = seqs[static_cast<size_t>(idx + 1)];
                if (S != B) {
                    t = lev_bytes(
                        reinterpret_cast<const uint8_t*>(S.data()),
                        static_cast<int32_t>(S.size()),
                        reinterpret_cast<const uint8_t*>(B.data()),
                        static_cast<int32_t>(B.size())
                    );
                }
            }
            out_e[idx] = e;
            out_t[idx] = t;
            out_l[idx] = static_cast<int32_t>(S.size()) - lenF;
        }
    }
}

}  // extern "C"
