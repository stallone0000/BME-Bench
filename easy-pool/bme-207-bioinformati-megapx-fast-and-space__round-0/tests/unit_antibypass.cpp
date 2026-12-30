#include "engine_instrumented.hpp"
#include "mutate.cpp"
#include "hibf_util.cpp"

#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace verifier_unit_ns {

Keys reference_expand(Mutate& m, const std::string& seq, int loss) {
    // Use canonical Mutate::calculateQmerScore and exact digit table independently
    const char aa[20] = {'A','C','D','E','F','G','H','I','K','L','M','N','P','Q','R','S','T','V','W','Y'};
    int mat[20][20];
    for (int i = 0; i < 20; ++i) {
        for (int j = 0; j < 20; ++j) {
            mat[i][j] = m.scoreGetter(i, j);
        }
    }
    Keys out;
    size_t st = 0;
    while (st <= seq.size()) {
        size_t star = seq.find('*', st);
        size_t en = (star == std::string::npos) ? seq.size() : star;
        if (en >= st + 5) {
            for (size_t i = st; i + 5 <= en; ++i) {
                int d[5];
                int self_s = 0;
                for (int p = 0; p < 5; ++p) {
                    d[p] = static_cast<int>(AminoAcidsProcessing::mapCharToIndex(seq[i + p]));
                    self_s += mat[d[p]][d[p]];
                }
                int min_s = self_s - loss;
                // 5-level DFS with upper bound pruning
                int best_rem[6] = {0, 0, 0, 0, 0, 0};
                for (int p = 4; p >= 0; --p) {
                    int mx = -1000;
                    for (int q = 0; q < 20; ++q) mx = std::max(mx, mat[d[p]][q]);
                    best_rem[p] = best_rem[p + 1] + mx;
                }
                auto dfs = [&](auto&& self, int pos, int cur_s, Key cur_k) -> void {
                    if (cur_s + best_rem[pos] < min_s) return;
                    if (pos == 5) {
                        out.push_back(cur_k);
                        return;
                    }
                    for (int q = 0; q < 20; ++q) {
                        int ns = cur_s + mat[d[pos]][q];
                        if (ns + best_rem[pos + 1] >= min_s) {
                            self(self, pos + 1, ns, cur_k * 20u + static_cast<Key>(q));
                        }
                    }
                };
                dfs(dfs, 0, 0, 0u);
            }
        }
        if (star == std::string::npos) break;
        st = star + 1;
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    (void)aa;
    return out;
}

bool layout_equal(const Layout& a, const Layout& b) {
    if (a.size() != b.size()) return false;
    for (size_t p = 0; p < a.size(); ++p) {
        if (a[p].rows != b[p].rows || a[p].hashes != b[p].hashes || a[p].lanes.size() != b[p].lanes.size()) {
            return false;
        }
        for (size_t j = 0; j < a[p].lanes.size(); ++j) {
            if (a[p].lanes[j].labels != b[p].lanes[j].labels ||
                a[p].lanes[j].words != b[p].lanes[j].words) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace verifier_unit_ns

int main() {
    Mutate mutate("src/scores");

    // 1. Direct unit test of Mutate::mutateSingleSequenceHashes
    const std::vector<std::pair<std::string, int>> valid_cases = {
        {"AAAAA*WW*YYYYY", 4},
        {"ACDE*FGHI*ILKMP", 4},
        {"MPEPTIDEK*CHWYV", 5},
        {"AC*DFGH*QRSTV*WWWWW", 5},
    };

    for (const auto& [seq, loss] : valid_cases) {
        Keys got = mutate.mutateSingleSequenceHashes(seq, loss);
        std::sort(got.begin(), got.end());
        auto dup_it = std::adjacent_find(got.begin(), got.end());
        if (dup_it != got.end()) {
            std::cerr << "FAIL: mutateSingleSequenceHashes returned duplicate key " << *dup_it << "\n";
            return 1;
        }
        Keys exp = verifier_unit_ns::reference_expand(mutate, seq, loss);
        if (got != exp) {
            std::cerr << "FAIL: mutateSingleSequenceHashes mismatch for seq=" << seq
                      << " loss=" << loss << " got_sz=" << got.size() << " exp_sz=" << exp.size() << "\n";
            return 1;
        }
    }

    // 2. Direct unit test of HIBF::partition determinism & query-independence
    std::vector<std::string> mini_prots = {
        "MPEPTIDEKACDEFGHIKLMNPQRSTVWY*ACDEFGHIKLMNPQRSTVWY",
        "MPEPTIDEKACDEFGHIKLMNPQRSTVWY*GHIKLMNPQRSTVWYACDEF",
        "MPEPTIDEKACDEFGHIKLMNPQRSTVWY*KLMNPQRSTVWYACDEFGHI",
        "MPEPTIDEKACDEFGHIKLMNPQRSTVWY*PQRSTVWYACDEFGHIKLMN",
        "YYYYYWWWWWCCCCC*ACDEFGHIKLMNPQRSTVWY",
        "YYYYYWWWWWCCCCC*GHIKLMNPQRSTVWYACDEF",
        "YYYYYWWWWWCCCCC*KLMNPQRSTVWYACDEFGHI",
        "YYYYYWWWWWCCCCC*PQRSTVWYACDEFGHIKLMN",
    };
    Bins bins;
    for (const auto& s : mini_prots) {
        bins.push_back(mutate.mutateSingleSequenceHashes(s, 4));
    }

    HIBF engine;
    Layout lay1 = engine.partition(bins);
    Layout lay2 = engine.partition(bins);
    if (lay1.empty()) {
        std::cerr << "FAIL: partition returned empty layout\n";
        return 1;
    }
    if (!verifier_unit_ns::layout_equal(lay1, lay2)) {
        std::cerr << "FAIL: partition is non-deterministic across repeated calls\n";
        return 1;
    }

    // 3. Anti-bypass test: verify HIBF::multiIndexing invokes buildSingleIBF for every panel
    uint64_t expected_panels = lay1.size();
    uint64_t expected_lanes = 0;
    for (const auto& p : lay1) expected_lanes += p.lanes.size();

    std::vector<Query> queries;
    for (const std::string& qs : {"MPEPTIDEK", "YYYYYWWWWW", "ACDEFGHIKL", "WWWWWWWW"}) {
        Query q;
        q.percent = 80;
        for (const auto& w : qMerizeSequence(qs, 5)) q.words.push_back(encode(w));
        queries.push_back(std::move(q));
    }

    g_verifier_build_single_ibf_calls.store(0);
    g_verifier_build_single_ibf_lanes.store(0);

    std::ostringstream sink;
    auto* orig_buf = std::cout.rdbuf(sink.rdbuf());
    engine.multiIndexing(bins, lay1, queries);
    std::cout.rdbuf(orig_buf);

    uint64_t calls = g_verifier_build_single_ibf_calls.load();
    uint64_t lanes_seen = g_verifier_build_single_ibf_lanes.load();
    if (calls < expected_panels || lanes_seen < expected_lanes) {
        std::cerr << "FAIL: anti-bypass check failed: multiIndexing did not execute through buildSingleIBF "
                  << "(calls=" << calls << " expected>=" << expected_panels
                  << ", lanes=" << lanes_seen << " expected>=" << expected_lanes << ")\n";
        return 1;
    }

    std::cout << "{\"ok\":true,\"mutate_unit_cases\":" << valid_cases.size()
              << ",\"partition_deterministic\":true"
              << ",\"buildSingleIBF_calls\":" << calls
              << ",\"buildSingleIBF_lanes\":" << lanes_seen
              << ",\"expected_panels\":" << expected_panels
              << ",\"expected_lanes\":" << expected_lanes << "}\n";
    return 0;
}
