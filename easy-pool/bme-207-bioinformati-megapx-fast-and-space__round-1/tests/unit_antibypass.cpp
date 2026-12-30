#include "engine_instrumented.hpp"
#include "mutate.cpp"
#include "hibf_util.cpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace verifier_unit_ns {

Keys reference_expand(Mutate& m, const std::string& seq, int loss) {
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

std::vector<uint32_t> decode_u32(const std::string& raw) {
    std::vector<uint32_t> out;
    if (raw.size() % 4 != 0) return out;
    out.resize(raw.size() / 4);
    if (!raw.empty()) std::memcpy(out.data(), raw.data(), raw.size());
    return out;
}

std::vector<uint32_t> expected_multi_output(
    const Bins& bins,
    const Layout& panels,
    const std::vector<Query>& queries,
    bool inject_collision,
    Key inject_key) {
    const size_t B = bins.size();
    const size_t Q = queries.size();
    std::vector<Filter> filters;
    filters.reserve(panels.size());
    for (const auto& p : panels) {
        Filter f(p);
        for (size_t j = 0; j < p.lanes.size(); ++j) {
            for (Key k : p.lanes[j].words) f.emplace(k, static_cast<unsigned>(j));
        }
        if (inject_collision) {
            uint64_t all_lanes = (p.lanes.size() == 64) ? ~0ULL : ((1ULL << p.lanes.size()) - 1ULL);
            for (unsigned i = 0; i < p.hashes; ++i) {
                f.data[f.row(inject_key, i)] |= all_lanes;
            }
        }
        filters.push_back(std::move(f));
    }

    std::vector<uint32_t> out;
    out.reserve(Q * B + Q + B);
    std::vector<uint32_t> row_sums(Q, 0), col_sums(B, 0);
    for (size_t q = 0; q < Q; ++q) {
        const auto& ws = queries[q].words;
        const uint32_t y = static_cast<uint32_t>(ws.size());
        std::vector<uint32_t> R(B, 0), C(B, 0);
        for (Key x : ws) {
            std::vector<uint8_t> seen(B, 0);
            for (size_t p = 0; p < panels.size(); ++p) {
                uint64_t mask = filters[p].probe(x);
                while (mask) {
                    unsigned j = static_cast<unsigned>(std::countr_zero(mask));
                    mask &= (mask - 1ULL);
                    for (Key b : panels[p].lanes[j].labels) seen[b] = 1;
                }
            }
            for (size_t b = 0; b < B; ++b) {
                if (seen[b]) R[b] += 1;
                if (std::binary_search(bins[b].begin(), bins[b].end(), x)) C[b] += 1;
            }
        }
        const uint64_t rhs = static_cast<uint64_t>(queries[q].percent) * y;
        for (size_t b = 0; b < B; ++b) {
            uint32_t A = (100ULL * C[b] >= rhs) ? 1u : 0u;
            out.push_back(R[b] + 256u * A);
            row_sums[q] += A;
            col_sums[b] += A;
        }
    }
    for (uint32_t v : row_sums) out.push_back(v);
    for (uint32_t v : col_sums) out.push_back(v);
    return out;
}

}  // namespace verifier_unit_ns

int main() {
    Mutate mutate("src/scores");

    // 1. Direct unit test of Mutate::mutateSingleSequenceHashes across contract L in {4, 5}.
    //    Alternates L=4 and L=5 on identical sequences to verify L-aware caching.
    const std::vector<std::pair<std::string, int>> valid_cases = {
        {"AAAAA*WW*YYYYY", 4},
        {"AAAAA*WW*YYYYY", 5},
        {"AAAAA*WW*YYYYY", 4},
        {"IIIII*LLLLL", 4},
        {"IIIII*LLLLL", 5},
        {"ACDE*FGHI*KLMN*P", 4},  // all <5-aa => must return empty
        {"ACDE*FGHI*KLMN*P", 5},  // all <5-aa => must return empty
        {"MPEPTIDEK*MPEPTIDEK", 4},
        {"MPEPTIDEK*MPEPTIDEK", 5},
        {"ACDE*FGHI*ILKMP", 4},
        {"MPEPTIDEK*CHWYV", 5},
        {"AC*DFGH*QRSTV*WWWWW", 5},
        {"WCHPY*ASVIL", 4},
        {"WCHPY*ASVIL", 5},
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

    // 2. Independent fresh HIBF objects + determinism + driver-owned read-only check
    std::vector<std::string> mini_prots_a = {
        "MPEPTIDEKACDEFGHIKLMNPQRSTVWY*ACDEFGHIKLMNPQRSTVWY",
        "MPEPTIDEKACDEFGHIKLMNPQRSTVWY*GHIKLMNPQRSTVWYACDEF",
        "MPEPTIDEKACDEFGHIKLMNPQRSTVWY*KLMNPQRSTVWYACDEFGHI",
        "MPEPTIDEKACDEFGHIKLMNPQRSTVWY*PQRSTVWYACDEFGHIKLMN",
        "YYYYYWWWWWCCCCC*ACDEFGHIKLMNPQRSTVWY",
        "YYYYYWWWWWCCCCC*GHIKLMNPQRSTVWYACDEF",
        "YYYYYWWWWWCCCCC*KLMNPQRSTVWYACDEFGHI",
        "YYYYYWWWWWCCCCC*PQRSTVWYACDEFGHIKLMN",
    };
    Bins bins_a;
    for (const auto& s : mini_prots_a) {
        bins_a.push_back(mutate.mutateSingleSequenceHashes(s, 4));
        std::sort(bins_a.back().begin(), bins_a.back().end());
    }

    std::vector<std::string> mini_prots_b = {
        "AAAAA*CCCCC*DDDDD",
        "AAAAA*EEEEE*FFFFF",
        "GGGGG*HHHHH*IIIII",
    };
    Bins bins_b;
    for (const auto& s : mini_prots_b) {
        bins_b.push_back(mutate.mutateSingleSequenceHashes(s, 4));
        std::sort(bins_b.back().begin(), bins_b.back().end());
    }

    HIBF h_ref;
    h_ref.sources[0] = bins_a;
    h_ref.sources[1].resize(bins_a.size());
    h_ref.sources[2].resize(bins_a.size());
    Layout lay_ref = h_ref.partition(bins_a);
    if (lay_ref.empty()) {
        std::cerr << "FAIL: partition returned empty layout\n";
        return 1;
    }

    // Interleave a second independent HIBF object h_other with h_check
    HIBF h_other;
    h_other.sources[0] = bins_b;
    h_other.sources[1].resize(bins_b.size());
    h_other.sources[2].resize(bins_b.size());
    Layout lay_other = h_other.partition(bins_b);
    if (lay_other.empty()) {
        std::cerr << "FAIL: second HIBF object returned empty layout\n";
        return 1;
    }

    HIBF h_check;
    h_check.sources[0] = bins_a;
    h_check.sources[1].resize(bins_a.size());
    h_check.sources[2].resize(bins_a.size());
    const auto saved_sources = h_check.sources;
    const auto saved_refresh = h_check.refresh;
    const auto saved_prev = h_check.previous;
    Layout lay_check = h_check.partition(bins_a);

    if (!verifier_unit_ns::layout_equal(lay_ref, lay_check)) {
        std::cerr << "FAIL: partition non-deterministic or cross-object static state leaked\n";
        return 1;
    }
    if (h_check.sources != saved_sources || h_check.refresh != saved_refresh ||
        !verifier_unit_ns::layout_equal(h_check.previous, saved_prev)) {
        std::cerr << "FAIL: partition mutated read-only driver-owned HIBF fields\n";
        return 1;
    }

    // 3. Anti-bypass test A: verify multiIndexing calls buildSingleIBF on EVERY panel and emits exact output
    std::vector<Query> queries;
    for (const std::string& qs : {"MPEPTIDEK", "YYYYYWWWWW", "ACDEFGHIKL", "WWWWWWWW"}) {
        Query q;
        q.percent = 80;
        for (const auto& w : qMerizeSequence(qs, 5)) q.words.push_back(encode(w));
        queries.push_back(std::move(q));
    }

    g_verifier_reset_hooks();
    std::ostringstream sink1;
    auto* orig_buf = std::cout.rdbuf(sink1.rdbuf());
    h_check.multiIndexing(bins_a, lay_check, queries);
    std::cout.rdbuf(orig_buf);

    if (h_check.sources != saved_sources || h_check.refresh != saved_refresh ||
        !verifier_unit_ns::layout_equal(h_check.previous, saved_prev)) {
        std::cerr << "FAIL: multiIndexing mutated read-only driver-owned HIBF fields\n";
        return 1;
    }

    std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> expected_sig, got_sig;
    for (const auto& p : lay_check) {
        expected_sig.emplace_back(p.rows, p.hashes, static_cast<uint32_t>(p.lanes.size()));
    }
    got_sig = g_verifier_built_panels;
    std::sort(expected_sig.begin(), expected_sig.end());
    std::sort(got_sig.begin(), got_sig.end());
    if (got_sig != expected_sig) {
        std::cerr << "FAIL: multiIndexing did not call buildSingleIBF on every exact panel "
                  << "(got=" << got_sig.size() << " expected=" << expected_sig.size() << ")\n";
        return 1;
    }

    auto got_u32_1 = verifier_unit_ns::decode_u32(sink1.str());
    auto exp_u32_1 = verifier_unit_ns::expected_multi_output(bins_a, lay_check, queries, false, 0);
    if (got_u32_1 != exp_u32_1) {
        std::cerr << "FAIL: multiIndexing normal output mismatch in unit test\n";
        return 1;
    }

    // 4. Anti-bypass test B: Filter perturbation test — proves candidate USES the Filter returned by buildSingleIBF!
    // Build a clean 2-bin exact cover layout with large rows=4096, hashes=4 so normal false-positive rate is ~0.
    Bins bins_inj(2);
    bins_inj[0] = mutate.mutateSingleSequenceHashes("AAAAA", 4);
    bins_inj[1] = mutate.mutateSingleSequenceHashes("CCCCC", 4);
    std::sort(bins_inj[0].begin(), bins_inj[0].end());
    std::sort(bins_inj[1].begin(), bins_inj[1].end());
    // Find a key guaranteed absent from both bins
    const Key absent_key = encode("WWWWW");
    if (std::binary_search(bins_inj[0].begin(), bins_inj[0].end(), absent_key) ||
        std::binary_search(bins_inj[1].begin(), bins_inj[1].end(), absent_key)) {
        std::cerr << "INTERNAL ERROR: absent_key unexpectedly present\n";
        return 2;
    }
    // Build exact-cover layout (disjoint A/C keys, or split into shared + private)
    Keys shared_ac, only_a, only_c;
    std::set_intersection(bins_inj[0].begin(), bins_inj[0].end(),
                          bins_inj[1].begin(), bins_inj[1].end(), std::back_inserter(shared_ac));
    std::set_difference(bins_inj[0].begin(), bins_inj[0].end(),
                        bins_inj[1].begin(), bins_inj[1].end(), std::back_inserter(only_a));
    std::set_difference(bins_inj[1].begin(), bins_inj[1].end(),
                        bins_inj[0].begin(), bins_inj[0].end(), std::back_inserter(only_c));

    Layout custom_lay;
    Panel p_inj;
    p_inj.rows = 4096;
    p_inj.hashes = 4;
    if (!only_a.empty()) p_inj.lanes.push_back({{0}, only_a});
    if (!only_c.empty()) p_inj.lanes.push_back({{1}, only_c});
    if (!shared_ac.empty()) p_inj.lanes.push_back({{0, 1}, shared_ac});
    custom_lay.push_back(p_inj);

    std::vector<Query> q_inj(1);
    q_inj[0].percent = 100;
    q_inj[0].words = {absent_key};

    // Run once WITHOUT injection and once WITH injection into returned Filter
    HIBF h_inj;
    h_inj.sources[0] = bins_inj;
    h_inj.sources[1].resize(2);
    h_inj.sources[2].resize(2);

    g_verifier_reset_hooks();
    std::ostringstream sink_clean;
    orig_buf = std::cout.rdbuf(sink_clean.rdbuf());
    h_inj.multiIndexing(bins_inj, custom_lay, q_inj);
    std::cout.rdbuf(orig_buf);
    auto got_clean = verifier_unit_ns::decode_u32(sink_clean.str());
    auto exp_clean = verifier_unit_ns::expected_multi_output(bins_inj, custom_lay, q_inj, false, absent_key);
    if (got_clean != exp_clean) {
        std::cerr << "FAIL: custom layout clean multiIndexing mismatch\n";
        return 1;
    }

    g_verifier_reset_hooks();
    g_verifier_inject_collision = true;
    g_verifier_inject_key = absent_key;
    std::ostringstream sink_inj;
    orig_buf = std::cout.rdbuf(sink_inj.rdbuf());
    h_inj.multiIndexing(bins_inj, custom_lay, q_inj);
    std::cout.rdbuf(orig_buf);
    g_verifier_inject_collision = false;

    auto got_inj = verifier_unit_ns::decode_u32(sink_inj.str());
    auto exp_inj = verifier_unit_ns::expected_multi_output(bins_inj, custom_lay, q_inj, true, absent_key);
    if (got_inj != exp_inj) {
        std::cerr << "FAIL: filter-perturbation anti-bypass failed: multiIndexing ignored Filter returned by buildSingleIBF\n";
        return 1;
    }

    // 5. Multi-lane per-position deduplication check (two colliding lanes for same bin -> R must be 1, not 2, and A must stay exact)
    Layout dedup_lay;
    Panel p_dedup;
    p_dedup.rows = 1;  // forces 100% collision on every lane!
    p_dedup.hashes = 1;
    // Split bins_inj[0] into two disjoint non-empty halves -> 2 lanes both listing bin 0
    size_t mid = bins_inj[0].size() / 2;
    Keys h0(bins_inj[0].begin(), bins_inj[0].begin() + mid);
    Keys h1(bins_inj[0].begin() + mid, bins_inj[0].end());
    p_dedup.lanes.push_back({{0}, h0});
    p_dedup.lanes.push_back({{0}, h1});
    p_dedup.lanes.push_back({{1}, bins_inj[1]});
    // Note: if shared_ac is non-empty, exact cover holds per-bin if we only use disjoint bins_inj_d
    Bins bins_dedup(2);
    bins_dedup[0] = bins_inj[0];
    bins_dedup[1] = only_c;
    p_dedup.lanes[2].words = only_c;
    dedup_lay.push_back(p_dedup);

    g_verifier_reset_hooks();
    std::ostringstream sink_dedup;
    orig_buf = std::cout.rdbuf(sink_dedup.rdbuf());
    h_inj.multiIndexing(bins_dedup, dedup_lay, q_inj);
    std::cout.rdbuf(orig_buf);
    auto got_dedup = verifier_unit_ns::decode_u32(sink_dedup.str());
    auto exp_dedup = verifier_unit_ns::expected_multi_output(bins_dedup, dedup_lay, q_inj, false, 0);
    if (got_dedup != exp_dedup) {
        std::cerr << "FAIL: multi-lane firing deduplication or collision confirmation failed\n";
        return 1;
    }

    std::cout << "{\"ok\":true,\"mutate_unit_cases\":" << valid_cases.size()
              << ",\"partition_deterministic\":true"
              << ",\"readonly_fields_preserved\":true"
              << ",\"buildSingleIBF_calls\":" << got_sig.size()
              << ",\"filter_perturbation_verified\":true"
              << ",\"multilane_dedup_verified\":true}\n";
    return 0;
}
