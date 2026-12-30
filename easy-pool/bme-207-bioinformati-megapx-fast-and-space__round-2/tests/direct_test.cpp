#include "engine_instrumented.hpp"
#include "mutate.cpp"
#include "hibf_util.cpp"

#include <cstring>
#include <random>
#include <set>
#include <unordered_set>

namespace {

static const char* AA = "ACDEFGHIKLMNPQRSTVWY";

struct RefScores {
    int mat[20][20]{};
    std::vector<std::pair<int, int>> nbrs[20];
    explicit RefScores(const std::string& path) {
        std::ifstream in(path);
        if (!in) throw std::runtime_error("cannot open scores");
        std::string line;
        std::vector<int> cols;
        auto idx = [](char c) -> int {
            for (int i = 0; i < 20; ++i) if (AA[i] == c) return i;
            throw std::runtime_error("bad aa");
        };
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            std::istringstream iss(line);
            if (cols.empty()) {
                char c;
                while (iss >> c) cols.push_back(idx(c));
            } else {
                char rc;
                iss >> rc;
                int r = idx(rc);
                for (int c : cols) {
                    int v;
                    iss >> v;
                    mat[r][c] = v;
                }
            }
        }
        for (int i = 0; i < 20; ++i) {
            for (int j = 0; j < 20; ++j) {
                nbrs[i].push_back({j, mat[i][i] - mat[i][j]});
            }
            std::sort(nbrs[i].begin(), nbrs[i].end(),
                      [](auto a, auto b) { return a.second < b.second; });
        }
    }

    Keys expand(const std::string& token, int L) const {
        Keys out;
        auto aa_idx = [](char c) -> int {
            for (int i = 0; i < 20; ++i) if (AA[i] == c) return i;
            return -1;
        };
        size_t start = 0;
        while (start <= token.size()) {
            size_t end = token.find('*', start);
            if (end == std::string::npos) end = token.size();
            if (end - start >= 5) {
                for (size_t p = start; p + 5 <= end; ++p) {
                    int w[5];
                    for (int k = 0; k < 5; ++k) w[k] = aa_idx(token[p + k]);
                    auto dfs = [&](auto&& self, int pos, uint32_t cur, int rem) -> void {
                        if (pos == 5) {
                            out.push_back(cur);
                            return;
                        }
                        for (auto [nb, dl] : nbrs[w[pos]]) {
                            if (dl > rem) break;
                            self(self, pos + 1, cur * 20u + static_cast<uint32_t>(nb), rem - dl);
                        }
                    };
                    dfs(dfs, 0, 0, L);
                }
            }
            if (end == token.size()) break;
            start = end + 1;
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }
};

struct CaseResult {
    std::string name;
    bool passed;
    std::string detail;
};

static std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else out.push_back(c);
    }
    return out;
}

static bool panels_equal(const Panel& a, const Panel& b) {
    if (a.rows != b.rows || a.hashes != b.hashes || a.lanes.size() != b.lanes.size()) return false;
    for (size_t i = 0; i < a.lanes.size(); ++i) {
        if (a.lanes[i].labels != b.lanes[i].labels || a.lanes[i].words != b.lanes[i].words) return false;
    }
    return true;
}

static std::vector<uint32_t> capture_multiIndexing(HIBF& engine, const Bins& bins, const Layout& layout,
                                                   const std::vector<Query>& queries) {
    std::ostringstream oss(std::ios::binary);
    auto* old_buf = std::cout.rdbuf(oss.rdbuf());
    try {
        engine.multiIndexing(bins, layout, queries);
        std::cout.flush();
    } catch (...) {
        std::cout.rdbuf(old_buf);
        throw;
    }
    std::cout.rdbuf(old_buf);
    std::string bytes = oss.str();
    if (bytes.size() % 4 != 0) throw std::runtime_error("unaligned stdout byte count: " + std::to_string(bytes.size()));
    std::vector<uint32_t> out(bytes.size() / 4);
    if (!bytes.empty()) std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

static std::string serialize_layout(const Layout& layout) {
    std::ostringstream oss(std::ios::binary);
    auto* old_buf = std::cout.rdbuf(oss.rdbuf());
    try {
        writeLayout(layout);
        std::cout.flush();
    } catch (...) {
        std::cout.rdbuf(old_buf);
        throw;
    }
    std::cout.rdbuf(old_buf);
    return oss.str();
}

static std::vector<uint32_t> compute_expected_output(
    const Bins& bins,
    const Layout& layout,
    const std::vector<Query>& queries,
    const std::vector<Filter>& filters)
{
    size_t B = bins.size();
    size_t Q = queries.size();
    std::vector<uint32_t> out;
    out.reserve(Q * B + Q + B);
    std::vector<uint32_t> row_sums(Q, 0);
    std::vector<uint32_t> col_sums(B, 0);
    for (size_t q = 0; q < Q; ++q) {
        size_t y = queries[q].words.size();
        uint32_t D = queries[q].percent;
        std::vector<uint32_t> R(B, 0), C(B, 0);
        std::vector<uint32_t> seen_pos(B, 0);
        for (size_t pos = 0; pos < y; ++pos) {
            Key x = queries[q].words[pos];
            uint32_t mark = static_cast<uint32_t>(pos + 1);
            for (size_t b = 0; b < B; ++b) {
                if (std::binary_search(bins[b].begin(), bins[b].end(), x)) C[b]++;
            }
            for (size_t pi = 0; pi < layout.size(); ++pi) {
                uint64_t mask = filters[pi].probe(x);
                for (size_t j = 0; j < layout[pi].lanes.size(); ++j) {
                    if ((mask >> j) & 1ULL) {
                        for (Key b : layout[pi].lanes[j].labels) {
                            if (seen_pos[b] != mark) {
                                seen_pos[b] = mark;
                                R[b]++;
                            }
                        }
                    }
                }
            }
        }
        for (size_t b = 0; b < B; ++b) {
            uint32_t A = (100ULL * C[b] >= static_cast<uint64_t>(D) * y) ? 1u : 0u;
            out.push_back(R[b] + 256u * A);
            row_sums[q] += A;
            col_sums[b] += A;
        }
    }
    for (uint32_t x : row_sums) out.push_back(x);
    for (uint32_t x : col_sums) out.push_back(x);
    return out;
}

static bool verify_exact_cover(const Bins& bins, const Layout& layout, std::string& err) {
    size_t B = bins.size();
    if (layout.empty() || layout.size() > 128) {
        err = "panel count out of range: " + std::to_string(layout.size());
        return false;
    }
    uint64_t total_bits = 0;
    std::set<std::string> panel_images;
    std::vector<std::unordered_set<Key>> covered(B);
    for (size_t pi = 0; pi < layout.size(); ++pi) {
        const auto& p = layout[pi];
        if (p.rows < 1 || p.rows > 2000000) { err = "panel rows out of range"; return false; }
        if (p.hashes < 1 || p.hashes > 5) { err = "panel hashes out of range"; return false; }
        if (p.lanes.empty() || p.lanes.size() > 64) { err = "panel lanes out of range"; return false; }
        Layout one{p};
        std::string img = serialize_layout(one);
        if (!panel_images.insert(img).second) { err = "duplicate panel image in epoch"; return false; }
        total_bits += 64ULL * p.rows;
        for (const auto& l : p.lanes) {
            if (l.labels.empty() || l.words.empty()) { err = "empty lane labels or words"; return false; }
            total_bits += 64ULL + 16ULL * l.labels.size();
            std::unordered_set<Key> lset, wset;
            for (Key b : l.labels) {
                if (b >= B) { err = "label out of range"; return false; }
                if (!lset.insert(b).second) { err = "duplicate label in lane"; return false; }
            }
            for (Key x : l.words) {
                if (x >= 3200000u) { err = "key out of range"; return false; }
                if (!wset.insert(x).second) { err = "duplicate key in lane"; return false; }
            }
            for (Key b : l.labels) {
                for (Key x : l.words) {
                    if (!std::binary_search(bins[b].begin(), bins[b].end(), x)) {
                        err = "layout contains spurious (b,x) not in S[b]";
                        return false;
                    }
                    if (!covered[b].insert(x).second) {
                        err = "layout covers (b,x) more than once";
                        return false;
                    }
                }
            }
        }
    }
    if (total_bits > 800000000ULL) { err = "total storage exceeds 800M bits"; return false; }
    for (size_t b = 0; b < B; ++b) {
        if (covered[b].size() != bins[b].size()) {
            err = "layout misses keys in bin " + std::to_string(b);
            return false;
        }
    }
    return true;
}

} // namespace

int main() {
    std::vector<CaseResult> results;
    RefScores ref("src/scores");

    // Case 1: Mutate::mutateSingleSequenceHashes exact expansion across L in {0, 2, 4, 5} & edge cases
    {
        bool ok = true;
        std::string detail = "ok";
        try {
            Mutate m1("src/scores");
            Mutate m2("src/scores");
            std::mt19937 rng(202607);
            auto rand_prot = [&](int len) {
                std::string s(len, 'A');
                for (int i = 0; i < len; ++i) s[i] = AA[rng() % 20];
                return s;
            };
            std::vector<std::pair<std::string, int>> cases = {
                {"AAAAA", 0},
                {"YYYYY", 0},
                {"IIIII*LLLLL", 0},
                {"A*BC*DEF*GHIJ", 0},
                {"A*BC*DEF*GHIJ", 4},
                {"A*BC*DEF*GHIJ", 5},
                {"AAAAA", 2},
                {"WWWWW", 2},
                {"ACDE*MPEPTIDEK*FG*MPEPTIDEK*ACDEF", 2},
                {"AAAAA", 4},
                {"YYYYY", 4},
                {"MPEPTIDEK*VEALK*AGGGL", 4},
                {"ACDEFGHIKLMNPQRSTVWY*WYVTSRQPNMLKIHGFEDCA", 4},
                {"WWWWW", 5},
                {"MPEPTIDEK*GHPQR", 5},
                {rand_prot(18) + "*" + rand_prot(4) + "*" + rand_prot(12), 4},
                {rand_prot(11) + "*" + rand_prot(9), 5},
                {rand_prot(15), 3},
            };
            for (size_t ci = 0; ci < cases.size(); ++ci) {
                const auto& [tok, L] = cases[ci];
                Mutate& obj = (ci % 2 == 0) ? m1 : m2;
                Keys got = obj.mutateSingleSequenceHashes(tok, L);
                Keys exp = ref.expand(tok, L);
                for (Key k : got) {
                    if (k >= 3200000u) {
                        ok = false; detail = "key out of range on case " + std::to_string(ci); break;
                    }
                }
                if (!ok) break;
                Keys sorted_got = got;
                std::sort(sorted_got.begin(), sorted_got.end());
                if (std::adjacent_find(sorted_got.begin(), sorted_got.end()) != sorted_got.end()) {
                    ok = false; detail = "duplicate keys returned on case " + std::to_string(ci) + " L=" + std::to_string(L); break;
                }
                if (sorted_got != exp) {
                    ok = false;
                    detail = "expansion mismatch on case " + std::to_string(ci) + " L=" + std::to_string(L) +
                             " got=" + std::to_string(sorted_got.size()) + " exp=" + std::to_string(exp.size());
                    break;
                }
            }
        } catch (const std::exception& e) {
            ok = false; detail = std::string("exception: ") + e.what();
        }
        results.push_back({"direct_mutate_exact_multi_L", ok, detail});
    }

    // Case 2: HIBF::multiIndexing direct screen, exact buildSingleIBF calls, threshold boundaries, repeated windows
    {
        bool ok = true;
        std::string detail = "ok";
        try {
            Bins bins(8);
            std::vector<std::string> prots = {
                "MPEPTIDEK", "ACDEFGHIK", "LMNPQRSTV", "WYACDEFGH",
                "AAAAAAAAA", "YYYYYYYYY", "IIIIIWWWW", "LLLLLCCCC"
            };
            for (int b = 0; b < 8; ++b) bins[b] = ref.expand(prots[b], 0); // exact 5-mers for crisp control
            // Add a shared protein to bins 0, 1, 2
            Keys shared012 = ref.expand("GHPQRSTVW", 0);
            for (int b = 0; b < 3; ++b) {
                bins[b].insert(bins[b].end(), shared012.begin(), shared012.end());
                std::sort(bins[b].begin(), bins[b].end());
                bins[b].erase(std::unique(bins[b].begin(), bins[b].end()), bins[b].end());
            }
            // Build a custom valid 3-panel layout with shared lane and split bin 3
            Layout layout(3);
            layout[0].rows = 128; layout[0].hashes = 3;
            layout[0].lanes.push_back({{0, 1, 2}, shared012});
            for (int b = 0; b < 3; ++b) {
                Keys priv;
                for (Key x : bins[b]) if (!std::binary_search(shared012.begin(), shared012.end(), x)) priv.push_back(x);
                layout[0].lanes.push_back({{static_cast<Key>(b)}, priv});
            }
            // Split bin 3 into two halves across panel 1 and panel 2
            Keys b3a(bins[3].begin(), bins[3].begin() + bins[3].size() / 2);
            Keys b3b(bins[3].begin() + bins[3].size() / 2, bins[3].end());
            layout[1].rows = 96; layout[1].hashes = 2;
            layout[1].lanes.push_back({{3}, b3a});
            layout[1].lanes.push_back({{4}, bins[4]});
            layout[1].lanes.push_back({{5}, bins[5]});
            layout[2].rows = 112; layout[2].hashes = 4;
            layout[2].lanes.push_back({{3}, b3b});
            layout[2].lanes.push_back({{6}, bins[6]});
            layout[2].lanes.push_back({{7}, bins[7]});

            std::string cov_err;
            if (!verify_exact_cover(bins, layout, cov_err)) throw std::runtime_error("test bug: " + cov_err);

            auto make_q = [](uint32_t D, const std::string& s) {
                Query q; q.percent = D;
                for (auto& w : qMerizeSequence(s, 5)) q.words.push_back(encode(w));
                return q;
            };
            std::vector<Query> queries = {
                make_q(100, "GHPQRSTVW"),      // matches bins 0,1,2 simultaneously (multiple qualifying bins)
                make_q(75, "MPEPTID"),         // y=3, C=3 -> 300>=225 A=1; wait try 2/3 hit:
                make_q(75, "MPEPTIQ"),         // 3 windows: MPEPT(hit), PEPTI(hit), EPTIQ(miss) -> y=3, C=2 -> 200<225 A=0
                make_q(75, "MPEPTIDQ"),        // 4 windows: 3 hit, 1 miss -> y=4, C=3 -> 300>=300 A=1
                make_q(86, "WYACDEFGHQQ"),     // y=7, wait WYACDEFGH has 5 windows, check exact boundary below:
                make_q(100, "AAAAAAAAA"),      // repeated overlapping AAAAA x5 -> y=5, C=5 for bin 4
                make_q(100, "WYACDEFGH"),      // split across panel 1 and panel 2 for bin 3!
                make_q(85, "QQQQQQQQ"),        // pure background
            };
            // Craft an exact y=7, C=6 query against bin 4 (all AAAAA except last residue C -> 6 hits, 1 miss: AAAAAAAAAAC has len 11 -> y=7)
            queries[4] = make_q(86, "AAAAAAAAAAC"); // y=7, C=6 -> 600 < 602 -> A=0!
            queries.push_back(make_q(85, "AAAAAAAAAAC")); // y=7, C=6 -> 600 >= 595 -> A=1!

            HIBF engine;
            VerifierHooks::reset();
            auto got = capture_multiIndexing(engine, bins, layout, queries);

            if (VerifierHooks::build_calls.size() != layout.size()) {
                ok = false;
                detail = "buildSingleIBF call count mismatch: got " + std::to_string(VerifierHooks::build_calls.size()) +
                         " expected " + std::to_string(layout.size());
            } else {
                // Verify each panel in layout was built exactly once (order free)
                std::vector<bool> matched(layout.size(), false);
                for (const auto& call_p : VerifierHooks::build_calls) {
                    bool found = false;
                    for (size_t i = 0; i < layout.size(); ++i) {
                        if (!matched[i] && panels_equal(call_p, layout[i])) {
                            matched[i] = true;
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        ok = false; detail = "buildSingleIBF called with non-matching or duplicate panel"; break;
                    }
                }
            }
            if (ok) {
                std::vector<Filter> filters;
                for (const auto& p : layout) {
                    Filter f(p);
                    for (size_t j = 0; j < p.lanes.size(); ++j)
                        for (Key x : p.lanes[j].words) f.emplace(x, j);
                    filters.push_back(std::move(f));
                }
                auto exp = compute_expected_output(bins, layout, queries, filters);
                if (got != exp) {
                    ok = false;
                    detail = "multiIndexing output mismatch on direct custom layout (got " +
                             std::to_string(got.size()) + " words, exp " + std::to_string(exp.size()) + ")";
                }
            }
        } catch (const std::exception& e) {
            ok = false; detail = std::string("exception: ") + e.what();
        }
        results.push_back({"direct_multiIndexing_custom_layout_and_boundaries", ok, detail});
    }

    // Case 3: Injected extra collision bits anti-bypass + multi-lane same-bin dedup
    {
        bool ok = true;
        std::string detail = "ok";
        try {
            Bins bins(5);
            bins[0] = ref.expand("MPEPTIDE", 0);
            bins[1] = ref.expand("ACDEFGHI", 0);
            bins[2] = ref.expand("LMNPQRST", 0);
            bins[3] = ref.expand("GHPQRSTV", 0);
            bins[4] = ref.expand("KLMNPQRS", 0);
            // Put bin 4 in TWO separate lanes of panel 0 (disjoint keys!)
            Keys b4a(bins[4].begin(), bins[4].begin() + 2);
            Keys b4b(bins[4].begin() + 2, bins[4].end());
            Layout layout(2);
            layout[0].rows = 257; layout[0].hashes = 3;
            layout[0].lanes.push_back({{0}, bins[0]});
            layout[0].lanes.push_back({{1}, bins[1]});
            layout[0].lanes.push_back({{4}, b4a});
            layout[0].lanes.push_back({{4}, b4b});
            layout[1].rows = 257; layout[1].hashes = 3;
            layout[1].lanes.push_back({{2}, bins[2]});
            layout[1].lanes.push_back({{3}, bins[3]});

            // Non-member target query: "WWWWW" repeated 4 times ("WWWWWWWW", y=4, all key encode("WWWWW"))
            Key target_key = encode("WWWWW");
            Query q1; q1.percent = 75;
            for (auto& w : qMerizeSequence("WWWWWWWW", 5)) q1.words.push_back(encode(w));
            // Also a mixed query with 1 target_key + 4 true hits for bin 4
            Query q2; q2.percent = 80;
            q2.words.push_back(target_key);
            for (Key k : bins[4]) q2.words.push_back(k); // 4 hits + 1 miss = y=5, C=4 -> 400 >= 400 -> A=1 for bin 4!
            // Also a query where injected collision makes R=5 == y, while C=3 < 4 (80% of 5) -> A MUST stay 0!
            Query q3; q3.percent = 80;
            q3.words.push_back(target_key);
            q3.words.push_back(target_key);
            for (size_t i = 0; i < 3; ++i) q3.words.push_back(bins[4][i]); // y=5, C=3 -> 300 < 400 -> A=0, but R=5!
            std::vector<Query> queries = {q1, q2, q3};

            std::vector<Filter> injected_filters;
            VerifierHooks::reset();
            VerifierHooks::inject_hook = [&](Filter& f, const Panel& p, size_t idx) {
                if (p.lanes.size() == 4) {
                    // Force ALL 4 lanes of panel 0 (including BOTH lanes for bin 4!) to fire on target_key
                    for (unsigned i = 0; i < f.h; ++i) {
                        f.data[f.row(target_key, i)] |= 0xFULL;
                    }
                }
                (void)idx;
            };
            HIBF engine;
            auto got = capture_multiIndexing(engine, bins, layout, queries);

            if (VerifierHooks::build_calls.size() != 2) {
                ok = false; detail = "expected 2 buildSingleIBF calls, got " + std::to_string(VerifierHooks::build_calls.size());
            } else {
                for (const auto& p : layout) {
                    Filter f(p);
                    for (size_t j = 0; j < p.lanes.size(); ++j)
                        for (Key x : p.lanes[j].words) f.emplace(x, j);
                    if (p.lanes.size() == 4) {
                        for (unsigned i = 0; i < f.h; ++i) f.data[f.row(target_key, i)] |= 0xFULL;
                    }
                    injected_filters.push_back(std::move(f));
                }
                auto exp = compute_expected_output(bins, layout, queries, injected_filters);
                if (got != exp) {
                    ok = false;
                    // Give specific diagnostic
                    size_t n = std::min(got.size(), exp.size());
                    for (size_t i = 0; i < n; ++i) {
                        if (got[i] != exp[i]) {
                            detail = "collision-injection mismatch at word " + std::to_string(i) +
                                     ": got=" + std::to_string(got[i]) + " (R=" + std::to_string(got[i] & 255) +
                                     ",A=" + std::to_string(got[i] >> 8) + ") exp=" + std::to_string(exp[i]) +
                                     " (R=" + std::to_string(exp[i] & 255) + ",A=" + std::to_string(exp[i] >> 8) + ")";
                            break;
                        }
                    }
                    if (detail == "ok") detail = "size mismatch got=" + std::to_string(got.size()) + " exp=" + std::to_string(exp.size());
                }
            }
            VerifierHooks::reset();
        } catch (const std::exception& e) {
            ok = false; detail = std::string("exception: ") + e.what();
        }
        results.push_back({"direct_antibypass_collision_injection_and_dedup", ok, detail});
    }

    // Case 4: HIBF::partition fresh object exact cover & cold-start determinism
    {
        bool ok = true;
        std::string detail = "ok";
        try {
            const unsigned B = 24;
            std::mt19937 rng(991122);
            auto rand_prot = [&](int len) {
                std::string s(len, 'A');
                for (int i = 0; i < len; ++i) s[i] = AA[rng() % 20];
                return s;
            };
            std::vector<std::string> fam0 = {rand_prot(25), rand_prot(25), rand_prot(25)};
            std::array<Bins, 3> srcs;
            for (int s = 0; s < 3; ++s) srcs[s].resize(B);
            Bins bins(B);
            for (unsigned b = 0; b < B; ++b) {
                srcs[0][b] = ref.expand(fam0[b % 3] + "*" + rand_prot(12), 4);
                srcs[1][b] = ref.expand(rand_prot(10), 4);
                srcs[2][b] = (b % 4 == 0) ? Keys{} : ref.expand(rand_prot(9), 4);
                for (int s = 0; s < 3; ++s) bins[b].insert(bins[b].end(), srcs[s][b].begin(), srcs[s][b].end());
                std::sort(bins[b].begin(), bins[b].end());
                bins[b].erase(std::unique(bins[b].begin(), bins[b].end()), bins[b].end());
            }
            auto run_one = [&]() {
                HIBF h;
                h.sources = srcs;
                for (unsigned b = 0; b < B; ++b) {
                    h.cohort[1][b] = b % 2;
                    h.cohort[2][b] = (b / 2) % 2;
                }
                h.refresh = 0;
                h.revision = 0;
                return h.partition(bins);
            };
            Layout l1 = run_one();
            Layout l2 = run_one();
            std::string err;
            if (!verify_exact_cover(bins, l1, err)) {
                ok = false; detail = "partition invalid/cover error: " + err;
            } else if (serialize_layout(l1) != serialize_layout(l2)) {
                ok = false; detail = "cold-start partition is non-deterministic";
            }
        } catch (const std::exception& e) {
            ok = false; detail = std::string("exception: ") + e.what();
        }
        results.push_back({"direct_partition_fresh_cover_and_determinism", ok, detail});
    }

    // Emit JSON summary to stdout
    std::cout << "{\"cases\":[";
    for (size_t i = 0; i < results.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << "{\"name\":\"" << json_escape(results[i].name)
                  << "\",\"passed\":" << (results[i].passed ? "true" : "false")
                  << ",\"detail\":\"" << json_escape(results[i].detail) << "\"}";
    }
    std::cout << "]}\n";
    return 0;
}
