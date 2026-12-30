#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t KEY_SPACE = 3200000;
constexpr uint64_t MAX_STORAGE_BITS = 800000000ULL;
constexpr const char* AA_ORDER = "ACDEFGHIKLMNPQRSTVWY";

int char_to_digit(char c) {
    for (int i = 0; i < 20; ++i) {
        if (AA_ORDER[i] == c) return i;
    }
    return -1;
}

struct ScoreTable {
    int mat[20][20]{};
    std::array<std::vector<std::pair<int, int>>, 20> losses;

    bool load(const std::string& path, std::string& err) {
        std::ifstream in(path);
        if (!in) {
            err = "failed to open score table: " + path;
            return false;
        }
        std::string line;
        std::vector<int> col_digits;
        while (std::getline(in, line)) {
            if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
            std::istringstream iss(line);
            if (col_digits.empty()) {
                char c;
                while (iss >> c) {
                    int d = char_to_digit(c);
                    if (d < 0) {
                        err = "invalid column residue in scores";
                        return false;
                    }
                    col_digits.push_back(d);
                }
                if (col_digits.size() != 20) {
                    err = "expected 20 columns in scores";
                    return false;
                }
            } else {
                char r;
                if (!(iss >> r)) continue;
                int rd = char_to_digit(r);
                if (rd < 0) {
                    err = "invalid row residue in scores";
                    return false;
                }
                for (int cd : col_digits) {
                    int val = 0;
                    if (!(iss >> val)) {
                        err = "truncated score row";
                        return false;
                    }
                    mat[rd][cd] = val;
                }
            }
        }
        for (int a = 0; a < 20; ++a) {
            losses[a].clear();
            int self_score = mat[a][a];
            for (int b = 0; b < 20; ++b) {
                losses[a].push_back({self_score - mat[a][b], b});
            }
            std::sort(losses[a].begin(), losses[a].end());
        }
        return true;
    }

    void expand_word(const int digs[5], int L, std::vector<uint32_t>& out) const {
        const auto& l0 = losses[digs[0]];
        const auto& l1 = losses[digs[1]];
        const auto& l2 = losses[digs[2]];
        const auto& l3 = losses[digs[3]];
        const auto& l4 = losses[digs[4]];
        for (const auto& [d0, b0] : l0) {
            if (d0 > L) break;
            int r1 = L - d0;
            uint32_t k0 = static_cast<uint32_t>(b0) * 20u;
            for (const auto& [d1, b1] : l1) {
                if (d1 > r1) break;
                int r2 = r1 - d1;
                uint32_t k1 = (k0 + static_cast<uint32_t>(b1)) * 20u;
                for (const auto& [d2, b2] : l2) {
                    if (d2 > r2) break;
                    int r3 = r2 - d2;
                    uint32_t k2 = (k1 + static_cast<uint32_t>(b2)) * 20u;
                    for (const auto& [d3, b3] : l3) {
                        if (d3 > r3) break;
                        int r4 = r3 - d3;
                        uint32_t k3 = (k2 + static_cast<uint32_t>(b3)) * 20u;
                        for (const auto& [d4, b4] : l4) {
                            if (d4 > r4) break;
                            out.push_back(k3 + static_cast<uint32_t>(b4));
                        }
                    }
                }
            }
        }
    }
};

struct BinReader {
    const uint8_t* ptr = nullptr;
    size_t pos = 0;
    size_t len = 0;

    bool read_u32(uint32_t& out) {
        if (pos + 4 > len) return false;
        std::memcpy(&out, ptr + pos, 4);
        pos += 4;
        return true;
    }

    bool eof() const { return pos == len; }
    size_t remaining() const { return len - pos; }
};

inline size_t filter_row(uint32_t x, unsigned i, size_t n) {
    uint64_t v = static_cast<uint64_t>(x) + 0x9e3779b97f4a7c15ULL * (1ULL + i);
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<size_t>((v ^ (v >> 31)) % n);
}

struct ParsedLane {
    uint32_t t_cnt = 0;
    std::array<uint64_t, 8> lmask{};
    std::vector<uint32_t> words;
};

struct ParsedPanel {
    uint32_t rows = 0;
    uint32_t hashes = 0;
    std::vector<ParsedLane> lanes;
    std::vector<uint64_t> data;
};

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else out.push_back(c);
    }
    return out;
}

void emit_fail(const std::string& reason) {
    std::cout << "{\"ok\":false,\"error\":\"" << json_escape(reason) << "\"}\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        emit_fail("usage: auditor <scores_path> <batch_path> <output_bin_path>");
        return 2;
    }
    const std::string scores_path = argv[1];
    const std::string batch_path = argv[2];
    const std::string out_path = argv[3];

    ScoreTable st;
    std::string err;
    if (!st.load(scores_path, err)) {
        emit_fail(err);
        return 1;
    }

    // 1. Parse batch input
    std::ifstream bin_in(batch_path);
    if (!bin_in) {
        emit_fail("failed to open batch file");
        return 1;
    }
    uint32_t B = 0, Q = 0;
    int L = 0;
    if (!(bin_in >> B >> Q >> L)) {
        emit_fail("failed to parse batch header");
        return 1;
    }
    if (B < 1 || B > 512 || Q < 1 || Q > 2400 || (L != 4 && L != 5)) {
        emit_fail("batch header out of contract envelope");
        return 1;
    }
    std::vector<std::string> collections(B);
    for (uint32_t b = 0; b < B; ++b) {
        if (!(bin_in >> collections[b])) {
            emit_fail("truncated collections in batch");
            return 1;
        }
    }
    std::vector<uint32_t> q_D(Q);
    std::vector<std::vector<uint32_t>> q_keys(Q);
    for (uint32_t q = 0; q < Q; ++q) {
        std::string seq;
        if (!(bin_in >> q_D[q] >> seq)) {
            emit_fail("truncated queries in batch");
            return 1;
        }
        if (seq.size() < 5 || seq.size() > 32) {
            emit_fail("query length out of bounds");
            return 1;
        }
        q_keys[q].reserve(seq.size() - 4);
        for (size_t i = 0; i + 5 <= seq.size(); ++i) {
            uint32_t k = 0;
            for (size_t j = 0; j < 5; ++j) {
                int d = char_to_digit(seq[i + j]);
                if (d < 0) {
                    emit_fail("invalid residue in query");
                    return 1;
                }
                k = k * 20u + static_cast<uint32_t>(d);
            }
            q_keys[q].push_back(k);
        }
    }

    // 2. Build exact ground truth S[b] into flat bitset truth[key * W_b + word]
    const size_t W_b = (B + 63u) / 64u;
    std::vector<uint64_t> truth(static_cast<size_t>(KEY_SPACE) * W_b, 0ULL);
    std::vector<uint32_t> tmp_keys;
    tmp_keys.reserve(128);

    for (uint32_t b = 0; b < B; ++b) {
        const size_t bw = b >> 6;
        const uint64_t bit = 1ULL << (b & 63u);
        const std::string& col = collections[b];
        size_t start = 0;
        while (start <= col.size()) {
            size_t star = col.find('*', start);
            size_t end = (star == std::string::npos) ? col.size() : star;
            if (end >= start + 5) {
                for (size_t i = start; i + 5 <= end; ++i) {
                    int digs[5];
                    for (int j = 0; j < 5; ++j) {
                        digs[j] = char_to_digit(col[i + j]);
                        if (digs[j] < 0) {
                            emit_fail("invalid residue in collection");
                            return 1;
                        }
                    }
                    tmp_keys.clear();
                    st.expand_word(digs, L, tmp_keys);
                    for (uint32_t k : tmp_keys) {
                        truth[static_cast<size_t>(k) * W_b + bw] |= bit;
                    }
                }
            }
            if (star == std::string::npos) break;
            start = star + 1;
        }
    }

    uint64_t E = 0;
    for (uint64_t w : truth) E += static_cast<uint64_t>(std::popcount(w));

    // 3. Read entire binary output file
    std::ifstream out_in(out_path, std::ios::binary | std::ios::ate);
    if (!out_in) {
        emit_fail("failed to open candidate binary output");
        return 1;
    }
    const std::streamsize raw_size = out_in.tellg();
    if (raw_size < 0) {
        emit_fail("failed to stat candidate output");
        return 1;
    }
    if (raw_size % 4 != 0) {
        emit_fail("binary output byte length is not a multiple of 4");
        return 1;
    }
    out_in.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(static_cast<size_t>(raw_size));
    if (raw_size > 0 && !out_in.read(reinterpret_cast<char*>(raw.data()), raw_size)) {
        emit_fail("failed reading candidate output bytes");
        return 1;
    }

    BinReader rd{raw.data(), 0, raw.size()};

    // 4. Parse Layout & check full exact lossless cover
    uint32_t P = 0;
    if (!rd.read_u32(P)) {
        emit_fail("truncated output: missing panel count");
        return 1;
    }
    if (P < 1 || P > 128) {
        emit_fail("panel count out of range [1, 128]: " + std::to_string(P));
        return 1;
    }

    std::vector<uint64_t> cov(static_cast<size_t>(KEY_SPACE) * W_b, 0ULL);
    std::vector<ParsedPanel> panels(P);

    uint64_t sum_n = 0;
    uint64_t sum_meta = 0;
    uint64_t sum_hm = 0;
    uint64_t sum_h = 0;
    uint64_t max_n = 0;
    uint64_t sum_t = 0;
    uint64_t total_lanes = 0;

    for (uint32_t p = 0; p < P; ++p) {
        uint32_t n = 0, h = 0, m_lanes = 0;
        if (!rd.read_u32(n) || !rd.read_u32(h) || !rd.read_u32(m_lanes)) {
            emit_fail("truncated output in panel header " + std::to_string(p));
            return 1;
        }
        if (n < 1 || n > 2000000) {
            emit_fail("panel rows out of range [1, 2000000]: " + std::to_string(n));
            return 1;
        }
        if (h < 1 || h > 5) {
            emit_fail("panel hashes out of range [1, 5]: " + std::to_string(h));
            return 1;
        }
        if (m_lanes < 1 || m_lanes > 64) {
            emit_fail("panel active lane count out of range [1, 64]: " + std::to_string(m_lanes));
            return 1;
        }

        panels[p].rows = n;
        panels[p].hashes = h;
        panels[p].lanes.resize(m_lanes);

        sum_n += n;
        sum_h += h;
        if (n > max_n) max_n = n;
        total_lanes += m_lanes;

        for (uint32_t j = 0; j < m_lanes; ++j) {
            auto& lane = panels[p].lanes[j];
            uint32_t t_cnt = 0;
            if (!rd.read_u32(t_cnt)) {
                emit_fail("truncated label count");
                return 1;
            }
            if (t_cnt < 1 || t_cnt > B) {
                emit_fail("lane label count out of range [1, B]: " + std::to_string(t_cnt));
                return 1;
            }
            lane.t_cnt = t_cnt;
            lane.lmask.fill(0ULL);
            for (uint32_t ti = 0; ti < t_cnt; ++ti) {
                uint32_t lbl = 0;
                if (!rd.read_u32(lbl)) {
                    emit_fail("truncated label value");
                    return 1;
                }
                if (lbl >= B) {
                    emit_fail("label out of range [0, B-1]: " + std::to_string(lbl));
                    return 1;
                }
                uint64_t bit = 1ULL << (lbl & 63u);
                if (lane.lmask[lbl >> 6] & bit) {
                    emit_fail("duplicate label in lane: " + std::to_string(lbl));
                    return 1;
                }
                lane.lmask[lbl >> 6] |= bit;
            }

            uint32_t k_cnt = 0;
            if (!rd.read_u32(k_cnt)) {
                emit_fail("truncated key count");
                return 1;
            }
            if (k_cnt < 1 || k_cnt > KEY_SPACE) {
                emit_fail("lane key count out of range [1, 3200000]: " + std::to_string(k_cnt));
                return 1;
            }
            lane.words.resize(k_cnt);
            for (uint32_t ki = 0; ki < k_cnt; ++ki) {
                uint32_t key = 0;
                if (!rd.read_u32(key)) {
                    emit_fail("truncated key value");
                    return 1;
                }
                if (key >= KEY_SPACE) {
                    emit_fail("key out of range [0, 3199999]: " + std::to_string(key));
                    return 1;
                }
                lane.words[ki] = key;
            }
            std::sort(lane.words.begin(), lane.words.end());
            for (size_t ki = 1; ki < lane.words.size(); ++ki) {
                if (lane.words[ki] == lane.words[ki - 1]) {
                    emit_fail("duplicate key in lane: " + std::to_string(lane.words[ki]));
                    return 1;
                }
            }

            sum_t += t_cnt;
            sum_meta += 64ULL + 16ULL * t_cnt;
            sum_hm += static_cast<uint64_t>(h) * k_cnt;

            // Exact lossless cover check for every key in this lane
            for (uint32_t key : lane.words) {
                uint64_t* cptr = cov.data() + static_cast<size_t>(key) * W_b;
                const uint64_t* tptr = truth.data() + static_cast<size_t>(key) * W_b;
                for (size_t w = 0; w < W_b; ++w) {
                    uint64_t lm = lane.lmask[w];
                    if (lm == 0ULL) continue;
                    if (cptr[w] & lm) {
                        emit_fail("exact cover violation: duplicate (bin, key) coverage");
                        return 1;
                    }
                    if (lm & ~tptr[w]) {
                        emit_fail("exact cover violation: spurious (bin, key) not in S[b]");
                        return 1;
                    }
                    cptr[w] |= lm;
                }
            }
        }
    }

    if (std::memcmp(cov.data(), truth.data(), cov.size() * sizeof(uint64_t)) != 0) {
        emit_fail("exact cover violation: missing (bin, key) pair from S[b]");
        return 1;
    }

    // Free cov memory before rebuilding filters
    {
        std::vector<uint64_t> empty;
        cov.swap(empty);
    }

    const uint64_t storage_bits = 64ULL * sum_n + sum_meta;
    if (storage_bits > MAX_STORAGE_BITS) {
        emit_fail("total index storage charge exceeds 800000000 bits: " + std::to_string(storage_bits));
        return 1;
    }

    // 5. Rebuild all panel filters exactly as engine.hpp
    for (uint32_t p = 0; p < P; ++p) {
        auto& pan = panels[p];
        pan.data.assign(pan.rows, 0ULL);
        for (uint32_t j = 0; j < pan.lanes.size(); ++j) {
            uint64_t bit = 1ULL << j;
            for (uint32_t key : pan.lanes[j].words) {
                for (uint32_t i = 0; i < pan.hashes; ++i) {
                    pan.data[filter_row(key, i, pan.rows)] |= bit;
                }
            }
        }
    }

    // 6. Cache per-unique-query-key approximate firing bins and false dispatch count
    struct KeyProbeInfo {
        std::array<uint64_t, 8> fire_bins{};
        uint64_t false_disp = 0;
    };
    std::unordered_map<uint32_t, KeyProbeInfo> probe_cache;
    probe_cache.reserve(65536);

    for (uint32_t q = 0; q < Q; ++q) {
        for (uint32_t key : q_keys[q]) {
            auto [it, inserted] = probe_cache.emplace(key, KeyProbeInfo{});
            if (!inserted) continue;
            KeyProbeInfo& info = it->second;
            for (uint32_t p = 0; p < P; ++p) {
                const auto& pan = panels[p];
                uint64_t mask = ~0ULL;
                for (uint32_t i = 0; i < pan.hashes; ++i) {
                    mask &= pan.data[filter_row(key, i, pan.rows)];
                }
                while (mask != 0ULL) {
                    unsigned j = static_cast<unsigned>(std::countr_zero(mask));
                    mask &= (mask - 1ULL);
                    const auto& lane = pan.lanes[j];
                    for (size_t w = 0; w < W_b; ++w) {
                        info.fire_bins[w] |= lane.lmask[w];
                    }
                    if (!std::binary_search(lane.words.begin(), lane.words.end(), key)) {
                        info.false_disp += lane.t_cnt;
                    }
                }
            }
        }
    }

    // 7. Verify all Q*B cells, Q row sums, B column sums, and exact EOF
    uint64_t W_total = 0;
    uint64_t F_total = 0;
    std::vector<uint32_t> R_row(B);
    std::vector<uint32_t> C_row(B);
    std::vector<uint32_t> row_sums(Q, 0);
    std::vector<uint32_t> col_sums(B, 0);

    for (uint32_t q = 0; q < Q; ++q) {
        const auto& keys = q_keys[q];
        const uint32_t y = static_cast<uint32_t>(keys.size());
        W_total += y;
        std::fill(R_row.begin(), R_row.end(), 0u);
        std::fill(C_row.begin(), C_row.end(), 0u);

        for (uint32_t key : keys) {
            const auto& info = probe_cache.at(key);
            F_total += info.false_disp;
            const uint64_t* tptr = truth.data() + static_cast<size_t>(key) * W_b;
            for (size_t w = 0; w < W_b; ++w) {
                uint64_t fm = info.fire_bins[w];
                while (fm != 0ULL) {
                    unsigned b = static_cast<unsigned>((w << 6) + std::countr_zero(fm));
                    fm &= (fm - 1ULL);
                    R_row[b] += 1u;
                }
                uint64_t tm = tptr[w];
                while (tm != 0ULL) {
                    unsigned b = static_cast<unsigned>((w << 6) + std::countr_zero(tm));
                    tm &= (tm - 1ULL);
                    C_row[b] += 1u;
                }
            }
        }

        const uint64_t rhs = static_cast<uint64_t>(q_D[q]) * y;
        for (uint32_t b = 0; b < B; ++b) {
            if (R_row[b] < C_row[b]) {
                emit_fail("internal invariant failed: R < C at q=" + std::to_string(q) + " b=" + std::to_string(b));
                return 1;
            }
            uint32_t A_qb = (100ULL * C_row[b] >= rhs) ? 1u : 0u;
            uint32_t expected = R_row[b] + 256u * A_qb;
            uint32_t got = 0;
            if (!rd.read_u32(got)) {
                emit_fail("truncated output in cell matrix at q=" + std::to_string(q) + " b=" + std::to_string(b));
                return 1;
            }
            if (got != expected) {
                emit_fail("cell mismatch at q=" + std::to_string(q) + " b=" + std::to_string(b) +
                          " got=" + std::to_string(got) + " expected=" + std::to_string(expected) +
                          " (R=" + std::to_string(R_row[b]) + ",C=" + std::to_string(C_row[b]) +
                          ",A=" + std::to_string(A_qb) + ")");
                return 1;
            }
            row_sums[q] += A_qb;
            col_sums[b] += A_qb;
        }
    }

    for (uint32_t q = 0; q < Q; ++q) {
        uint32_t got = 0;
        if (!rd.read_u32(got)) {
            emit_fail("truncated output in row sums at q=" + std::to_string(q));
            return 1;
        }
        if (got != row_sums[q]) {
            emit_fail("row sum mismatch at q=" + std::to_string(q) +
                      " got=" + std::to_string(got) + " expected=" + std::to_string(row_sums[q]));
            return 1;
        }
    }

    for (uint32_t b = 0; b < B; ++b) {
        uint32_t got = 0;
        if (!rd.read_u32(got)) {
            emit_fail("truncated output in col sums at b=" + std::to_string(b));
            return 1;
        }
        if (got != col_sums[b]) {
            emit_fail("col sum mismatch at b=" + std::to_string(b) +
                      " got=" + std::to_string(got) + " expected=" + std::to_string(col_sums[b]));
            return 1;
        }
    }

    if (!rd.eof()) {
        emit_fail("trailing bytes at end of binary output: " + std::to_string(rd.remaining()));
        return 1;
    }

    std::cout << "{"
              << "\"ok\":true"
              << ",\"B\":" << B
              << ",\"Q\":" << Q
              << ",\"L\":" << L
              << ",\"E\":" << E
              << ",\"W\":" << W_total
              << ",\"F\":" << F_total
              << ",\"sum_n\":" << sum_n
              << ",\"sum_meta\":" << sum_meta
              << ",\"storage_bits\":" << storage_bits
              << ",\"sum_hm\":" << sum_hm
              << ",\"sum_h\":" << sum_h
              << ",\"max_n\":" << max_n
              << ",\"sum_t\":" << sum_t
              << ",\"panels\":" << P
              << ",\"lanes\":" << total_lanes
              << ",\"out_bytes\":" << raw.size()
              << "}\n";
    return 0;
}
