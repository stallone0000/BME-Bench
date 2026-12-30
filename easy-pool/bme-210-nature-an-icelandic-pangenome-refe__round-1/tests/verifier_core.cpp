#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double kInvSqrt2 = 0.70710678118654752440;
constexpr char kBases[4] = {'A', 'C', 'G', 'T'};

inline char comp_base(char c) {
    switch (c) {
        case 'A': return 'T';
        case 'C': return 'G';
        case 'G': return 'C';
        case 'T': return 'A';
        default: return 'A';
    }
}

inline int base_to_idx(char c) {
    switch (c) {
        case 'A': return 0;
        case 'C': return 1;
        case 'G': return 2;
        case 'T': return 3;
        default: return 0;
    }
}

double norm_interval_prob(double z1, double z2) {
    if (z1 < 0.0 && z2 > 0.0) {
        return 0.5 * (std::erf(z2 * kInvSqrt2) - std::erf(z1 * kInvSqrt2));
    }
    if (z2 <= 0.0) {
        double a = -z2, b = -z1;
        z1 = a; z2 = b;
    }
    double p = 0.5 * (std::erfc(z1 * kInvSqrt2) - std::erfc(z2 * kInvSqrt2));
    return p > 0.0 ? p : 0.0;
}

int sample_discrete(std::mt19937_64& rng, const std::vector<double>& probs) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    double r = u01(rng);
    double acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (r <= acc || i + 1 == probs.size()) return static_cast<int>(i);
    }
    return static_cast<int>(probs.size()) - 1;
}

std::string mutate_seq(std::mt19937_64& rng, const std::string& src, double snp_rate,
                       double indel_prob, int indel_max, int min_len, int max_len) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_int_distribution<int> d3(1, 3);
    std::uniform_int_distribution<int> d4(0, 3);

    std::string out = src;
    for (char& c : out) {
        if (u01(rng) < snp_rate) {
            c = kBases[(base_to_idx(c) + d3(rng)) & 3];
        }
    }
    if (indel_max > 0 && u01(rng) < indel_prob) {
        int sz = std::uniform_int_distribution<int>(1, indel_max)(rng);
        int pos = std::uniform_int_distribution<int>(
            static_cast<int>(out.size()) / 5,
            static_cast<int>(out.size()) * 4 / 5)(rng);
        bool do_ins = (u01(rng) < 0.5);
        if (do_ins && static_cast<int>(out.size()) + sz <= max_len) {
            std::string ins(sz, 'A');
            for (char& c : ins) c = kBases[d4(rng)];
            out.insert(pos, ins);
        } else if (!do_ins && static_cast<int>(out.size()) - sz >= min_len) {
            out.erase(pos, sz);
        }
    }
    return out;
}

struct RegimeConfig {
    int id;
    std::string name;
    int L, H;
    int m_min, m_max;
    int len_min, len_max;
    double mean_min, mean_max;
    double sd_min, sd_max;
    double gap_min, gap_max;
    double q_base_lo, q_base_hi;
    double q_drop_prob;
    int q_drop_lo, q_drop_hi;
    double paralog_snp_rate;
    double allele_snp_rate;
    double conserved_frac;
    int phased_indel_max;
    double phased_indel_prob;
    double loc_indel_prob;
    double gene_conv_prob;
    double full_share_prob;
    std::vector<double> base_freqs;
    double freq_jitter;
    int parts_min, parts_max;
    double small_part_prob;
    int count_min, count_max;
    double coll_min, coll_max;
    double cap_log_sd;
    double cap_locus_bias;
    double tight_link_prob;
    double exact_zero_link_prob;
    double loose_sw_min, loose_sw_max;
    uint64_t seed;
};

std::vector<RegimeConfig> get_regimes() {
    return {
        // Regime 0: L=2, H=3 — Paralogous duplication + phased structural indels + strong capture contrast
        RegimeConfig{
            0, "paralog_indel_capture", 2, 3,
            56, 64, 380, 440, 195.0, 225.0, 14.0, 22.0, 0.195, 0.20,
            26.0, 40.0, 0.03, 7, 14,
            0.0022, 0.0365, 0.58, 160, 0.55, 0.42, 0.28, 0.020,
            {0.55, 0.32, 0.13}, 0.03,
            11, 14, 0.74, 10, 14, 0.92, 0.98, 2.00, 0.25, 0.60, 0.025, 0.46, 0.50,
            0xB2109001ULL
        },
        // Regime 1: L=2, H=4 — Higher haplotype diversity + moderate minor + sparse barcoded partitions
        RegimeConfig{
            1, "high_hap_sparse_cov", 2, 4,
            56, 64, 380, 440, 195.0, 225.0, 14.0, 22.0, 0.195, 0.20,
            26.0, 40.0, 0.03, 7, 14,
            0.0024, 0.0380, 0.59, 160, 0.55, 0.48, 0.30, 0.055,
            {0.40, 0.27, 0.20, 0.13}, 0.03,
            11, 14, 0.74, 10, 14, 0.92, 0.98, 2.00, 0.25, 0.60, 0.025, 0.46, 0.50,
            0xB2109002ULL
        },
        // Regime 2: L=3, H=3 — Three-locus segmental duplication + gene conversion + doublet switching
        RegimeConfig{
            2, "tri_locus_segdup", 3, 3,
            56, 64, 380, 440, 195.0, 225.0, 14.0, 22.0, 0.195, 0.20,
            25.0, 39.0, 0.04, 7, 14,
            0.0032, 0.0360, 0.61, 160, 0.55, 0.54, 0.30, 0.055,
            {0.51, 0.36, 0.13}, 0.03,
            13, 16, 0.74, 10, 14, 0.92, 0.98, 2.05, 0.25, 0.60, 0.025, 0.46, 0.50,
            0xB2109003ULL
        },
        // Regime 3: L=3, H=4 — High instrument indel + low-Q non-uniform cycles + tight insert sd
        RegimeConfig{
            3, "high_indel_noisy_q", 3, 4,
            54, 62, 380, 440, 195.0, 225.0, 14.0, 22.0, 0.195, 0.20,
            22.0, 37.0, 0.06, 6, 12,
            0.0028, 0.0330, 0.62, 160, 0.55, 0.50, 0.32, 0.058,
            {0.52, 0.28, 0.12, 0.08}, 0.05,
            13, 16, 0.74, 10, 14, 0.92, 0.98, 2.05, 0.25, 0.60, 0.025, 0.46, 0.50,
            0xB2109004ULL
        },
        // Regime 4: L=4, H=3 — Four-locus balanced-allele entropy + 4-way capture coupling
        RegimeConfig{
            4, "quad_locus_balanced", 4, 3,
            56, 64, 380, 440, 195.0, 225.0, 14.0, 22.0, 0.195, 0.20,
            25.0, 39.0, 0.04, 7, 14,
            0.0038, 0.0400, 0.56, 160, 0.55, 0.54, 0.25, 0.038,
            {0.45, 0.41, 0.14}, 0.015,
            14, 17, 0.74, 10, 14, 0.92, 0.98, 2.10, 0.25, 0.60, 0.025, 0.46, 0.50,
            0xB2109005ULL
        },
        // Regime 5: L=2, H=6 — Max-haplotype skewed rare-allele paralog mimicry
        RegimeConfig{
            5, "skewed_rare_h6", 2, 6,
            56, 64, 380, 440, 195.0, 225.0, 14.0, 22.0, 0.195, 0.20,
            24.0, 38.0, 0.05, 7, 14,
            0.0010, 0.0290, 0.630, 160, 0.52, 0.32, 0.42, 0.105,
            {0.40, 0.25, 0.17, 0.08, 0.06, 0.04}, 0.05,
            11, 13, 0.74, 10, 14, 0.92, 0.98, 1.95, 0.25, 0.60, 0.025, 0.46, 0.50,
            0xB2109006ULL
        }
    };
}

struct FamilyTruth {
    int32_t L, H, N;
    std::vector<double> freq;                  // K
    std::vector<int32_t> true_origin;          // N
    std::vector<uint8_t> eligible_mixed;       // N
    std::vector<uint8_t> locked_prev;          // N (1 if frag i must match frag i-1)
    std::array<std::vector<int32_t>, 4> copies; // 4 x L
};

void write_truth_bin(const std::string& path, const std::vector<FamilyTruth>& tfs) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open truth file " + path);
    int32_t cnt = static_cast<int32_t>(tfs.size());
    out.write(reinterpret_cast<const char*>(&cnt), sizeof(cnt));
    for (const auto& tf : tfs) {
        int32_t K = tf.L * tf.H;
        out.write(reinterpret_cast<const char*>(&tf.L), sizeof(tf.L));
        out.write(reinterpret_cast<const char*>(&tf.H), sizeof(tf.H));
        out.write(reinterpret_cast<const char*>(&tf.N), sizeof(tf.N));
        out.write(reinterpret_cast<const char*>(tf.freq.data()), K * sizeof(double));
        out.write(reinterpret_cast<const char*>(tf.true_origin.data()), tf.N * sizeof(int32_t));
        out.write(reinterpret_cast<const char*>(tf.eligible_mixed.data()), tf.N * sizeof(uint8_t));
        out.write(reinterpret_cast<const char*>(tf.locked_prev.data()), tf.N * sizeof(uint8_t));
        for (int r = 0; r < 4; ++r) {
            out.write(reinterpret_cast<const char*>(tf.copies[r].data()), tf.L * sizeof(int32_t));
        }
    }
}

std::vector<FamilyTruth> read_truth_bin(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open truth file " + path);
    int32_t cnt = 0;
    in.read(reinterpret_cast<char*>(&cnt), sizeof(cnt));
    std::vector<FamilyTruth> tfs(cnt);
    for (int i = 0; i < cnt; ++i) {
        auto& tf = tfs[i];
        in.read(reinterpret_cast<char*>(&tf.L), sizeof(tf.L));
        in.read(reinterpret_cast<char*>(&tf.H), sizeof(tf.H));
        in.read(reinterpret_cast<char*>(&tf.N), sizeof(tf.N));
        int32_t K = tf.L * tf.H;
        tf.freq.resize(K);
        tf.true_origin.resize(tf.N);
        tf.eligible_mixed.resize(tf.N);
        tf.locked_prev.resize(tf.N);
        in.read(reinterpret_cast<char*>(tf.freq.data()), K * sizeof(double));
        in.read(reinterpret_cast<char*>(tf.true_origin.data()), tf.N * sizeof(int32_t));
        in.read(reinterpret_cast<char*>(tf.eligible_mixed.data()), tf.N * sizeof(uint8_t));
        in.read(reinterpret_cast<char*>(tf.locked_prev.data()), tf.N * sizeof(uint8_t));
        for (int r = 0; r < 4; ++r) {
            tf.copies[r].resize(tf.L);
            in.read(reinterpret_cast<char*>(tf.copies[r].data()), tf.L * sizeof(int32_t));
        }
    }
    return tfs;
}

FamilyTruth emit_one_family(std::mt19937_64& rng, const RegimeConfig& cfg, std::ostream& out) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> norm01(0.0, 1.0);

    const int L = cfg.L;
    const int H = cfg.H;
    const int K = L * H;

    int m = std::uniform_int_distribution<int>(cfg.m_min, cfg.m_max)(rng);
    int min_path_len = std::max(cfg.len_min, 2 * m + 20);
    int max_path_len = std::max(min_path_len + 10, cfg.len_max);
    int base_len = std::uniform_int_distribution<int>(min_path_len, max_path_len)(rng);
    double mean_span_raw = cfg.mean_min + (cfg.mean_max - cfg.mean_min) * u01(rng);
    double sd_span = cfg.sd_min + (cfg.sd_max - cfg.sd_min) * u01(rng);
    double gap = cfg.gap_min + (cfg.gap_max - cfg.gap_min) * u01(rng);

    double gc = 0.35 + 0.30 * u01(rng);
    std::vector<double> bp_probs = {(1.0 - gc) * 0.5, gc * 0.5, gc * 0.5, (1.0 - gc) * 0.5};
    std::string ancestor(base_len, 'A');
    for (char& c : ancestor) c = kBases[sample_discrete(rng, bp_probs)];

    // Conserved homologous tract (~65% of base_len) on left or right half, leaving ~140 bp
    // polymorphic flank so straddling fragments have all SNPs on one mate (testing 1-bp indel
    // marginalization) while conserved-only fragments test doublet HMM pooling and SV length norm.
    int core_len = static_cast<int>(std::llround(base_len * cfg.conserved_frac));
    bool core_on_left = (u01(rng) < 0.5);
    int core_lo = core_on_left ? 0 : (base_len - core_len);
    int core_hi = core_lo + core_len;
    int min_sv_len = std::max(225, 2 * m + 20);

    std::vector<std::string> hap_tpl(H);
    for (int h = 0; h < H; ++h) {
        std::string s = ancestor;
        for (int pos = 0; pos < base_len; ++pos) {
            if (pos >= core_lo && pos < core_hi) continue;
            if (u01(rng) < cfg.allele_snp_rate) {
                s[pos] = kBases[(base_to_idx(s[pos]) + std::uniform_int_distribution<int>(1, 3)(rng)) & 3];
            }
        }
        if (cfg.phased_indel_max > 0 && u01(rng) < cfg.phased_indel_prob) {
            bool do_del = (u01(rng) < 0.75);
            int max_del = std::min(core_len - 80, static_cast<int>(s.size()) - min_sv_len);
            if (do_del && max_del >= 40) {
                int sz = std::uniform_int_distribution<int>(
                    std::min(max_del, std::max(40, cfg.phased_indel_max * 2 / 3)),
                    std::min(max_del, cfg.phased_indel_max))(rng);
                // Trim from outer edge of conserved tract so remaining conserved prefix/suffix stays 100% homologous
                if (core_on_left) {
                    s.erase(0, sz);
                } else {
                    s.erase(static_cast<int>(s.size()) - sz, sz);
                }
            } else {
                int sz = std::uniform_int_distribution<int>(
                    40, std::min(160, cfg.phased_indel_max))(rng);
                if (static_cast<int>(s.size()) + sz <= 880) {
                    std::string ins(sz, 'A');
                    for (char& c : ins) c = kBases[std::uniform_int_distribution<int>(0, 3)(rng)];
                    if (core_on_left) s.insert(0, ins);
                    else s.append(ins);
                }
            }
        }
        hap_tpl[h] = std::move(s);
    }

    std::vector<std::vector<std::pair<int, int>>> locus_psvs(L);
    for (int l = 0; l < L; ++l) {
        for (int pos = 0; pos < base_len; ++pos) {
            if (pos >= core_lo && pos < core_hi) continue;
            if (u01(rng) < cfg.paralog_snp_rate) {
                locus_psvs[l].emplace_back(pos, std::uniform_int_distribution<int>(1, 3)(rng));
            }
        }
    }

    std::vector<std::string> paths(K);
    for (int l = 0; l < L; ++l) {
        bool loc_indel = (cfg.phased_indel_max > 0 && u01(rng) < cfg.loc_indel_prob);
        int loc_indel_sz = loc_indel ? std::uniform_int_distribution<int>(30, 90)(rng) : 0;
        bool loc_indel_ins = (u01(rng) < 0.5);
        std::string loc_ins_str(loc_indel_sz, 'A');
        for (char& c : loc_ins_str) c = kBases[std::uniform_int_distribution<int>(0, 3)(rng)];

        for (int h = 0; h < H; ++h) {
            std::string s = hap_tpl[h];
            if (!(l > 0 && u01(rng) < cfg.full_share_prob)) {
                int len_diff = static_cast<int>(s.size()) - base_len;
                for (auto [p, shift] : locus_psvs[l]) {
                    int q = core_on_left ? (p + len_diff) : p;
                    if (q >= 0 && q < static_cast<int>(s.size())) {
                        s[q] = kBases[(base_to_idx(s[q]) + shift) & 3];
                    }
                }
                if (loc_indel) {
                    if (loc_indel_ins && static_cast<int>(s.size()) + loc_indel_sz <= 880) {
                        if (core_on_left) s.insert(0, loc_ins_str);
                        else s.append(loc_ins_str);
                    } else if (!loc_indel_ins && static_cast<int>(s.size()) - loc_indel_sz >= min_sv_len) {
                        if (core_on_left) s.erase(0, loc_indel_sz);
                        else s.erase(static_cast<int>(s.size()) - loc_indel_sz, loc_indel_sz);
                    }
                }
                s = mutate_seq(rng, s, cfg.paralog_snp_rate * 0.10, 0.0, 0, min_sv_len, 880);
            } else {
                int src_l = std::uniform_int_distribution<int>(0, l - 1)(rng);
                s = paths[src_l * H + h];
            }
            if (l > 0 && u01(rng) < cfg.gene_conv_prob) {
                int src_l = std::uniform_int_distribution<int>(0, l - 1)(rng);
                const std::string& donor = paths[src_l * H + h];
                int common = static_cast<int>(std::min(donor.size(), s.size()));
                int seg_len = common / 3 + std::uniform_int_distribution<int>(0, common / 3)(rng);
                if (seg_len > common) seg_len = common;
                int pos = std::uniform_int_distribution<int>(0, common - seg_len)(rng);
                for (int q = 0; q < seg_len; ++q) s[pos + q] = donor[pos + q];
            }
            paths[l * H + h] = std::move(s);
        }
    }

    int min_P = 100000, max_P = 0;
    for (const auto& p : paths) {
        int plen = static_cast<int>(p.size());
        min_P = std::min(min_P, plen);
        max_P = std::max(max_P, plen);
    }
    double mean_hi = std::min(445.0, double(min_P - 6));
    double mean_lo = std::max(140.0, double(2 * m + 12));
    double mean_span = std::clamp(mean_span_raw, mean_lo, std::max(mean_lo, mean_hi));

    std::vector<double> freq(K);
    for (int l = 0; l < L; ++l) {
        std::vector<double> raw(H);
        double s = 0.0;
        std::vector<int> perm(H);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int h = 0; h < H; ++h) {
            double f = cfg.base_freqs[perm[h]] * std::exp(cfg.freq_jitter * norm01(rng));
            if (f < 0.005) f = 0.005;
            raw[h] = f;
            s += f;
        }
        int sum_int = 0;
        for (int h = 0; h < H - 1; ++h) {
            int v = std::max(2000, static_cast<int>(std::llround((raw[h] / s) * 1e6)));
            freq[l * H + h] = v * 1e-6;
            sum_int += v;
        }
        int last_v = 1000000 - sum_int;
        if (last_v < 2000) {
            int deficit = 2000 - last_v;
            int mx_h = 0;
            for (int h = 1; h < H - 1; ++h)
                if (freq[l * H + h] > freq[l * H + mx_h]) mx_h = h;
            freq[l * H + mx_h] -= deficit * 1e-6;
            last_v = 2000;
        }
        freq[l * H + H - 1] = last_v * 1e-6;
    }

    FamilyTruth tf;
    tf.L = L;
    tf.H = H;
    tf.freq = freq;
    for (int r = 0; r < 4; ++r) tf.copies[r].resize(L);

    std::array<std::vector<int>, 3> dosage;
    for (int mem = 0; mem < 3; ++mem) dosage[mem].assign(K, 0);

    for (int l = 0; l < L; ++l) {
        std::vector<double> lf(freq.begin() + l * H, freq.begin() + (l + 1) * H);
        int t0 = sample_discrete(rng, lf);
        int r0 = sample_discrete(rng, lf);
        int t1 = sample_discrete(rng, lf);
        int r1 = sample_discrete(rng, lf);
        tf.copies[0][l] = t0;
        tf.copies[1][l] = r0;
        tf.copies[2][l] = t1;
        tf.copies[3][l] = r1;
        dosage[0][l * H + t0]++; dosage[0][l * H + r0]++;
        dosage[1][l * H + t1]++; dosage[1][l * H + r1]++;
        dosage[2][l * H + t0]++; dosage[2][l * H + t1]++;
    }

    int num_parts = std::uniform_int_distribution<int>(cfg.parts_min, cfg.parts_max)(rng);
    struct PartData {
        int member;
        int count;
        double collision;
        std::vector<double> capture;
        std::vector<double> sw;
    };
    std::vector<PartData> parts;
    parts.reserve(num_parts);
    int N = 0;
    for (int pi = 0; pi < num_parts; ++pi) {
        PartData pd;
        pd.member = (pi < 3) ? pi : std::uniform_int_distribution<int>(0, 2)(rng);
        bool is_small = (u01(rng) < cfg.small_part_prob);
        int cnt = is_small
            ? ((u01(rng) < 0.85) ? 1 : 2)
            : std::uniform_int_distribution<int>(cfg.count_min, cfg.count_max)(rng);
        if (N + cnt > 300) cnt = 300 - N;
        if (cnt <= 0) break;
        pd.count = cnt;
        N += cnt;

        if (is_small) {
            pd.collision = (cnt == 1 || u01(rng) < 0.45) ? 0.0 : (0.05 + 0.25 * u01(rng));
        } else {
            pd.collision = cfg.coll_min + (cfg.coll_max - cfg.coll_min) * u01(rng);
        }
        pd.collision = std::round(pd.collision * 10000.0) / 10000.0;
        pd.capture.resize(K);
        for (int l = 0; l < L; ++l) {
            double l_bias = cfg.cap_locus_bias * norm01(rng);
            for (int h = 0; h < H; ++h) {
                double val = std::exp(l_bias + cfg.cap_log_sd * norm01(rng));
                if (val < 0.1) val = 0.1;
                if (val > 10.0) val = 10.0;
                pd.capture[l * H + h] = std::round(val * 10000.0) / 10000.0;
            }
        }
        pd.sw.resize(cnt - 1);
        if (cnt >= 8) {
            int cut1 = cnt / 2 - 1;
            int cut2 = -1;
            if (cnt >= 14 && u01(rng) < 0.30) {
                cut1 = 4;
                cut2 = cnt - 6;
            }
            for (int t = 0; t < cnt - 1; ++t) {
                if (t == cut1 || t == cut2) {
                    pd.sw[t] = std::round((cfg.loose_sw_min + (cfg.loose_sw_max - cfg.loose_sw_min) * u01(rng)) * 10000.0) / 10000.0;
                } else {
                    if (u01(rng) < cfg.exact_zero_link_prob) {
                        pd.sw[t] = 0.0;
                    } else {
                        pd.sw[t] = std::round((0.001 + 0.003 * u01(rng)) * 10000.0) / 10000.0;
                    }
                }
            }
        } else {
            for (int t = 0; t < cnt - 1; ++t) {
                if (u01(rng) < cfg.tight_link_prob) {
                    pd.sw[t] = (u01(rng) < cfg.exact_zero_link_prob)
                        ? 0.0
                        : std::round((0.001 + 0.009 * u01(rng)) * 10000.0) / 10000.0;
                } else {
                    pd.sw[t] = std::round((cfg.loose_sw_min + (cfg.loose_sw_max - cfg.loose_sw_min) * u01(rng)) * 10000.0) / 10000.0;
                }
            }
        }
        parts.push_back(std::move(pd));
    }

    tf.N = N;
    tf.true_origin.resize(N);
    tf.eligible_mixed.assign(N, 0);
    tf.locked_prev.assign(N, 0);

    auto sample_span = [&](int P) -> int {
        int min_s = 2 * m + 2;
        std::vector<double> probs(P - min_s + 1);
        double sum_p = 0.0;
        for (int s = min_s; s <= P; ++s) {
            double z1 = (s - 0.5 - mean_span) / sd_span;
            double z2 = (s + 0.5 - mean_span) / sd_span;
            double p = norm_interval_prob(z1, z2);
            probs[s - min_s] = p;
            sum_p += p;
        }
        if (sum_p <= 0.0) {
            return std::clamp(static_cast<int>(std::llround(mean_span)), min_s, P);
        }
        double r = u01(rng) * sum_p;
        double acc = 0.0;
        for (int s = min_s; s <= P; ++s) {
            acc += probs[s - min_s];
            if (r <= acc || s == P) return s;
        }
        return P;
    };

    out << L << ' ' << H << ' ' << N << ' '
        << std::fixed << std::setprecision(4) << mean_span << ' '
        << sd_span << ' ' << gap << '\n';
    for (int j = 0; j < K; ++j) {
        out << std::fixed << std::setprecision(6) << freq[j] << ' ' << paths[j] << '\n';
    }
    for (const auto& pd : parts) {
        out << pd.count << ' ' << std::fixed << std::setprecision(4) << pd.collision;
        for (int j = 0; j < K; ++j) out << ' ' << pd.capture[j];
        for (double sw : pd.sw) out << ' ' << sw;
        out << '\n';
    }

    int frag_idx = 0;
    for (const auto& pd : parts) {
        std::vector<double> tpl_probs(K);
        double Z = 0.0;
        for (int j = 0; j < K; ++j) {
            tpl_probs[j] = dosage[pd.member][j] * pd.capture[j];
            Z += tpl_probs[j];
        }
        for (int j = 0; j < K; ++j) tpl_probs[j] /= Z;

        std::vector<int> part_cols(pd.count);
        if (u01(rng) >= pd.collision) {
            int c0 = sample_discrete(rng, tpl_probs);
            for (int t = 0; t < pd.count; ++t) part_cols[t] = c0;
        } else {
            int c0 = sample_discrete(rng, tpl_probs);
            int c1 = sample_discrete(rng, tpl_probs);
            int state = (u01(rng) < 0.5) ? 0 : 1;
            part_cols[0] = (state == 0) ? c0 : c1;
            for (int t = 1; t < pd.count; ++t) {
                if (u01(rng) < pd.sw[t - 1]) state = 1 - state;
                part_cols[t] = (state == 0) ? c0 : c1;
            }
        }

        bool has_two_cols = false;
        for (int t = 1; t < pd.count; ++t) {
            if (part_cols[t] != part_cols[0]) { has_two_cols = true; break; }
        }

        for (int t = 0; t < pd.count; ++t) {
            int col = part_cols[t];
            tf.true_origin[frag_idx] = col;
            if (t > 0 && (pd.collision == 0.0 || pd.sw[t - 1] == 0.0)) {
                tf.locked_prev[frag_idx] = 1;
            }
            if (has_two_cols) {
                bool adj_tight = false;
                if (t > 0 && pd.sw[t - 1] <= 0.01) adj_tight = true;
                if (t + 1 < pd.count && pd.sw[t] <= 0.01) adj_tight = true;
                if (adj_tight) tf.eligible_mixed[frag_idx] = 1;
            }

            const std::string& seq = paths[col];
            int P = static_cast<int>(seq.size());
            int span = sample_span(P);
            int start = std::uniform_int_distribution<int>(0, P - span)(rng);
            int end_pos = start + span;

            auto emit_end = [&](const std::string& tpl_fwd_orient, std::string& read_out, std::string& qual_out) {
                read_out.resize(m);
                qual_out.resize(m);
                double g_u = u01(rng);
                if (g_u >= gap) {
                    for (int i = 0; i < m; ++i) read_out[i] = tpl_fwd_orient[i];
                } else if (g_u < 0.5 * gap) {
                    int pos = std::uniform_int_distribution<int>(1, m - 2)(rng);
                    for (int i = 0; i < pos; ++i) read_out[i] = tpl_fwd_orient[i];
                    read_out[pos] = kBases[std::uniform_int_distribution<int>(0, 3)(rng)];
                    for (int i = pos + 1; i < m; ++i) read_out[i] = tpl_fwd_orient[i - 1];
                } else {
                    int pos = std::uniform_int_distribution<int>(1, m - 1)(rng);
                    for (int i = 0; i < pos; ++i) read_out[i] = tpl_fwd_orient[i];
                    for (int i = pos; i < m; ++i) read_out[i] = tpl_fwd_orient[i + 1];
                }
                for (int i = 0; i < m; ++i) {
                    double frac = static_cast<double>(i) / std::max(1, m - 1);
                    double q_mean = cfg.q_base_hi - (cfg.q_base_hi - cfg.q_base_lo) * frac;
                    int q;
                    if (u01(rng) < cfg.q_drop_prob) {
                        q = std::uniform_int_distribution<int>(cfg.q_drop_lo, cfg.q_drop_hi)(rng);
                    } else {
                        q = static_cast<int>(std::llround(q_mean + 2.5 * norm01(rng)));
                    }
                    q = std::clamp(q, 5, 41);
                    qual_out[i] = static_cast<char>(q + 33);
                    double err_p = std::pow(10.0, -static_cast<double>(q) / 10.0);
                    if (u01(rng) < err_p) {
                        int shift = std::uniform_int_distribution<int>(1, 3)(rng);
                        read_out[i] = kBases[(base_to_idx(read_out[i]) + shift) & 3];
                    }
                }
            };

            std::string tpl1(m + 1, 'A');
            for (int i = 0; i < m + 1; ++i) tpl1[i] = seq[start + i];
            std::string tpl2(m + 1, 'A');
            for (int i = 0; i < m + 1; ++i) tpl2[i] = comp_base(seq[end_pos - 1 - i]);

            std::string r1, q1, r2, q2;
            emit_end(tpl1, r1, q1);
            emit_end(tpl2, r2, q2);
            out << pd.member << ' ' << r1 << ' ' << q1 << ' ' << r2 << ' ' << q2 << '\n';
            ++frag_idx;
        }
    }
    return tf;
}

std::string rand_dna(std::mt19937_64& rng, int len) {
    std::uniform_int_distribution<int> d4(0, 3);
    std::string s(len, 'A');
    for (char& c : s) c = kBases[d4(rng)];
    return s;
}

void cmd_gen_regime(int r, int n_fam, const std::string& in_path, const std::string& truth_path) {
    auto regimes = get_regimes();
    if (r < 0 || r >= static_cast<int>(regimes.size())) throw std::runtime_error("bad regime id");
    const auto& cfg = regimes[r];
    std::mt19937_64 rng(cfg.seed);
    std::ofstream out(in_path);
    if (!out) throw std::runtime_error("cannot open " + in_path);
    out << n_fam << '\n';
    std::vector<FamilyTruth> truths;
    truths.reserve(n_fam);
    for (int i = 0; i < n_fam; ++i) {
        truths.push_back(emit_one_family(rng, cfg, out));
    }
    write_truth_bin(truth_path, truths);
}

void cmd_gen_probes(const std::string& dir) {
    auto regimes = get_regimes();
    std::mt19937_64 rng_det(0xD37E123456ULL);

    // 1) Determinism & isolation probes: target (R3-style L=3,H=4), before (R1-style L=2,H=4), after (R4-style L=4,H=3)
    std::ostringstream ss_target, ss_before, ss_after;
    FamilyTruth tf_target = emit_one_family(rng_det, regimes[3], ss_target);
    FamilyTruth tf_before = emit_one_family(rng_det, regimes[1], ss_before);
    FamilyTruth tf_after  = emit_one_family(rng_det, regimes[4], ss_after);

    {
        std::ofstream f(dir + "/det_target.in");
        f << "1\n" << ss_target.str();
    }
    {
        std::ofstream f(dir + "/det_sandwiched.in");
        f << "3\n" << ss_before.str() << ss_target.str() << ss_after.str();
    }
    {
        std::ofstream f(dir + "/det_paired.in");
        f << "2\n" << ss_target.str() << ss_before.str();
    }
    {
        std::ofstream f(dir + "/det_meta.txt");
        f << (tf_before.N + 4) << ' ' << (tf_target.N + 4) << ' ' << (tf_target.L * tf_target.H) << '\n';
    }

    // 2) Unscored adversarial boundary & stress suite (7 distinct legal extreme families)
    std::mt19937_64 rng_st(0x5712E55001ULL);
    std::ofstream sf(dir + "/stress.in");
    std::vector<FamilyTruth> st_truths;
    sf << "7\n";

    auto push_stress_meta = [&](int L, int H, int N, const std::vector<uint8_t>& locked) {
        FamilyTruth tf;
        tf.L = L; tf.H = H; tf.N = N;
        tf.freq.assign(L * H, 1.0 / H);
        tf.true_origin.assign(N, 0);
        tf.eligible_mixed.assign(N, 0);
        tf.locked_prev = locked;
        for (int r = 0; r < 4; ++r) tf.copies[r].assign(L, 0);
        st_truths.push_back(std::move(tf));
    };

    // Stress 1: Max L=4, H=4 (K=16), N=300, count=16 partitions, extreme capture 0.1 & 10.0, coll=0 & coll=1, sw=0 & sw=0.5
    {
        int L = 4, H = 4, K = 16, N = 300, m = 60;
        sf << L << ' ' << H << ' ' << N << " 200.0 20.0 0.10\n";
        std::vector<std::string> paths(K);
        std::string base = rand_dna(rng_st, 320);
        for (int j = 0; j < K; ++j) {
            paths[j] = mutate_seq(rng_st, base, 0.015, 0.3, 8, 220, 400);
            sf << "0.250000 " << paths[j] << '\n';
        }
        std::vector<uint8_t> locked(N, 0);
        std::vector<int> frag_mem;
        int rem = N, p_idx = 0;
        while (rem > 0) {
            int cnt = std::min(16, rem);
            double coll = (p_idx % 3 == 0) ? 0.0 : ((p_idx % 3 == 1) ? 1.0 : 0.5);
            sf << cnt << ' ' << coll;
            for (int j = 0; j < K; ++j) sf << ' ' << (((j + p_idx) % 2 == 0) ? 0.1 : 10.0);
            for (int t = 0; t < cnt - 1; ++t) {
                double sw = (t % 3 == 0) ? 0.0 : ((t % 3 == 1) ? 0.5 : 0.005);
                sf << ' ' << sw;
                if (coll == 0.0 || sw == 0.0) locked[N - rem + t + 1] = 1;
            }
            sf << '\n';
            for (int t = 0; t < cnt; ++t) frag_mem.push_back(p_idx % 3);
            rem -= cnt;
            ++p_idx;
        }
        for (int i = 0; i < N; ++i) {
            const std::string& seq = paths[i % K];
            std::string r1 = seq.substr(0, m);
            std::string r2(m, 'A');
            for (int q = 0; q < m; ++q) r2[q] = comp_base(seq[200 - 1 - q]);
            std::string qstr(m, static_cast<char>(30 + 33));
            sf << frag_mem[i] << ' ' << r1 << ' ' << qstr << ' ' << r2 << ' ' << qstr << '\n';
        }
        push_stress_meta(L, H, N, locked);
    }

    // Stress 2: Max K=18 (L=3, H=6), max m=150, max path_len=900, max mean=450, sd=80, gap=0.2
    {
        int L = 3, H = 6, K = 18, N = 24, m = 150;
        sf << L << ' ' << H << ' ' << N << " 450.0 80.0 0.20\n";
        std::vector<std::string> paths(K);
        std::string base = rand_dna(rng_st, 900);
        for (int j = 0; j < K; ++j) {
            paths[j] = mutate_seq(rng_st, base, 0.01, 0.0, 0, 900, 900);
            double fr = (j % H == 0) ? 0.995 : 0.001;
            sf << std::fixed << std::setprecision(6) << fr << ' ' << paths[j] << '\n';
        }
        std::vector<uint8_t> locked(N, 0);
        // 3 partitions of 8
        for (int p = 0; p < 3; ++p) {
            double coll = (p == 0) ? 0.0 : 0.75;
            sf << 8 << ' ' << coll;
            for (int j = 0; j < K; ++j) sf << ' ' << (0.1 + 0.5 * j);
            for (int t = 0; t < 7; ++t) {
                double sw = (t % 2 == 0) ? 0.0 : 0.4;
                sf << ' ' << sw;
                if (coll == 0.0 || sw == 0.0) locked[p * 8 + t + 1] = 1;
            }
            sf << '\n';
        }
        for (int i = 0; i < N; ++i) {
            const std::string& seq = paths[i % K];
            std::string r1 = seq.substr(100, m);
            std::string r2(m, 'A');
            for (int q = 0; q < m; ++q) r2[q] = comp_base(seq[550 - 1 - q]);
            std::string q1(m, static_cast<char>(41 + 33));
            std::string q2(m, static_cast<char>(5 + 33));
            sf << (i / 8) << ' ' << r1 << ' ' << q1 << ' ' << r2 << ' ' << q2 << '\n';
        }
        push_stress_meta(L, H, N, locked);
    }

    // Stress 3: Minimal legal L=2, H=2, N=3, m=50, P=200, mean=140, sd=5, gap=0.0, singleton partitions
    {
        int L = 2, H = 2, K = 4, N = 3, m = 50;
        sf << L << ' ' << H << ' ' << N << " 140.0 5.0 0.0\n";
        std::vector<std::string> paths(K);
        std::string base = rand_dna(rng_st, 200);
        for (int j = 0; j < K; ++j) {
            paths[j] = mutate_seq(rng_st, base, 0.02, 0.0, 0, 200, 200);
            sf << ((j % 2 == 0) ? "0.999000 " : "0.001000 ") << paths[j] << '\n';
        }
        for (int i = 0; i < N; ++i) sf << "1 0.0 1.0 1.0 1.0 1.0\n";
        for (int i = 0; i < N; ++i) {
            const std::string& seq = paths[i % K];
            std::string r1 = seq.substr(20, m);
            std::string r2(m, 'A');
            for (int q = 0; q < m; ++q) r2[q] = comp_base(seq[160 - 1 - q]);
            std::string qstr(m, static_cast<char>(41 + 33));
            sf << i << ' ' << r1 << ' ' << qstr << ' ' << r2 << ' ' << qstr << '\n';
        }
        push_stress_meta(L, H, N, std::vector<uint8_t>(N, 0));
    }

    // Stress 4: 100% IDENTICAL sequences across all K=9 columns (L=3, H=3), distinct capture & freqs
    {
        int L = 3, H = 3, K = 9, N = 12, m = 60;
        sf << L << ' ' << H << ' ' << N << " 180.0 15.0 0.05\n";
        std::string identical = rand_dna(rng_st, 300);
        double frs[3] = {0.70, 0.25, 0.05};
        for (int j = 0; j < K; ++j) {
            sf << std::fixed << std::setprecision(6) << frs[j % 3] << ' ' << identical << '\n';
        }
        std::vector<uint8_t> locked(N, 0);
        for (int p = 0; p < 3; ++p) {
            double coll = (p == 1) ? 0.0 : 0.6;
            sf << 4 << ' ' << coll;
            for (int j = 0; j < K; ++j) sf << ' ' << (j == p * 3 ? 10.0 : 0.1);
            for (int t = 0; t < 3; ++t) {
                double sw = (t == 1) ? 0.0 : 0.25;
                sf << ' ' << sw;
                if (coll == 0.0 || sw == 0.0) locked[p * 4 + t + 1] = 1;
            }
            sf << '\n';
        }
        std::string r1 = identical.substr(30, m);
        std::string r2(m, 'A');
        for (int q = 0; q < m; ++q) r2[q] = comp_base(identical[210 - 1 - q]);
        std::string qstr(m, static_cast<char>(35 + 33));
        for (int i = 0; i < N; ++i) {
            sf << (i / 4) << ' ' << r1 << ' ' << qstr << ' ' << r2 << ' ' << qstr << '\n';
        }
        push_stress_meta(L, H, N, locked);
    }

    // Stress 5: Zero-anchor / extreme conflicting Q41 reads (poly-A reads vs GC-rich paths)
    {
        int L = 2, H = 3, K = 6, N = 9, m = 55;
        sf << L << ' ' << H << ' ' << N << " 170.0 10.0 0.05\n";
        for (int j = 0; j < K; ++j) {
            std::string gc_path(250, 'G');
            for (int i = 0; i < 250; ++i) gc_path[i] = ((i + j) % 2 == 0) ? 'G' : 'C';
            sf << ((j % 3 == 0) ? "0.500000 " : "0.250000 ") << gc_path << '\n';
        }
        std::vector<uint8_t> locked(N, 0);
        for (int p = 0; p < 3; ++p) {
            sf << 3 << ' ' << (p == 0 ? 0.0 : 0.8);
            for (int j = 0; j < K; ++j) sf << " 1.0";
            sf << " 0.0 0.3\n";
            locked[p * 3 + 1] = 1;
            if (p == 0) locked[p * 3 + 2] = 1;
        }
        std::string polyA(m, 'A');
        std::string q41(m, static_cast<char>(41 + 33));
        for (int i = 0; i < N; ++i) {
            sf << (i / 3) << ' ' << polyA << ' ' << q41 << ' ' << polyA << ' ' << q41 << '\n';
        }
        push_stress_meta(L, H, N, locked);
    }

    // Stress 6: Exact single-span boundary m=99, P=200 (2m+2 == P, start=0, span=200 only!) + edge alignment
    {
        int L = 2, H = 2, K = 4, N = 6, m = 99;
        sf << L << ' ' << H << ' ' << N << " 200.0 5.0 0.02\n";
        std::vector<std::string> paths(K);
        std::string base = rand_dna(rng_st, 200);
        for (int j = 0; j < K; ++j) {
            paths[j] = mutate_seq(rng_st, base, 0.02, 0.0, 0, 200, 200);
            sf << "0.500000 " << paths[j] << '\n';
        }
        std::vector<uint8_t> locked(N, 0);
        for (int p = 0; p < 3; ++p) {
            sf << "2 0.5 1.0 2.0 3.0 4.0 0.0\n";
            locked[p * 2 + 1] = 1;
        }
        for (int i = 0; i < N; ++i) {
            const std::string& seq = paths[i % K];
            std::string r1 = seq.substr(0, m);
            std::string r2(m, 'A');
            for (int q = 0; q < m; ++q) r2[q] = comp_base(seq[200 - 1 - q]);
            std::string qstr(m, static_cast<char>(25 + 33));
            sf << (i / 2) << ' ' << r1 << ' ' << qstr << ' ' << r2 << ' ' << qstr << '\n';
        }
        push_stress_meta(L, H, N, locked);
    }

    // Stress 7: Fixed repeated starts + extreme conflicting member genotypes (parent 0 vs child conflict test)
    {
        int L = 2, H = 3, K = 6, N = 12, m = 60;
        sf << L << ' ' << H << ' ' << N << " 180.0 10.0 0.01\n";
        std::vector<std::string> paths(K);
        for (int j = 0; j < K; ++j) {
            paths[j] = rand_dna(rng_st, 260); // Completely distinct paths
            sf << ((j % 3 == 0) ? "0.998000 " : "0.001000 ") << paths[j] << '\n';
        }
        std::vector<uint8_t> locked(N, 0);
        // Member 0 sees 4 copies of path 0, Member 1 sees 4 copies of path 1, Child sees 4 copies of path 2 (impossible at Q41 except via tiny error!)
        for (int p = 0; p < 3; ++p) {
            sf << "4 0.0 1.0 1.0 1.0 1.0 1.0 1.0 0.2 0.3 0.4\n";
            locked[p * 4 + 1] = locked[p * 4 + 2] = locked[p * 4 + 3] = 1;
        }
        std::string q41(m, static_cast<char>(41 + 33));
        for (int p = 0; p < 3; ++p) {
            const std::string& seq = paths[p];
            std::string r1 = seq.substr(10, m);
            std::string r2(m, 'A');
            for (int q = 0; q < m; ++q) r2[q] = comp_base(seq[190 - 1 - q]);
            for (int t = 0; t < 4; ++t) {
                sf << p << ' ' << r1 << ' ' << q41 << ' ' << r2 << ' ' << q41 << '\n';
            }
        }
        push_stress_meta(L, H, N, locked);
    }

    write_truth_bin(dir + "/stress.bin", st_truths);
}

void cmd_score_or_validate(const std::string& truth_path, const std::string& out_path, bool compute_metrics) {
    auto truths = read_truth_bin(truth_path);
    std::ifstream in(out_path);
    if (!in) {
        std::cout << "{\"ok\": false, \"error\": \"cannot open output file\"}\n";
        return;
    }

    double loc_sum = 0, path_sum = 0, minor_sum = 0, mixed_sum = 0, trans_sum = 0, dos_sum = 0;
    long long n_frag = 0, n_minor = 0, n_mixed = 0, n_trans = 0, n_dos = 0;
    double max_sum_err = 0.0;
    double max_lock_err = 0.0;
    long long checked_rows = 0;
    long long checked_locks = 0;

    std::string line;
    auto read_row = [&](int expected_k, std::vector<double>& vals, std::string& err) -> bool {
        if (!std::getline(in, line)) {
            err = "unexpected EOF while reading row";
            return false;
        }
        vals.clear();
        const char* p = line.c_str();
        char* endp = nullptr;
        while (*p) {
            while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
            if (!*p) break;
            double v = std::strtod(p, &endp);
            if (endp == p) {
                err = "non-numeric token in output row";
                return false;
            }
            if (!std::isfinite(v) || v < 0.0 || v > 1.0) {
                err = "value out of [0,1] or non-finite";
                return false;
            }
            vals.push_back(v);
            p = endp;
        }
        if (static_cast<int>(vals.size()) != expected_k) {
            err = "wrong column count: got " + std::to_string(vals.size()) + " expected " + std::to_string(expected_k);
            return false;
        }
        ++checked_rows;
        return true;
    };

    std::vector<double> row, prev_row;
    std::string err;

    for (size_t fi = 0; fi < truths.size(); ++fi) {
        const auto& tf = truths[fi];
        const int L = tf.L, H = tf.H, K = L * H, N = tf.N;

        for (int i = 0; i < N; ++i) {
            if (!read_row(K, row, err)) {
                std::cout << "{\"ok\": false, \"error\": \"family " << fi << " origin row " << i << ": " << err << "\"}\n";
                return;
            }
            double rsum = 0.0;
            for (double v : row) rsum += v;
            double serr = std::abs(rsum - 1.0);
            if (serr > max_sum_err) max_sum_err = serr;
            if (serr > 1e-6) {
                std::cout << "{\"ok\": false, \"error\": \"family " << fi << " origin row " << i
                          << " sum=" << std::setprecision(12) << rsum << " exceeds 1e-6 tol\"}\n";
                return;
            }
            if (tf.locked_prev[i]) {
                ++checked_locks;
                for (int j = 0; j < K; ++j) {
                    double lerr = std::abs(row[j] - prev_row[j]);
                    if (lerr > max_lock_err) max_lock_err = lerr;
                    if (lerr > 1e-6) {
                        std::cout << "{\"ok\": false, \"error\": \"family " << fi << " locked-link violation at frag "
                                  << i << " col " << j << " diff=" << std::setprecision(12) << lerr << "\"}\n";
                        return;
                    }
                }
            }
            if (compute_metrics) {
                int tj = tf.true_origin[i];
                int tb = tj / H;
                double sum_q2 = 0.0, q_b = 0.0;
                for (int l = 0; l < L; ++l) {
                    double ql = 0.0;
                    for (int h = 0; h < H; ++h) ql += row[l * H + h];
                    sum_q2 += ql * ql;
                    if (l == tb) q_b = ql;
                }
                loc_sum += (1.0 - 2.0 * q_b + sum_q2);
                double nll = -std::log(std::max(1e-6, row[tj]));
                path_sum += nll;
                ++n_frag;
                if (tf.freq[tj] < 0.145) {
                    minor_sum += nll;
                    ++n_minor;
                }
                if (tf.eligible_mixed[i]) {
                    mixed_sum += nll;
                    ++n_mixed;
                }
            }
            prev_row = row;
        }

        std::array<std::vector<double>, 4> cpy;
        for (int r = 0; r < 4; ++r) {
            if (!read_row(K, cpy[r], err)) {
                std::cout << "{\"ok\": false, \"error\": \"family " << fi << " copies row " << r << ": " << err << "\"}\n";
                return;
            }
            for (int l = 0; l < L; ++l) {
                double bsum = 0.0;
                for (int h = 0; h < H; ++h) bsum += cpy[r][l * H + h];
                double serr = std::abs(bsum - 1.0);
                if (serr > max_sum_err) max_sum_err = serr;
                if (serr > 1e-6) {
                    std::cout << "{\"ok\": false, \"error\": \"family " << fi << " copies row " << r
                              << " locus " << l << " sum=" << std::setprecision(12) << bsum << " exceeds 1e-6 tol\"}\n";
                    return;
                }
            }
        }
        if (compute_metrics) {
            for (int l = 0; l < L; ++l) {
                auto e_vec = [&](int r, int h) -> double {
                    return cpy[r][l * H + h] - (h == tf.copies[r][l] ? 1.0 : 0.0);
                };
                for (int r : {0, 2}) {
                    double sq = 0.0;
                    for (int h = 0; h < H; ++h) { double e = e_vec(r, h); sq += e * e; }
                    trans_sum += sq;
                    ++n_trans;
                }
                for (auto [r, s] : std::array<std::pair<int,int>, 3>{{{0,1},{2,3},{0,2}}}) {
                    double sq = 0.0;
                    for (int h = 0; h < H; ++h) { double e = e_vec(r, h) + e_vec(s, h); sq += e * e; }
                    dos_sum += sq;
                    ++n_dos;
                }
            }
        }
    }

    // Ensure no trailing non-empty rows
    while (std::getline(in, line)) {
        bool non_ws = false;
        for (char c : line) if (c != ' ' && c != '\t' && c != '\r' && c != '\n') { non_ws = true; break; }
        if (non_ws) {
            std::cout << "{\"ok\": false, \"error\": \"extra trailing output rows\"}\n";
            return;
        }
    }

    std::cout << std::setprecision(17)
              << "{\"ok\": true"
              << ", \"checked_rows\": " << checked_rows
              << ", \"checked_locks\": " << checked_locks
              << ", \"max_sum_err\": " << max_sum_err
              << ", \"max_lock_err\": " << max_lock_err
              << ", \"loc_sum\": " << loc_sum
              << ", \"path_sum\": " << path_sum
              << ", \"minor_sum\": " << minor_sum
              << ", \"mixed_sum\": " << mixed_sum
              << ", \"trans_sum\": " << trans_sum
              << ", \"dos_sum\": " << dos_sum
              << ", \"n_frag\": " << n_frag
              << ", \"n_minor\": " << n_minor
              << ", \"n_mixed\": " << n_mixed
              << ", \"n_trans\": " << n_trans
              << ", \"n_dos\": " << n_dos
              << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) return 2;
        std::string cmd = argv[1];
        if (cmd == "gen-regime") {
            if (argc != 6) return 2;
            cmd_gen_regime(std::stoi(argv[2]), std::stoi(argv[3]), argv[4], argv[5]);
        } else if (cmd == "gen-probes") {
            if (argc != 3) return 2;
            cmd_gen_probes(argv[2]);
        } else if (cmd == "score") {
            if (argc != 4) return 2;
            cmd_score_or_validate(argv[2], argv[3], true);
        } else if (cmd == "validate") {
            if (argc != 4) return 2;
            cmd_score_or_validate(argv[2], argv[3], false);
        } else {
            return 2;
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cout << "{\"ok\": false, \"error\": \"" << ex.what() << "\"}\n";
        return 0;
    }
}
