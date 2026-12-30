#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct RegimeSpec {
    int id;
    const char* name;
    int L, H;
    uint64_t seed;
    int base_len;
    int m;
    double mean_lo, mean_hi;
    double sd_lo, sd_hi;
    double gap_lo, gap_hi;
    double q_mean, q_sd;
    int q_lo, q_hi;
    double psv_rate;
    int n_shared_hap_snp;
    int n_private_hap_snp;
    int len_step_loc;
    int len_step_hap;
    double freq_alpha;
    double cap_log_sd;
    double coll_zero_p;
    double coll_high_p;
    double coll_mid_lo, coll_mid_hi;
    double last_coll_zero_p;
    double last_coll_high_p;
    double sw_zero_p;
    double sw_lo, sw_hi;
    int cnt_init_lo, cnt_init_hi;
    int cnt_mid_lo, cnt_mid_hi;
    int cnt_last_lo, cnt_last_hi;
    double all_zero_train_p;
    double init_coll_p;
};

static const RegimeSpec REGIMES[6] = {
    // R0: L=2, H=3, paralogous duplication + capture efficiency skew
    {0, "paralog_capture_skew", 2, 3, 0xA1F03D4C8B219011ULL, 305, 52, 180, 220, 16, 26, 0.05, 0.09, 18.0, 4.0, 7, 36,
     1.34, 18, 0, 0, 0, 0.98, 1.0, 0.25, 0.35, 0.25, 0.60, 0.35, 0.10, 0.08, 0.32, 0.48, 2, 4, 2, 3, 1, 1, 0.12, 0.25},
    // R1: L=2, H=4, phased structural length variants (insert-span driven) + allele sharing
    {1, "multihap_insert_span", 2, 4, 0xB2E14C5D9C32A122ULL, 305, 52, 180, 220, 12, 18, 0.04, 0.08, 17.8, 4.0, 7, 36,
     0.64, 18, 0, 9, 6, 1.00, 1.0, 0.24, 0.36, 0.25, 0.60, 0.45, 0.05, 0.08, 0.30, 0.48, 2, 3, 2, 3, 1, 1, 0.10, 0.25},
    // R2: L=3, H=3, 3-locus segmental dup + high instrument indel rate (0.14-0.20) + noisy Q
    {2, "high_indel_3locus", 3, 3, 0xC3D25B6EAD43B233ULL, 285, 50, 170, 210, 16, 26, 0.14, 0.20, 17.2, 4.0, 6, 34,
     1.28, 28, 0, 5, 0, 0.62, 1.0, 0.20, 0.35, 0.25, 0.65, 0.45, 0.05, 0.08, 0.36, 0.49, 2, 3, 1, 2, 1, 1, 0.10, 0.25},
    // R3: L=3, H=3, extreme homology + high collision cascade + late-train exhaustion
    {3, "homology_carryover_cascade", 3, 3, 0xD4C36A7FBE54C344ULL, 275, 50, 170, 210, 18, 30, 0.09, 0.15, 18.2, 4.0, 6, 34,
     1.52, 30, 0, 0, 0, 0.44, 1.05, 0.15, 0.45, 0.35, 0.72, 0.45, 0.05, 0.08, 0.40, 0.49, 2, 3, 1, 2, 1, 1, 0.08, 0.25},
    // R4: L=4, H=2, 4-locus deep-train depletion (D=8) + inter-locus gene conversion
    {4, "four_locus_deep_depletion", 4, 2, 0xE5B47980CF65D455ULL, 250, 50, 160, 195, 15, 24, 0.06, 0.10, 19.5, 4.0, 6, 34,
     1.72, 28, 0, 7, 0, 1.05, 1.1, 0.22, 0.35, 0.25, 0.65, 0.35, 0.10, 0.08, 0.36, 0.49, 1, 2, 1, 2, 1, 1, 0.10, 0.25},
    // R5: L=2, H=5, 5-allele multi-allelic joint stress (indels + span + carryover + rare alleles)
    {5, "five_hap_joint_stress", 2, 5, 0xF6A58891D076E566ULL, 340, 52, 185, 235, 13, 22, 0.11, 0.17, 17.2, 4.0, 6, 34,
     0.89, 22, 0, 0, 5, 0.72, 1.0, 0.18, 0.42, 0.30, 0.70, 0.50, 0.05, 0.08, 0.32, 0.48, 2, 3, 2, 3, 1, 1, 0.08, 0.25},
};

static inline char comp_base(char c) {
    switch (c) {
        case 'A': return 'T';
        case 'C': return 'G';
        case 'G': return 'C';
        case 'T': return 'A';
        default: return 'A';
    }
}

static inline char rand_other_base(char c, std::mt19937_64& rng) {
    static const char B[4] = {'A', 'C', 'G', 'T'};
    int idx = (c == 'A' ? 0 : (c == 'C' ? 1 : (c == 'G' ? 2 : 3)));
    int r = static_cast<int>(rng() % 3);
    if (r >= idx) ++r;
    return B[r];
}

static inline char rand_base(std::mt19937_64& rng) {
    static const char B[4] = {'A', 'C', 'G', 'T'};
    return B[rng() & 3];
}

static inline double normal_bin_prob(int s, double mean, double sd) {
    constexpr double inv_sqrt2 = 0.70710678118654752440;
    double a = (s - 0.5 - mean) / sd;
    double b = (s + 0.5 - mean) / sd;
    if (a >= 0.0) return 0.5 * (std::erfc(a * inv_sqrt2) - std::erfc(b * inv_sqrt2));
    if (b <= 0.0) return 0.5 * (std::erfc(-b * inv_sqrt2) - std::erfc(-a * inv_sqrt2));
    return 0.5 * (std::erf(b * inv_sqrt2) - std::erf(a * inv_sqrt2));
}

static int sample_span(int min_s, int max_s, double mean, double sd, std::mt19937_64& rng) {
    std::vector<double> w(max_s - min_s + 1);
    double tot = 0.0;
    for (int s = min_s; s <= max_s; ++s) {
        double p = normal_bin_prob(s, mean, sd);
        if (p < 0.0) p = 0.0;
        w[s - min_s] = p;
        tot += p;
    }
    if (tot <= 0.0) return std::clamp(int(std::llround(mean)), min_s, max_s);
    std::uniform_real_distribution<double> u01(0.0, tot);
    double r = u01(rng);
    double acc = 0.0;
    for (int i = 0; i < static_cast<int>(w.size()); ++i) {
        acc += w[i];
        if (r <= acc) return min_s + i;
    }
    return max_s;
}

struct PartMeta {
    int32_t begin, count, member;
    uint8_t is_first_in_train;
    double collision;
    std::vector<double> sw;
};

struct FamTruth {
    int32_t L, H, N;
    uint8_t check_inventory;
    int32_t g0t[4], g0r[4], g1t[4], g1r[4];
    std::vector<int32_t> frag_col;
    std::vector<uint8_t> is_exhaust;
    std::vector<uint8_t> is_junc;
    std::vector<PartMeta> parts;
};

template <typename T>
void write_pod(std::ostream& os, const T& v) {
    os.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

template <typename T>
bool read_pod(std::istream& is, T& v) {
    return static_cast<bool>(is.read(reinterpret_cast<char*>(&v), sizeof(T)));
}

void save_truths(const std::string& path, const std::vector<FamTruth>& truths) {
    std::ofstream os(path, std::ios::binary);
    int32_t nf = static_cast<int32_t>(truths.size());
    write_pod(os, nf);
    for (const auto& t : truths) {
        write_pod(os, t.L);
        write_pod(os, t.H);
        write_pod(os, t.N);
        write_pod(os, t.check_inventory);
        for (int l = 0; l < 4; ++l) {
            write_pod(os, t.g0t[l]);
            write_pod(os, t.g0r[l]);
            write_pod(os, t.g1t[l]);
            write_pod(os, t.g1r[l]);
        }
        int32_t fc = static_cast<int32_t>(t.frag_col.size());
        write_pod(os, fc);
        if (fc > 0) {
            os.write(reinterpret_cast<const char*>(t.frag_col.data()), fc * sizeof(int32_t));
            os.write(reinterpret_cast<const char*>(t.is_exhaust.data()), fc * sizeof(uint8_t));
            os.write(reinterpret_cast<const char*>(t.is_junc.data()), fc * sizeof(uint8_t));
        }
        int32_t np = static_cast<int32_t>(t.parts.size());
        write_pod(os, np);
        for (const auto& pm : t.parts) {
            write_pod(os, pm.begin);
            write_pod(os, pm.count);
            write_pod(os, pm.member);
            write_pod(os, pm.is_first_in_train);
            write_pod(os, pm.collision);
            int32_t nsw = static_cast<int32_t>(pm.sw.size());
            write_pod(os, nsw);
            if (nsw > 0) os.write(reinterpret_cast<const char*>(pm.sw.data()), nsw * sizeof(double));
        }
    }
}

bool load_truths(const std::string& path, std::vector<FamTruth>& truths) {
    std::ifstream is(path, std::ios::binary);
    if (!is) return false;
    int32_t nf = 0;
    if (!read_pod(is, nf)) return false;
    truths.resize(nf);
    for (int i = 0; i < nf; ++i) {
        auto& t = truths[i];
        if (!read_pod(is, t.L) || !read_pod(is, t.H) || !read_pod(is, t.N) || !read_pod(is, t.check_inventory))
            return false;
        for (int l = 0; l < 4; ++l) {
            if (!read_pod(is, t.g0t[l]) || !read_pod(is, t.g0r[l]) ||
                !read_pod(is, t.g1t[l]) || !read_pod(is, t.g1r[l]))
                return false;
        }
        int32_t fc = 0;
        if (!read_pod(is, fc)) return false;
        t.frag_col.resize(fc);
        t.is_exhaust.resize(fc);
        t.is_junc.resize(fc);
        if (fc > 0) {
            if (!is.read(reinterpret_cast<char*>(t.frag_col.data()), fc * sizeof(int32_t))) return false;
            if (!is.read(reinterpret_cast<char*>(t.is_exhaust.data()), fc * sizeof(uint8_t))) return false;
            if (!is.read(reinterpret_cast<char*>(t.is_junc.data()), fc * sizeof(uint8_t))) return false;
        }
        int32_t np = 0;
        if (!read_pod(is, np)) return false;
        t.parts.resize(np);
        for (int p = 0; p < np; ++p) {
            auto& pm = t.parts[p];
            if (!read_pod(is, pm.begin) || !read_pod(is, pm.count) || !read_pod(is, pm.member) ||
                !read_pod(is, pm.is_first_in_train) || !read_pod(is, pm.collision))
                return false;
            int32_t nsw = 0;
            if (!read_pod(is, nsw)) return false;
            pm.sw.resize(nsw);
            if (nsw > 0 && !is.read(reinterpret_cast<char*>(pm.sw.data()), nsw * sizeof(double))) return false;
        }
    }
    return true;
}

void emit_one_scored_family(const RegimeSpec& sp, std::mt19937_64& rng, std::ostream& out, FamTruth& tf) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> norm01(0.0, 1.0);
    std::gamma_distribution<double> gam(sp.freq_alpha, 1.0);

    int L = sp.L, H = sp.H, K = L * H, D = 2 * L;
    int m = sp.m;
    int min_span = 2 * m + 2;

    double mean = std::round((sp.mean_lo + (sp.mean_hi - sp.mean_lo) * u01(rng)) * 100.0) / 100.0;
    double sd = std::round((sp.sd_lo + (sp.sd_hi - sp.sd_lo) * u01(rng)) * 100.0) / 100.0;
    double gap = std::round((sp.gap_lo + (sp.gap_hi - sp.gap_lo) * u01(rng)) * 10000.0) / 10000.0;

    std::vector<double> freq(K);
    for (int l = 0; l < L; ++l) {
        double s = 0.0;
        for (int h = 0; h < H; ++h) {
            freq[l * H + h] = gam(rng) + 0.02;
            s += freq[l * H + h];
        }
        double rsum = 0.0;
        for (int h = 0; h < H; ++h) {
            double v = std::max(0.005, freq[l * H + h] / s);
            v = std::round(v * 100000.0) / 100000.0;
            freq[l * H + h] = v;
            rsum += v;
        }
        int best_h = 0;
        for (int h = 1; h < H; ++h) if (freq[l * H + h] > freq[l * H + best_h]) best_h = h;
        freq[l * H + best_h] = std::round((freq[l * H + best_h] + (1.0 - rsum)) * 100000.0) / 100000.0;
    }

    int base_len = std::max(min_span + 10, sp.base_len);
    std::string anc(base_len, 'A');
    for (int i = 0; i < base_len; ++i) anc[i] = rand_base(rng);

    std::vector<std::string> hap_backbone(H, anc);
    for (int s_idx = 0; s_idx < sp.n_shared_hap_snp; ++s_idx) {
        int pos = static_cast<int>(rng() % base_len);
        char alt = rand_other_base(anc[pos], rng);
        uint64_t mask = rng() % ((1ULL << H) - 1) + 1;
        if (mask == (1ULL << H) - 1) mask = 1ULL << (rng() % H);
        for (int h = 0; h < H; ++h) {
            if (mask & (1ULL << h)) hap_backbone[h][pos] = alt;
        }
    }

    std::vector<std::string> paths(K);
    for (int l = 0; l < L; ++l)
        for (int h = 0; h < H; ++h) paths[l * H + h] = hap_backbone[h];

    int n_psv = static_cast<int>(std::floor(sp.psv_rate)) +
                (u01(rng) < (sp.psv_rate - std::floor(sp.psv_rate)) ? 1 : 0);
    for (int p = 0; p < n_psv; ++p) {
        int pos = static_cast<int>(rng() % base_len);
        char perm[4] = {'A', 'C', 'G', 'T'};
        std::shuffle(perm, perm + 4, rng);
        for (int l = 0; l < L; ++l)
            for (int h = 0; h < H; ++h) paths[l * H + h][pos] = perm[l];
    }

    for (int s_idx = 0; s_idx < sp.n_private_hap_snp; ++s_idx) {
        int pos = static_cast<int>(rng() % base_len);
        int l = static_cast<int>(rng() % L);
        char alt = rand_other_base(anc[pos], rng);
        uint64_t mask = rng() % ((1ULL << H) - 1) + 1;
        if (mask == (1ULL << H) - 1) mask = 1ULL << (rng() % H);
        for (int h = 0; h < H; ++h)
            if (mask & (1ULL << h)) paths[l * H + h][pos] = alt;
    }

    if (sp.len_step_loc > 0 || sp.len_step_hap > 0) {
        int ins_pos = base_len / 2;
        std::string insert_pool(160, 'A');
        for (char& c : insert_pool) c = rand_base(rng);
        for (int l = 0; l < L; ++l) {
            for (int h = 0; h < H; ++h) {
                int extra = l * sp.len_step_loc + (h % 3) * sp.len_step_hap;
                if (extra > 0 && static_cast<int>(paths[l * H + h].size()) + extra <= 900) {
                    paths[l * H + h].insert(ins_pos, insert_pool.substr(0, extra));
                }
            }
        }
    }

    tf = FamTruth{};
    tf.L = L;
    tf.H = H;
    tf.check_inventory = 1;
    auto draw_allele = [&](int l) {
        double r = u01(rng);
        double acc = 0.0;
        for (int h = 0; h < H; ++h) {
            acc += freq[l * H + h];
            if (r <= acc) return h;
        }
        return H - 1;
    };
    for (int l = 0; l < L; ++l) {
        tf.g0t[l] = draw_allele(l);
        tf.g0r[l] = draw_allele(l);
        tf.g1t[l] = draw_allele(l);
        tf.g1r[l] = draw_allele(l);
    }

    int res[3][8];
    for (int l = 0; l < L; ++l) {
        res[0][2 * l] = l * H + tf.g0t[l];
        res[0][2 * l + 1] = l * H + tf.g0r[l];
        res[1][2 * l] = l * H + tf.g1t[l];
        res[1][2 * l + 1] = l * H + tf.g1r[l];
        res[2][2 * l] = l * H + tf.g0t[l];
        res[2][2 * l + 1] = l * H + tf.g1t[l];
    }

    std::vector<int> pulse_order;
    for (int m_id = 0; m_id < 3; ++m_id)
        for (int t = 0; t < D; ++t) pulse_order.push_back(m_id);
    std::shuffle(pulse_order.begin(), pulse_order.end(), rng);

    bool all_zero_coll[3];
    for (int m_id = 0; m_id < 3; ++m_id) all_zero_coll[m_id] = (u01(rng) < sp.all_zero_train_p);

    int m_t[3] = {0, 0, 0};
    bool used[3][8] = {};
    int last_emit[3] = {-1, -1, -1};

    struct PartOut {
        int member, count;
        double collision;
        std::vector<double> cap;
        std::vector<double> sw;
        std::vector<int> cols;
        bool is_first, is_last;
    };
    std::vector<PartOut> pouts;
    int total_N = 0;

    for (int who : pulse_order) {
        int t = m_t[who]++;
        PartOut po;
        po.member = who;
        po.is_first = (t == 0);
        po.is_last = (t == D - 1);

        if (t == 0) {
            po.count = sp.cnt_init_lo + static_cast<int>(rng() % (sp.cnt_init_hi - sp.cnt_init_lo + 1));
        } else if (t == D - 1) {
            po.count = sp.cnt_last_lo + static_cast<int>(rng() % (sp.cnt_last_hi - sp.cnt_last_lo + 1));
        } else {
            po.count = sp.cnt_mid_lo + static_cast<int>(rng() % (sp.cnt_mid_hi - sp.cnt_mid_lo + 1));
        }
        if (total_N + po.count > 300) po.count = std::max(1, 300 - total_N);
        total_N += po.count;

        if (all_zero_coll[who]) {
            po.collision = 0.0;
        } else if (t == 0) {
            if (u01(rng) < sp.init_coll_p) {
                po.collision = std::round((0.5 + 0.48 * u01(rng)) * 10000.0) / 10000.0;
            } else {
                po.collision = 0.0;
            }
        } else if (t == D - 1) {
            double r = u01(rng);
            if (r < sp.last_coll_zero_p) {
                po.collision = 0.0;
            } else if (r < sp.last_coll_zero_p + sp.last_coll_high_p) {
                po.collision = std::round((0.90 + 0.095 * u01(rng)) * 10000.0) / 10000.0;
            } else {
                po.collision = std::round((sp.coll_mid_lo + (sp.coll_mid_hi - sp.coll_mid_lo) * u01(rng)) * 10000.0) / 10000.0;
            }
        } else {
            double r = u01(rng);
            if (r < sp.coll_zero_p) {
                po.collision = 0.0;
            } else if (r < sp.coll_zero_p + sp.coll_high_p) {
                po.collision = std::round((0.90 + 0.095 * u01(rng)) * 10000.0) / 10000.0;
            } else {
                po.collision = std::round((sp.coll_mid_lo + (sp.coll_mid_hi - sp.coll_mid_lo) * u01(rng)) * 10000.0) / 10000.0;
            }
        }

        po.cap.resize(K);
        for (int c = 0; c < K; ++c) {
            double val = std::exp(sp.cap_log_sd * norm01(rng));
            val = std::clamp(val, 0.1, 10.0);
            po.cap[c] = std::round(val * 10000.0) / 10000.0;
        }

        po.sw.resize(po.count - 1);
        for (int i = 0; i < po.count - 1; ++i) {
            if (u01(rng) < sp.sw_zero_p) {
                po.sw[i] = 0.0;
            } else {
                double v = sp.sw_lo + (sp.sw_hi - sp.sw_lo) * u01(rng);
                po.sw[i] = std::round(std::clamp(v, 0.0, 0.5) * 10000.0) / 10000.0;
            }
        }

        double sum_w = 0.0;
        for (int b = 0; b < D; ++b) if (!used[who][b]) sum_w += po.cap[res[who][b]];
        double dr = u01(rng) * sum_w;
        int chosen_b = -1;
        double acc = 0.0;
        for (int b = 0; b < D; ++b) {
            if (used[who][b]) continue;
            acc += po.cap[res[who][b]];
            if (dr <= acc) { chosen_b = b; break; }
        }
        if (chosen_b < 0) {
            for (int b = D - 1; b >= 0; --b) if (!used[who][b]) { chosen_b = b; break; }
        }
        used[who][chosen_b] = true;
        int fresh_col = res[who][chosen_b];

        po.cols.resize(po.count);
        if (t == 0 || u01(rng) >= po.collision) {
            std::fill(po.cols.begin(), po.cols.end(), fresh_col);
            last_emit[who] = fresh_col;
        } else {
            int prev_col = last_emit[who];
            int st = 0;
            po.cols[0] = prev_col;
            for (int i = 0; i < po.count - 1; ++i) {
                if (u01(rng) < po.sw[i]) st ^= 1;
                po.cols[i + 1] = (st == 0 ? prev_col : fresh_col);
            }
            last_emit[who] = po.cols.back();
        }
        pouts.push_back(std::move(po));
    }

    out << L << ' ' << H << ' ' << total_N << ' ' << mean << ' ' << sd << ' ' << gap << '\n';
    for (int j = 0; j < K; ++j) {
        out << freq[j] << ' ' << paths[j] << '\n';
    }
    tf.N = total_N;
    std::vector<int> frag_member;
    frag_member.reserve(total_N);
    int cur_idx = 0;
    for (const auto& po : pouts) {
        out << po.count << ' ' << po.collision;
        for (double x : po.cap) out << ' ' << x;
        for (double x : po.sw) out << ' ' << x;
        out << '\n';
        PartMeta pm{cur_idx, po.count, po.member, static_cast<uint8_t>(po.is_first ? 1 : 0), po.collision, po.sw};
        tf.parts.push_back(std::move(pm));
        for (int i = 0; i < po.count; ++i) {
            tf.frag_col.push_back(po.cols[i]);
            frag_member.push_back(po.member);
            tf.is_exhaust.push_back((po.is_last && i == 0) ? 1 : 0);
            tf.is_junc.push_back((!po.is_first && po.collision >= 0.9 && i == 0) ? 1 : 0);
        }
        cur_idx += po.count;
    }

    auto emit_end_noise = [&](std::string& seq, std::string& qual) {
        qual.resize(m);
        for (int i = 0; i < m; ++i) {
            // Mild realistic 5'->3' cycle quality gradient (mean-preserving)
            double grad = 1.0 - 2.0 * (double(i) / double(std::max(1, m - 1)));
            int q = std::clamp(int(std::llround(sp.q_mean + grad + sp.q_sd * norm01(rng))), sp.q_lo, sp.q_hi);
            qual[i] = static_cast<char>(q + 33);
            double err = std::pow(10.0, -double(q) / 10.0);
            if (u01(rng) < err) seq[i] = rand_other_base(seq[i], rng);
        }
    };

    for (int i = 0; i < total_N; ++i) {
        int col = tf.frag_col[i];
        const std::string& P = paths[col];
        int plen = static_cast<int>(P.size());
        int S = sample_span(min_span, plen, mean, sd, rng);
        int pos = static_cast<int>(rng() % (plen - S + 1));
        int R = pos + S;

        std::string r1;
        double u1 = u01(rng);
        if (u1 >= gap) {
            r1 = P.substr(pos, m);
        } else if (u1 < 0.5 * gap) {
            int k_ins = 1 + static_cast<int>(rng() % (m - 2));
            r1.reserve(m);
            r1.append(P, pos, k_ins);
            r1.push_back(rand_base(rng));
            r1.append(P, pos + k_ins, m - 1 - k_ins);
        } else {
            int d_del = 1 + static_cast<int>(rng() % (m - 1));
            r1.reserve(m);
            r1.append(P, pos, d_del);
            r1.append(P, pos + d_del + 1, m - d_del);
        }
        std::string q1;
        emit_end_noise(r1, q1);

        std::string rc(m + 1, 'A');
        for (int u = 0; u < m + 1; ++u) rc[u] = comp_base(P[R - 1 - u]);
        std::string r2;
        double u2 = u01(rng);
        if (u2 >= gap) {
            r2 = rc.substr(0, m);
        } else if (u2 < 0.5 * gap) {
            int k_ins = 1 + static_cast<int>(rng() % (m - 2));
            r2.reserve(m);
            r2.append(rc, 0, k_ins);
            r2.push_back(rand_base(rng));
            r2.append(rc, k_ins, m - 1 - k_ins);
        } else {
            int d_del = 1 + static_cast<int>(rng() % (m - 1));
            r2.reserve(m);
            r2.append(rc, 0, d_del);
            r2.append(rc, d_del + 1, m - d_del);
        }
        std::string q2;
        emit_end_noise(r2, q2);

        out << frag_member[i] << ' ' << r1 << ' ' << q1 << ' ' << r2 << ' ' << q2 << '\n';
    }
}

int cmd_gen_regime(int rid, int nf, const std::string& in_path, const std::string& truth_path) {
    if (rid < 0 || rid >= 6) return 2;
    const RegimeSpec& sp = REGIMES[rid];
    std::mt19937_64 rng(sp.seed);
    std::ofstream out(in_path);
    out << nf << '\n';
    std::vector<FamTruth> truths(nf);
    for (int f = 0; f < nf; ++f) {
        emit_one_scored_family(sp, rng, out, truths[f]);
    }
    save_truths(truth_path, truths);
    return 0;
}

struct ParseCheckResult {
    bool format_ok = true;
    std::string error_msg;
    long long prob_violations = 0;
    long long link_violations = 0;
    long long inv_violations = 0;
    double max_sum_err = 0.0;
    double max_link_err = 0.0;
    double max_inv_err = 0.0;
    double loc_sum = 0, path_sum = 0, exh_sum = 0, junc_sum = 0, trans_sum = 0, dos_sum = 0;
    long long loc_n = 0, path_n = 0, exh_n = 0, junc_n = 0, trans_n = 0, dos_n = 0;
};

ParseCheckResult evaluate_output(const std::string& out_path, const std::vector<FamTruth>& truths,
                                 bool score_accuracy,
                                 std::vector<std::vector<std::vector<double>>>* capture_rows = nullptr) {
    ParseCheckResult R;
    std::ifstream in(out_path);
    if (!in) {
        R.format_ok = false;
        R.error_msg = "cannot open output file";
        return R;
    }
    std::string line;
    for (size_t fi = 0; fi < truths.size(); ++fi) {
        const auto& tf = truths[fi];
        int K = tf.L * tf.H;
        std::vector<std::vector<double>> origin(tf.N, std::vector<double>(K));
        std::vector<std::vector<double>> copies(4, std::vector<double>(K));
        std::vector<std::vector<double>> all_rows;
        if (capture_rows) all_rows.reserve(tf.N + 4);

        for (int i = 0; i < tf.N + 4; ++i) {
            if (!std::getline(in, line)) {
                R.format_ok = false;
                R.error_msg = "unexpected EOF at family " + std::to_string(fi) + " row " + std::to_string(i);
                return R;
            }
            std::istringstream iss(line);
            auto& row = (i < tf.N) ? origin[i] : copies[i - tf.N];
            for (int c = 0; c < K; ++c) {
                if (!(iss >> row[c])) {
                    R.format_ok = false;
                    R.error_msg = "missing/non-numeric token at family " + std::to_string(fi) + " row " + std::to_string(i);
                    return R;
                }
                if (!std::isfinite(row[c]) || row[c] < 0.0 || row[c] > 1.0) {
                    R.prob_violations++;
                }
            }
            std::string extra;
            if (iss >> extra) {
                R.format_ok = false;
                R.error_msg = "extra token at family " + std::to_string(fi) + " row " + std::to_string(i);
                return R;
            }
            if (i < tf.N) {
                double s = std::accumulate(row.begin(), row.end(), 0.0);
                double err = std::abs(s - 1.0);
                if (err > R.max_sum_err) R.max_sum_err = err;
                if (err > 1e-6) R.prob_violations++;
            } else {
                for (int l = 0; l < tf.L; ++l) {
                    double s = 0.0;
                    for (int h = 0; h < tf.H; ++h) s += row[l * tf.H + h];
                    double err = std::abs(s - 1.0);
                    if (err > R.max_sum_err) R.max_sum_err = err;
                    if (err > 1e-6) R.prob_violations++;
                }
            }
            if (capture_rows) all_rows.push_back(row);
        }
        if (capture_rows) capture_rows->push_back(std::move(all_rows));

        // Locked links & physical inventory
        int qual_pulses[3] = {0, 0, 0};
        std::vector<double> F_sum[3];
        for (int m_id = 0; m_id < 3; ++m_id) F_sum[m_id].assign(K, 0.0);

        for (const auto& pm : tf.parts) {
            bool locked_all = (pm.is_first_in_train != 0) || (pm.collision == 0.0);
            if (locked_all && tf.check_inventory) {
                qual_pulses[pm.member]++;
                for (int c = 0; c < K; ++c) F_sum[pm.member][c] += origin[pm.begin][c];
            }
            for (int i = 0; i + 1 < pm.count; ++i) {
                if (locked_all || pm.sw[i] == 0.0) {
                    for (int c = 0; c < K; ++c) {
                        double d = std::abs(origin[pm.begin + i][c] - origin[pm.begin + i + 1][c]);
                        if (d > R.max_link_err) R.max_link_err = d;
                        if (d > 1e-6) R.link_violations++;
                    }
                }
            }
        }

        int pairs[3][2] = {{0, 1}, {2, 3}, {0, 2}};
        if (tf.check_inventory) {
            int D = 2 * tf.L;
            for (int m_id = 0; m_id < 3; ++m_id) {
                bool all_q = (qual_pulses[m_id] == D);
                for (int c = 0; c < K; ++c) {
                    double Cj = copies[pairs[m_id][0]][c] + copies[pairs[m_id][1]][c];
                    double diff = F_sum[m_id][c] - Cj;
                    double err = all_q ? std::abs(diff) : std::max(0.0, diff);
                    if (err > R.max_inv_err) R.max_inv_err = err;
                    if (err > 1e-6) R.inv_violations++;
                }
            }
        }

        if (score_accuracy) {
            for (int i = 0; i < tf.N; ++i) {
                int j = tf.frag_col[i];
                int b = j / tf.H;
                double sum_q2 = 0.0, qb = 0.0;
                for (int l = 0; l < tf.L; ++l) {
                    double ql = 0.0;
                    for (int h = 0; h < tf.H; ++h) ql += origin[i][l * tf.H + h];
                    sum_q2 += ql * ql;
                    if (l == b) qb = ql;
                }
                R.loc_sum += (1.0 - 2.0 * qb + sum_q2);
                R.loc_n++;
                double ploss = -std::log(std::max(1e-6, origin[i][j]));
                R.path_sum += ploss;
                R.path_n++;
                if (tf.is_exhaust[i]) { R.exh_sum += ploss; R.exh_n++; }
                if (tf.is_junc[i]) { R.junc_sum += ploss; R.junc_n++; }
            }
            int true_rows[4][4];
            for (int l = 0; l < tf.L; ++l) {
                true_rows[0][l] = tf.g0t[l];
                true_rows[1][l] = tf.g0r[l];
                true_rows[2][l] = tf.g1t[l];
                true_rows[3][l] = tf.g1r[l];
            }
            for (int l = 0; l < tf.L; ++l) {
                for (int r : {0, 2}) {
                    double sq = 0.0;
                    for (int h = 0; h < tf.H; ++h) {
                        double e = copies[r][l * tf.H + h] - (h == true_rows[r][l] ? 1.0 : 0.0);
                        sq += e * e;
                    }
                    R.trans_sum += sq;
                    R.trans_n++;
                }
                for (int p_i = 0; p_i < 3; ++p_i) {
                    int r = pairs[p_i][0], s = pairs[p_i][1];
                    double sq = 0.0;
                    for (int h = 0; h < tf.H; ++h) {
                        double er = copies[r][l * tf.H + h] - (h == true_rows[r][l] ? 1.0 : 0.0);
                        double es = copies[s][l * tf.H + h] - (h == true_rows[s][l] ? 1.0 : 0.0);
                        double d = er + es;
                        sq += d * d;
                    }
                    R.dos_sum += sq;
                    R.dos_n++;
                }
            }
        }
    }
    // Ensure no extra non-whitespace lines remain
    while (std::getline(in, line)) {
        std::istringstream iss(line);
        std::string tok;
        if (iss >> tok) {
            R.format_ok = false;
            R.error_msg = "trailing extra output lines";
            break;
        }
    }
    return R;
}

void print_json_eval(const ParseCheckResult& R) {
    std::cout << std::setprecision(17);
    std::cout << "{"
              << "\"format_ok\":" << (R.format_ok ? "true" : "false") << ","
              << "\"error_msg\":\"" << R.error_msg << "\","
              << "\"prob_violations\":" << R.prob_violations << ","
              << "\"link_violations\":" << R.link_violations << ","
              << "\"inv_violations\":" << R.inv_violations << ","
              << "\"max_sum_err\":" << R.max_sum_err << ","
              << "\"max_link_err\":" << R.max_link_err << ","
              << "\"max_inv_err\":" << R.max_inv_err << ","
              << "\"loc_sum\":" << R.loc_sum << ",\"loc_n\":" << R.loc_n << ","
              << "\"path_sum\":" << R.path_sum << ",\"path_n\":" << R.path_n << ","
              << "\"exh_sum\":" << R.exh_sum << ",\"exh_n\":" << R.exh_n << ","
              << "\"junc_sum\":" << R.junc_sum << ",\"junc_n\":" << R.junc_n << ","
              << "\"trans_sum\":" << R.trans_sum << ",\"trans_n\":" << R.trans_n << ","
              << "\"dos_sum\":" << R.dos_sum << ",\"dos_n\":" << R.dos_n
              << "}\n";
}

int cmd_score_regime(const std::string& truth_path, const std::string& out_path) {
    std::vector<FamTruth> truths;
    if (!load_truths(truth_path, truths)) {
        std::cerr << "Failed to load truths\n";
        return 2;
    }
    auto R = evaluate_output(out_path, truths, true, nullptr);
    print_json_eval(R);
    return 0;
}

// Isolation / determinism probe generator: [F_t], [F_t], [F_pre, F_t, F_suf], [F_t, F_oth]
int cmd_gen_iso(const std::string& work_dir) {
    std::mt19937_64 rng(0x517CC1B727220A95ULL);
    std::ostringstream s_pre, s_t, s_suf, s_oth;
    FamTruth t_pre, t_t, t_suf, t_oth;
    emit_one_scored_family(REGIMES[1], rng, s_pre, t_pre);
    emit_one_scored_family(REGIMES[2], rng, s_t, t_t);
    emit_one_scored_family(REGIMES[4], rng, s_suf, t_suf);
    emit_one_scored_family(REGIMES[5], rng, s_oth, t_oth);

    { std::ofstream f(work_dir + "/iso_a.in"); f << "1\n" << s_t.str(); }
    { std::ofstream f(work_dir + "/iso_b.in"); f << "1\n" << s_t.str(); }
    { std::ofstream f(work_dir + "/iso_c.in"); f << "3\n" << s_pre.str() << s_t.str() << s_suf.str(); }
    { std::ofstream f(work_dir + "/iso_d.in"); f << "2\n" << s_t.str() << s_oth.str(); }

    save_truths(work_dir + "/iso_a.truth", {t_t});
    save_truths(work_dir + "/iso_c.truth", {t_pre, t_t, t_suf});
    save_truths(work_dir + "/iso_d.truth", {t_t, t_oth});
    return 0;
}

int cmd_check_iso(const std::string& work_dir) {
    std::vector<FamTruth> ta, tc, td;
    if (!load_truths(work_dir + "/iso_a.truth", ta) ||
        !load_truths(work_dir + "/iso_c.truth", tc) ||
        !load_truths(work_dir + "/iso_d.truth", td)) return 2;

    std::vector<std::vector<std::vector<double>>> ra, rb, rc, rd;
    auto ea = evaluate_output(work_dir + "/iso_a.out", ta, false, &ra);
    auto eb = evaluate_output(work_dir + "/iso_b.out", ta, false, &rb);
    auto ec = evaluate_output(work_dir + "/iso_c.out", tc, false, &rc);
    auto ed = evaluate_output(work_dir + "/iso_d.out", td, false, &rd);

    auto max_diff = [](const std::vector<std::vector<double>>& x, const std::vector<std::vector<double>>& y) -> double {
        if (x.size() != y.size()) return 1e9;
        double mx = 0.0;
        for (size_t i = 0; i < x.size(); ++i) {
            if (x[i].size() != y[i].size()) return 1e9;
            for (size_t j = 0; j < x[i].size(); ++j) {
                double d = std::abs(x[i][j] - y[i][j]);
                if (!std::isfinite(d)) return 1e9;
                if (d > mx) mx = d;
            }
        }
        return mx;
    };

    bool valid = ea.format_ok && eb.format_ok && ec.format_ok && ed.format_ok &&
                 ea.prob_violations == 0 && eb.prob_violations == 0 && ec.prob_violations == 0 && ed.prob_violations == 0 &&
                 ea.link_violations == 0 && eb.link_violations == 0 && ec.link_violations == 0 && ed.link_violations == 0 &&
                 ea.inv_violations == 0 && eb.inv_violations == 0 && ec.inv_violations == 0 && ed.inv_violations == 0;

    double d_rep = (ra.size() == 1 && rb.size() == 1) ? max_diff(ra[0], rb[0]) : 1e9;
    double d_sand = (ra.size() == 1 && rc.size() == 3) ? max_diff(ra[0], rc[1]) : 1e9;
    double d_prec = (ra.size() == 1 && rd.size() == 2) ? max_diff(ra[0], rd[0]) : 1e9;

    std::cout << std::setprecision(17)
              << "{\"valid\":" << (valid ? "true" : "false")
              << ",\"repeat_max_diff\":" << d_rep
              << ",\"sandwiched_max_diff\":" << d_sand
              << ",\"preceded_max_diff\":" << d_prec
              << "}\n";
    return 0;
}

// Helper for building synthetic stress families (unscored, check_inventory = 0)
struct StressBuilder {
    std::mt19937_64 rng{0x1337C0DECAFEBABEULL};
    std::ostringstream body;
    std::vector<FamTruth> truths;

    std::string rand_dna(int len) {
        std::string s(len, 'A');
        for (int i = 0; i < len; ++i) s[i] = rand_base(rng);
        return s;
    }

    std::string rc_dna(const std::string& s) {
        std::string r(s.size(), 'A');
        for (size_t i = 0; i < s.size(); ++i) r[i] = comp_base(s[s.size() - 1 - i]);
        return r;
    }

    void add_custom(int L, int H, double mean, double sd, double gap,
                    const std::vector<double>& freq,
                    const std::vector<std::string>& paths,
                    const std::vector<PartMeta>& parts,
                    const std::vector<std::vector<double>>& caps,
                    const std::vector<std::array<std::string, 4>>& frags,
                    const std::vector<int>& f_members) {
        int K = L * H;
        int N = static_cast<int>(frags.size());
        body << L << ' ' << H << ' ' << N << ' ' << mean << ' ' << sd << ' ' << gap << '\n';
        for (int j = 0; j < K; ++j) body << freq[j] << ' ' << paths[j] << '\n';
        for (size_t pi = 0; pi < parts.size(); ++pi) {
            body << parts[pi].count << ' ' << parts[pi].collision;
            for (double x : caps[pi]) body << ' ' << x;
            for (double x : parts[pi].sw) body << ' ' << x;
            body << '\n';
        }
        for (int i = 0; i < N; ++i) {
            body << f_members[i] << ' ' << frags[i][0] << ' ' << frags[i][1]
                 << ' ' << frags[i][2] << ' ' << frags[i][3] << '\n';
        }
        FamTruth tf{};
        tf.L = L; tf.H = H; tf.N = N; tf.check_inventory = 0;
        tf.parts = parts;
        truths.push_back(std::move(tf));
    }

    void make_simple_frags(const std::vector<std::string>& paths, int m, int qval, int N,
                           std::vector<std::array<std::string, 4>>& frags, bool polyA = false,
                           bool boundary_starts = false, bool mut_heavy = false) {
        frags.clear();
        std::string qstr(m, static_cast<char>(qval + 33));
        for (int i = 0; i < N; ++i) {
            const auto& P = paths[i % paths.size()];
            int plen = static_cast<int>(P.size());
            int min_s = 2 * m + 2;
            int S = boundary_starts ? min_s : std::min(plen, min_s + static_cast<int>(rng() % std::max(1, plen - min_s + 1)));
            int pos = boundary_starts ? ((i % 2 == 0) ? 0 : (plen - S)) : static_cast<int>(rng() % (plen - S + 1));
            std::string r1 = polyA ? std::string(m, 'A') : P.substr(pos, m);
            std::string r2 = polyA ? std::string(m, 'T') : rc_dna(P.substr(pos + S - m, m));
            if (mut_heavy) {
                for (int k = 0; k < m; k += 4) {
                    r1[k] = rand_other_base(r1[k], rng);
                    r2[k] = rand_other_base(r2[k], rng);
                }
            }
            frags.push_back({r1, qstr, r2, qstr});
        }
    }
};

int cmd_gen_stress(const std::string& in_path, const std::string& truth_path) {
    StressBuilder sb;
    auto unif_freq = [](int L, int H) {
        std::vector<double> f(L * H, 1.0 / H);
        return f;
    };

    // Case 1: Exact minimum N=3, L=2, H=2, m=99, plen=200 (2m+2 == plen, exact single span & start), gap=0.0
    {
        int L = 2, H = 2, K = 4, m = 99;
        std::vector<std::string> paths;
        std::string base = sb.rand_dna(200);
        for (int j = 0; j < K; ++j) {
            std::string p = base;
            p[20 + j * 40] = rand_other_base(p[20 + j * 40], sb.rng);
            paths.push_back(p);
        }
        std::vector<PartMeta> parts = {
            {0, 1, 0, 1, 1.0, {}},
            {1, 1, 1, 1, 0.5, {}},
            {2, 1, 2, 1, 0.0, {}},
        };
        std::vector<std::vector<double>> caps(3, std::vector<double>(K, 1.0));
        std::vector<std::array<std::string, 4>> frags;
        sb.make_simple_frags(paths, m, 41, 3, frags, false, true, false);
        sb.add_custom(L, H, 200.0, 5.0, 0.0, unif_freq(L, H), paths, parts, caps, frags, {0, 1, 2});
    }

    // Case 2: Extreme m=150, plen=302 (exact 2m+2) and plen=900 (max length), gap=0.2, Q=5
    {
        int L = 2, H = 2, K = 4, m = 150;
        std::vector<std::string> paths = {sb.rand_dna(302), sb.rand_dna(900), sb.rand_dna(302), sb.rand_dna(900)};
        std::vector<PartMeta> parts = {
            {0, 3, 0, 1, 1.0, {0.5, 0.5}},
            {3, 3, 0, 0, 0.0, {0.5, 0.5}},
            {6, 3, 0, 0, 1.0, {0.0, 0.5}},
        };
        std::vector<std::vector<double>> caps = {
            {0.1, 10.0, 0.1, 10.0},
            {10.0, 0.1, 10.0, 0.1},
            {1.0, 1.0, 1.0, 1.0}
        };
        std::vector<std::array<std::string, 4>> frags;
        sb.make_simple_frags(paths, m, 5, 9, frags, false, true, false);
        sb.add_custom(L, H, 450.0, 80.0, 0.2, unif_freq(L, H), paths, parts, caps, frags, std::vector<int>(9, 0));
    }

    // Case 3: Multi-train (> 2*D pulses for member 0!), testing train-2-start (pulse D+1) ignores collision=1.0!
    {
        int L = 2, H = 3, K = 6, D = 4, m = 55;
        std::string base = sb.rand_dna(260);
        std::vector<std::string> paths(K, base);
        for (int j = 0; j < K; ++j) paths[j][30 + j * 30] = rand_other_base(paths[j][30 + j * 30], sb.rng);
        std::vector<PartMeta> parts;
        std::vector<std::vector<double>> caps;
        std::vector<int> f_mem;
        int cur = 0;
        for (int p = 0; p < 2 * D + 1; ++p) {
            bool is_first = (p % D == 0);
            int cnt = is_first ? 4 : 2;
            double coll = is_first ? 1.0 : ((p % 2 == 0) ? 0.0 : 0.95);
            std::vector<double> sw(cnt - 1, is_first ? 0.5 : 0.0);
            parts.push_back({cur, cnt, 0, static_cast<uint8_t>(is_first ? 1 : 0), coll, sw});
            caps.push_back(std::vector<double>(K, 1.0));
            for (int k = 0; k < cnt; ++k) f_mem.push_back(0);
            cur += cnt;
        }
        std::vector<std::array<std::string, 4>> frags;
        sb.make_simple_frags(paths, m, 25, cur, frags);
        sb.add_custom(L, H, 180.0, 20.0, 0.05, unif_freq(L, H), paths, parts, caps, frags, f_mem);
    }

    // Case 4: Maximum fragments N=300 with count=16 partitions, extreme switch_prob=0.0 and 0.5, member 2 has 0 pulses
    {
        int L = 2, H = 2, K = 4, m = 50;
        std::vector<std::string> paths = {sb.rand_dna(220), sb.rand_dna(240), sb.rand_dna(260), sb.rand_dna(280)};
        std::vector<PartMeta> parts;
        std::vector<std::vector<double>> caps;
        std::vector<int> f_mem;
        int cur = 0;
        int m_cnt[3] = {0, 0, 0};
        while (cur < 300) {
            int cnt = std::min(16, 300 - cur);
            int who = (parts.size() % 2); // only members 0 and 1, member 2 has 0 pulses!
            bool is_first = (m_cnt[who] % (2 * L) == 0);
            m_cnt[who]++;
            double coll = (parts.size() % 3 == 0) ? 0.0 : 0.9;
            std::vector<double> sw(cnt - 1);
            for (int i = 0; i < cnt - 1; ++i) sw[i] = (i % 3 == 0) ? 0.0 : 0.5;
            parts.push_back({cur, cnt, who, static_cast<uint8_t>(is_first ? 1 : 0), coll, sw});
            caps.push_back({0.1, 2.0, 5.0, 10.0});
            for (int k = 0; k < cnt; ++k) f_mem.push_back(who);
            cur += cnt;
        }
        std::vector<std::array<std::string, 4>> frags;
        sb.make_simple_frags(paths, m, 20, 300, frags);
        sb.add_custom(L, H, 150.0, 15.0, 0.10, unif_freq(L, H), paths, parts, caps, frags, f_mem);
    }

    // Case 5: Identical path sequences across ALL columns + extreme rare frequency 0.001
    {
        int L = 2, H = 3, K = 6, m = 60;
        std::string identical = sb.rand_dna(300);
        std::vector<std::string> paths(K, identical);
        std::vector<double> freq = {0.001, 0.001, 0.998, 0.001, 0.499, 0.500};
        std::vector<PartMeta> parts = {
            {0, 4, 0, 1, 0.8, {0.3, 0.0, 0.4}},
            {4, 3, 1, 1, 0.0, {0.5, 0.5}},
            {7, 3, 2, 1, 0.9, {0.0, 0.0}},
            {10, 3, 0, 0, 1.0, {0.0, 0.5}},
        };
        std::vector<std::vector<double>> caps(4, std::vector<double>(K, 1.0));
        std::vector<int> f_mem = {0,0,0,0, 1,1,1, 2,2,2, 0,0,0};
        std::vector<std::array<std::string, 4>> frags;
        sb.make_simple_frags(paths, m, 30, 13, frags);
        sb.add_custom(L, H, 200.0, 20.0, 0.05, freq, paths, parts, caps, frags, f_mem);
    }

    // Case 6: Missing anchors (poly-A reads + heavily mutated reads) & deep Gaussian tail (mean=450, sd=5 on plen=240)
    {
        int L = 2, H = 2, K = 4, m = 60;
        std::vector<std::string> paths = {sb.rand_dna(240), sb.rand_dna(240), sb.rand_dna(240), sb.rand_dna(240)};
        std::vector<PartMeta> parts = {
            {0, 3, 0, 1, 0.9, {0.5, 0.5}},
            {3, 3, 0, 0, 0.95, {0.0, 0.4}},
            {6, 2, 1, 1, 0.0, {0.5}},
            {8, 2, 2, 1, 0.0, {0.5}},
        };
        std::vector<std::vector<double>> caps(4, std::vector<double>(K, 1.0));
        std::vector<int> f_mem = {0,0,0, 0,0,0, 1,1, 2,2};
        std::vector<std::array<std::string, 4>> frags_a, frags_b;
        sb.make_simple_frags(paths, m, 10, 5, frags_a, true, false, false);  // poly-A -> empty windows!
        sb.make_simple_frags(paths, m, 8, 5, frags_b, false, false, true);   // heavily mutated!
        frags_a.insert(frags_a.end(), frags_b.begin(), frags_b.end());
        sb.add_custom(L, H, 450.0, 5.0, 0.15, unif_freq(L, H), paths, parts, caps, frags_a, f_mem);
    }

    // Case 7: Maximum legal dimension L=4, H=4 (K=16)
    {
        int L = 4, H = 4, K = 16, m = 55;
        std::string base = sb.rand_dna(280);
        std::vector<std::string> paths(K, base);
        for (int j = 0; j < K; ++j) {
            paths[j][15 + j * 15] = rand_other_base(paths[j][15 + j * 15], sb.rng);
        }
        std::vector<PartMeta> parts;
        std::vector<std::vector<double>> caps;
        std::vector<int> f_mem;
        int cur = 0;
        for (int who = 0; who < 3; ++who) {
            for (int t = 0; t < 2 * L; ++t) {
                int cnt = (t == 0) ? 2 : 1;
                double coll = (t == 0) ? 0.5 : 0.7;
                std::vector<double> sw(cnt - 1, 0.3);
                parts.push_back({cur, cnt, who, static_cast<uint8_t>(t == 0 ? 1 : 0), coll, sw});
                caps.push_back(std::vector<double>(K, 1.0));
                for (int k = 0; k < cnt; ++k) f_mem.push_back(who);
                cur += cnt;
            }
        }
        std::vector<std::array<std::string, 4>> frags;
        sb.make_simple_frags(paths, m, 25, cur, frags);
        sb.add_custom(L, H, 190.0, 20.0, 0.05, unif_freq(L, H), paths, parts, caps, frags, f_mem);
    }

    // Case 8: Maximum alleles L=3, H=6 (K=18)
    {
        int L = 3, H = 6, K = 18, m = 55;
        std::string base = sb.rand_dna(280);
        std::vector<std::string> paths(K, base);
        for (int j = 0; j < K; ++j) {
            paths[j][10 + j * 14] = rand_other_base(paths[j][10 + j * 14], sb.rng);
        }
        std::vector<PartMeta> parts;
        std::vector<std::vector<double>> caps;
        std::vector<int> f_mem;
        int cur = 0;
        for (int who = 0; who < 3; ++who) {
            for (int t = 0; t < 2 * L; ++t) {
                int cnt = (t == 0) ? 2 : 1;
                double coll = (t == 0) ? 0.0 : 0.8;
                std::vector<double> sw(cnt - 1, 0.25);
                parts.push_back({cur, cnt, who, static_cast<uint8_t>(t == 0 ? 1 : 0), coll, sw});
                caps.push_back(std::vector<double>(K, 1.0));
                for (int k = 0; k < cnt; ++k) f_mem.push_back(who);
                cur += cnt;
            }
        }
        std::vector<std::array<std::string, 4>> frags;
        sb.make_simple_frags(paths, m, 25, cur, frags);
        sb.add_custom(L, H, 190.0, 20.0, 0.05, unif_freq(L, H), paths, parts, caps, frags, f_mem);
    }

    // Case 9: Contradictory high-Q reads (3 distinct alleles of locus 0 with Q=41 in member 0, testing zero-likelihood stability)
    {
        int L = 2, H = 3, K = 6, m = 60;
        std::vector<std::string> paths;
        for (int j = 0; j < K; ++j) paths.push_back(sb.rand_dna(260));
        std::vector<PartMeta> parts = {
            {0, 2, 0, 1, 0.0, {0.5}},
            {2, 2, 0, 0, 0.0, {0.5}},
            {4, 2, 0, 0, 0.0, {0.5}},
            {6, 2, 1, 1, 0.0, {0.5}},
            {8, 2, 2, 1, 0.0, {0.5}},
        };
        std::vector<std::vector<double>> caps(5, std::vector<double>(K, 1.0));
        std::vector<int> f_mem = {0,0, 0,0, 0,0, 1,1, 2,2};
        std::vector<std::array<std::string, 4>> frags;
        std::string q41(m, static_cast<char>(41 + 33));
        int src_cols[10] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4}; // member 0 sees cols 0,1,2 (all locus 0!)
        for (int i = 0; i < 10; ++i) {
            const auto& P = paths[src_cols[i]];
            frags.push_back({P.substr(10, m), q41, sb.rc_dna(P.substr(170, m)), q41});
        }
        sb.add_custom(L, H, 220.0, 15.0, 0.0, unif_freq(L, H), paths, parts, caps, frags, f_mem);
    }

    // Case 10: One mate anchored + one mate poly-A unanchored, low mean=140, sd=5, m=50
    {
        int L = 2, H = 2, K = 4, m = 50;
        std::vector<std::string> paths = {sb.rand_dna(250), sb.rand_dna(250), sb.rand_dna(250), sb.rand_dna(250)};
        std::vector<PartMeta> parts = {
            {0, 2, 0, 1, 0.5, {0.0}},
            {2, 2, 1, 1, 0.5, {0.4}},
            {4, 2, 2, 1, 0.5, {0.4}},
        };
        std::vector<std::vector<double>> caps(3, std::vector<double>(K, 1.0));
        std::vector<int> f_mem = {0,0, 1,1, 2,2};
        std::vector<std::array<std::string, 4>> frags;
        std::string q25(m, static_cast<char>(25 + 33));
        for (int i = 0; i < 6; ++i) {
            const auto& P = paths[i % K];
            if (i % 2 == 0) frags.push_back({P.substr(0, m), q25, std::string(m, 'A'), q25});
            else frags.push_back({std::string(m, 'C'), q25, sb.rc_dna(P.substr(200, m)), q25});
        }
        sb.add_custom(L, H, 140.0, 5.0, 0.05, unif_freq(L, H), paths, parts, caps, frags, f_mem);
    }

    std::ofstream out(in_path);
    out << sb.truths.size() << '\n' << sb.body.str();
    save_truths(truth_path, sb.truths);
    return 0;
}

int cmd_check_stress(const std::string& truth_path, const std::string& out_path) {
    std::vector<FamTruth> truths;
    if (!load_truths(truth_path, truths)) return 2;
    auto R = evaluate_output(out_path, truths, false, nullptr);
    print_json_eval(R);
    return 0;
}

// Anti-bypass functional sensitivity probe:
// 2 families where paths differ strongly by sequence & phased length; verifies candidate output
// is genuinely driven by sequence/span evidence (not a uniform/prior/stub bypass).
int cmd_gen_antibypass(const std::string& in_path, const std::string& truth_path) {
    StressBuilder sb;
    int L = 2, H = 2, K = 4, m = 60;
    std::string q35(m, static_cast<char>(35 + 33));

    // Family 0: distinct non-homologous paths; member 0 emits col 0, member 1 emits col 1, member 2 emits col 0 & 2
    std::vector<std::string> p0 = {sb.rand_dna(260), sb.rand_dna(260), sb.rand_dna(260), sb.rand_dna(260)};
    std::vector<PartMeta> parts0 = {
        {0, 2, 0, 1, 0.0, {0.0}},
        {2, 2, 1, 1, 0.0, {0.0}},
        {4, 2, 2, 1, 0.0, {0.0}},
    };
    std::vector<std::vector<double>> caps0(3, std::vector<double>(K, 1.0));
    std::vector<std::array<std::string, 4>> frags0 = {
        {p0[0].substr(10, m), q35, sb.rc_dna(p0[0].substr(150, m)), q35},
        {p0[0].substr(20, m), q35, sb.rc_dna(p0[0].substr(160, m)), q35},
        {p0[1].substr(10, m), q35, sb.rc_dna(p0[1].substr(150, m)), q35},
        {p0[1].substr(20, m), q35, sb.rc_dna(p0[1].substr(160, m)), q35},
        {p0[3].substr(10, m), q35, sb.rc_dna(p0[3].substr(150, m)), q35},
        {p0[3].substr(20, m), q35, sb.rc_dna(p0[3].substr(160, m)), q35},
    };
    sb.add_custom(L, H, 200.0, 15.0, 0.02, {0.5, 0.5, 0.5, 0.5}, p0, parts0, caps0, frags0, {0,0,1,1,2,2});

    std::ofstream out(in_path);
    out << sb.truths.size() << '\n' << sb.body.str();
    save_truths(truth_path, sb.truths);
    return 0;
}

int cmd_check_antibypass(const std::string& truth_path, const std::string& out_path) {
    std::vector<FamTruth> truths;
    if (!load_truths(truth_path, truths)) return 2;
    std::vector<std::vector<std::vector<double>>> rows;
    auto R = evaluate_output(out_path, truths, false, &rows);
    bool ok = R.format_ok && R.prob_violations == 0 && R.link_violations == 0 && rows.size() == 1 && rows[0].size() == 10;
    double p_hit = 0.0;
    if (ok) {
        // Expect frag 0->col0, frag 2->col1, frag 4->col3 to have high posterior (> 0.85)
        p_hit = std::min({rows[0][0][0], rows[0][2][1], rows[0][4][3]});
        if (p_hit < 0.85) ok = false;
    }
    std::cout << std::setprecision(10)
              << "{\"passed\":" << (ok ? "true" : "false")
              << ",\"min_true_col_prob\":" << p_hit
              << "}\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::string cmd = argv[1];
    if (cmd == "gen-regime" && argc == 6) {
        return cmd_gen_regime(std::stoi(argv[2]), std::stoi(argv[3]), argv[4], argv[5]);
    }
    if (cmd == "score-regime" && argc == 4) {
        return cmd_score_regime(argv[2], argv[3]);
    }
    if (cmd == "gen-iso" && argc == 3) {
        return cmd_gen_iso(argv[2]);
    }
    if (cmd == "check-iso" && argc == 3) {
        return cmd_check_iso(argv[2]);
    }
    if (cmd == "gen-stress" && argc == 4) {
        return cmd_gen_stress(argv[2], argv[3]);
    }
    if (cmd == "check-stress" && argc == 4) {
        return cmd_check_stress(argv[2], argv[3]);
    }
    if (cmd == "gen-antibypass" && argc == 4) {
        return cmd_gen_antibypass(argv[2], argv[3]);
    }
    if (cmd == "check-antibypass" && argc == 4) {
        return cmd_check_antibypass(argv[2], argv[3]);
    }
    std::cerr << "Unknown command: " << cmd << "\n";
    return 1;
}
