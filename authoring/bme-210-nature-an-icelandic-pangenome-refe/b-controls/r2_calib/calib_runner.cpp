#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

struct RegimeSpec {
    int id;
    const char* name;
    int L, H;
    int n_families;
    uint64_t seed;
    int base_len;
    int m;
    double mean_lo, mean_hi;
    double sd_lo, sd_hi;
    double gap_lo, gap_hi;
    double q_mean, q_sd;
    int q_lo, q_hi;
    double psv_rate;       // expected number of shared PSV coordinates (separating all L loci at same pos)
    int n_shared_hap_snp;  // haplotype-class SNPs shared identically across ALL loci
    int n_private_hap_snp; // within-locus private haplotype SNPs
    int len_step_loc;      // phased length difference between loci (0 = none)
    int len_step_hap;      // phased length difference between haplotypes (0 = none)
    double freq_alpha;     // Dirichlet concentration for allele frequencies
    double cap_log_sd;     // log-normal sd for capture efficiency skew
    double coll_zero_p;    // prob non-init non-last pulse has collision == 0
    double coll_high_p;    // prob non-init non-last pulse has collision in [0.90, 0.99]
    double coll_mid_lo, coll_mid_hi;
    double last_coll_zero_p; // prob pulse D has collision == 0
    double last_coll_high_p; // prob pulse D has collision >= 0.90
    double sw_zero_p;      // prob switch_prob == 0
    double sw_lo, sw_hi;
    int cnt_init_lo, cnt_init_hi;
    int cnt_mid_lo, cnt_mid_hi;
    int cnt_last_lo, cnt_last_hi;
    double all_zero_train_p;
    double init_coll_p;
};

static const double LIMITS[7][6] = {
    {0.1016, 0.1671, 0.2867, 0.1469, 0.2114, 0.2923},
    {0.0939, 0.1593, 0.3042, 0.1360, 0.2232, 0.3433},
    {0.1218, 0.2091, 0.4237, 0.1873, 0.2502, 0.3662},
    {0.1495, 0.2565, 0.5018, 0.2333, 0.2653, 0.4060},
    {0.1218, 0.2030, 0.3937, 0.1847, 0.2291, 0.2970},
    {0.1383, 0.2449, 0.4597, 0.2162, 0.2663, 0.4422},
    {0.1235, 0.2105, 0.3950, 0.1899, 0.2423, 0.3570}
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
    for (int i = 0; i < (int)w.size(); ++i) {
        acc += w[i];
        if (r <= acc) return min_s + i;
    }
    return max_s;
}

struct TruthFam {
    int L, H, N;
    std::array<int, 4> g0t, g0r, g1t, g1r;
    std::vector<int> frag_col;
    std::vector<int> frag_member;
    std::vector<uint8_t> is_exhaust;
    std::vector<uint8_t> is_junc;
    struct PartMeta {
        int begin, count, member;
        bool is_first_in_train;
        double collision;
        std::vector<double> sw;
    };
    std::vector<PartMeta> parts;
};

void generate_regime(const RegimeSpec& sp, const std::string& in_path, std::vector<TruthFam>& truths) {
    std::mt19937_64 rng(sp.seed);
    std::ofstream out(in_path);
    out << sp.n_families << '\n';
    truths.clear();
    truths.reserve(sp.n_families);

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> norm01(0.0, 1.0);
    std::gamma_distribution<double> gam(sp.freq_alpha, 1.0);

    int L = sp.L, H = sp.H, K = L * H, D = 2 * L;
    int m = sp.m;
    int min_span = 2 * m + 2;

    for (int f = 0; f < sp.n_families; ++f) {
        double mean = std::round((sp.mean_lo + (sp.mean_hi - sp.mean_lo) * u01(rng)) * 100.0) / 100.0;
        double sd = std::round((sp.sd_lo + (sp.sd_hi - sp.sd_lo) * u01(rng)) * 100.0) / 100.0;
        double gap = std::round((sp.gap_lo + (sp.gap_hi - sp.gap_lo) * u01(rng)) * 10000.0) / 10000.0;

        // Frequencies per locus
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

        // H paralogous haplotype classes (shared identically across loci before PSVs)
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

        // Shared PSV coordinate(s): at each PSV site, loci get distinct bases (A,C,G,T permuted)
        int n_psv = static_cast<int>(std::floor(sp.psv_rate)) + (u01(rng) < (sp.psv_rate - std::floor(sp.psv_rate)) ? 1 : 0);
        for (int p = 0; p < n_psv; ++p) {
            int pos = static_cast<int>(rng() % base_len);
            char perm[4] = {'A', 'C', 'G', 'T'};
            std::shuffle(perm, perm + 4, rng);
            for (int l = 0; l < L; ++l) {
                for (int h = 0; h < H; ++h) paths[l * H + h][pos] = perm[l];
            }
        }

        // Locus-private haplotype SNPs
        for (int s_idx = 0; s_idx < sp.n_private_hap_snp; ++s_idx) {
            int pos = static_cast<int>(rng() % base_len);
            int l = static_cast<int>(rng() % L);
            char alt = rand_other_base(anc[pos], rng);
            uint64_t mask = rng() % ((1ULL << H) - 1) + 1;
            if (mask == (1ULL << H) - 1) mask = 1ULL << (rng() % H);
            for (int h = 0; h < H; ++h) {
                if (mask & (1ULL << h)) paths[l * H + h][pos] = alt;
            }
        }

        // Optional phased length variants in middle
        if (sp.len_step_loc > 0 || sp.len_step_hap > 0) {
            int ins_pos = base_len / 2;
            std::string insert_pool(160, 'A');
            for (char& c : insert_pool) c = rand_base(rng);
            for (int l = 0; l < L; ++l) {
                for (int h = 0; h < H; ++h) {
                    int extra = l * sp.len_step_loc + (h % 3) * sp.len_step_hap;
                    if (extra > 0 && (int)paths[l * H + h].size() + extra <= 900) {
                        paths[l * H + h].insert(ins_pos, insert_pool.substr(0, extra));
                    }
                }
            }
        }

        TruthFam tf;
        tf.L = L; tf.H = H;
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
            bool is_first;
            bool is_last;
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
        int cur_idx = 0;
        for (const auto& po : pouts) {
            out << po.count << ' ' << po.collision;
            for (double x : po.cap) out << ' ' << x;
            for (double x : po.sw) out << ' ' << x;
            out << '\n';
            TruthFam::PartMeta pm{cur_idx, po.count, po.member, po.is_first, po.collision, po.sw};
            tf.parts.push_back(std::move(pm));
            for (int i = 0; i < po.count; ++i) {
                tf.frag_col.push_back(po.cols[i]);
                tf.frag_member.push_back(po.member);
                tf.is_exhaust.push_back((po.is_last && i == 0) ? 1 : 0);
                tf.is_junc.push_back((!po.is_first && po.collision >= 0.9 && i == 0) ? 1 : 0);
            }
            cur_idx += po.count;
        }

        auto emit_end_noise = [&](std::string& seq, std::string& qual) {
            qual.resize(m);
            for (int i = 0; i < m; ++i) {
                int q = std::clamp(int(std::llround(sp.q_mean + sp.q_sd * norm01(rng))), sp.q_lo, sp.q_hi);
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

            out << tf.frag_member[i] << ' ' << r1 << ' ' << q1 << ' ' << r2 << ' ' << q2 << '\n';
        }
        truths.push_back(std::move(tf));
    }
}

struct Metrics {
    double loc_sum = 0, path_sum = 0, exh_sum = 0, junc_sum = 0, trans_sum = 0, dos_sum = 0;
    long long loc_n = 0, path_n = 0, exh_n = 0, junc_n = 0, trans_n = 0, dos_n = 0;
    long long inv_violations = 0, link_violations = 0, prob_violations = 0;
    double max_inv_err = 0.0, max_link_err = 0.0;
};

bool score_output(const std::string& out_path, const std::vector<TruthFam>& truths, Metrics& M) {
    std::ifstream in(out_path);
    if (!in) return false;
    std::string line;
    for (const auto& tf : truths) {
        int K = tf.L * tf.H;
        std::vector<std::vector<double>> origin(tf.N, std::vector<double>(K));
        std::vector<std::vector<double>> copies(4, std::vector<double>(K));
        for (int i = 0; i < tf.N + 4; ++i) {
            if (!std::getline(in, line)) return false;
            std::istringstream iss(line);
            auto& row = (i < tf.N) ? origin[i] : copies[i - tf.N];
            for (int c = 0; c < K; ++c) {
                if (!(iss >> row[c]) || !std::isfinite(row[c]) || row[c] < 0.0 || row[c] > 1.0) {
                    M.prob_violations++;
                    return false;
                }
            }
            std::string extra;
            if (iss >> extra) { M.prob_violations++; return false; }
            if (i < tf.N) {
                double s = std::accumulate(row.begin(), row.end(), 0.0);
                if (std::abs(s - 1.0) > 1e-6) M.prob_violations++;
            } else {
                for (int l = 0; l < tf.L; ++l) {
                    double s = 0.0;
                    for (int h = 0; h < tf.H; ++h) s += row[l * tf.H + h];
                    if (std::abs(s - 1.0) > 1e-6) M.prob_violations++;
                }
            }
        }
        int qual_pulses[3] = {0, 0, 0};
        std::vector<double> F_sum[3];
        for (int m_id = 0; m_id < 3; ++m_id) F_sum[m_id].assign(K, 0.0);
        for (const auto& pm : tf.parts) {
            bool locked_all = pm.is_first_in_train || pm.collision == 0.0;
            if (locked_all) {
                qual_pulses[pm.member]++;
                for (int c = 0; c < K; ++c) F_sum[pm.member][c] += origin[pm.begin][c];
            }
            for (int i = 0; i + 1 < pm.count; ++i) {
                if (locked_all || pm.sw[i] == 0.0) {
                    for (int c = 0; c < K; ++c) {
                        double d = std::abs(origin[pm.begin + i][c] - origin[pm.begin + i + 1][c]);
                        if (d > M.max_link_err) M.max_link_err = d;
                        if (d > 1e-6) M.link_violations++;
                    }
                }
            }
        }
        int D = 2 * tf.L;
        int pairs[3][2] = {{0, 1}, {2, 3}, {0, 2}};
        for (int m_id = 0; m_id < 3; ++m_id) {
            bool all_q = (qual_pulses[m_id] == D);
            for (int c = 0; c < K; ++c) {
                double Cj = copies[pairs[m_id][0]][c] + copies[pairs[m_id][1]][c];
                double diff = F_sum[m_id][c] - Cj;
                double err = all_q ? std::abs(diff) : std::max(0.0, diff);
                if (err > M.max_inv_err) M.max_inv_err = err;
                if (err > 1e-6) M.inv_violations++;
            }
        }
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
            M.loc_sum += (1.0 - 2.0 * qb + sum_q2);
            M.loc_n++;
            double ploss = -std::log(std::max(1e-6, origin[i][j]));
            M.path_sum += ploss;
            M.path_n++;
            if (tf.is_exhaust[i]) { M.exh_sum += ploss; M.exh_n++; }
            if (tf.is_junc[i]) { M.junc_sum += ploss; M.junc_n++; }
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
                M.trans_sum += sq;
                M.trans_n++;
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
                M.dos_sum += sq;
                M.dos_n++;
            }
        }
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: calib_runner <mapper_bin> <n_fam_per_regime>\n";
        return 1;
    }
    std::string mapper = argv[1];
    int NF = std::stoi(argv[2]);

    std::vector<RegimeSpec> specs = {
        // R0: L=2, H=3, paralogous duplication + capture skew
        // Targets (80%): Loc 0.081, Path 0.134, Exh 0.229, Junc 0.118, Trans 0.169, Dos 0.234
        {0, "R0_paralog_skew", 2, 3, NF, 210001ULL, 320, 52, 180, 220, 16, 26, 0.05, 0.09, 18.0, 4.0, 7, 36,
         1.22, 18, 0, 0, 0, 0.98, 1.0, 0.25, 0.35, 0.25, 0.60, 0.35, 0.10, 0.08, 0.32, 0.48, 2, 4, 2, 3, 1, 1, 0.12, 0.25},
        // R1: L=2, H=4, phased structural length variants (insert-span driven) + allele sharing
        // Targets (80%): Loc 0.075, Path 0.127, Exh 0.243, Junc 0.109, Trans 0.179, Dos 0.275
        {1, "R1_multihap_span", 2, 4, NF, 210002ULL, 320, 52, 180, 220, 12, 18, 0.04, 0.08, 17.5, 4.0, 7, 36,
         0.34, 18, 0, 7, 6, 1.00, 1.0, 0.24, 0.36, 0.25, 0.60, 0.45, 0.05, 0.08, 0.30, 0.48, 2, 3, 2, 3, 1, 1, 0.10, 0.25},
        // R2: L=3, H=3, 3-locus segmental dup + high gap indel (0.14-0.20) + noisy Q
        // Targets (80%): Loc 0.097, Path 0.167, Exh 0.339, Junc 0.150, Trans 0.200, Dos 0.293
        {2, "R2_high_indel_3loc", 3, 3, NF, 210003ULL, 330, 52, 185, 230, 16, 26, 0.14, 0.20, 16.5, 4.0, 6, 34,
         1.22, 22, 0, 4, 0, 0.88, 1.0, 0.20, 0.35, 0.25, 0.65, 0.45, 0.05, 0.08, 0.32, 0.48, 2, 3, 1, 3, 1, 1, 0.10, 0.25},
        // R3: L=3, H=3, extreme homology + high collision cascade + late exhaustion
        // Targets (80%): Loc 0.120, Path 0.205, Exh 0.401, Junc 0.187, Trans 0.212, Dos 0.325
        {3, "R3_homology_cascade", 3, 3, NF, 210004ULL, 305, 52, 180, 225, 18, 30, 0.09, 0.15, 18.0, 4.0, 6, 34,
         1.58, 25, 0, 0, 0, 0.72, 1.05, 0.15, 0.45, 0.35, 0.72, 0.45, 0.05, 0.08, 0.36, 0.49, 2, 3, 1, 3, 1, 1, 0.08, 0.25},
        // R4: L=4, H=2, 4-locus deep-train depletion + paralogous gene conversion
        // Targets (80%): Loc 0.097, Path 0.162, Exh 0.315, Junc 0.148, Trans 0.183, Dos 0.238
        {4, "R4_4loc_depletion", 4, 2, NF, 210005ULL, 290, 50, 170, 210, 15, 24, 0.06, 0.10, 18.8, 4.0, 6, 34,
         1.68, 28, 0, 6, 0, 1.10, 1.1, 0.22, 0.35, 0.25, 0.65, 0.35, 0.10, 0.08, 0.36, 0.49, 2, 3, 1, 2, 1, 1, 0.10, 0.25},
        // R5: L=2, H=5, 5-allele multi-allelic joint stress (high Dosage/Transmission + paralogy + indels + span)
        // Targets (80%): Loc 0.111, Path 0.196, Exh 0.368, Junc 0.173, Trans 0.213, Dos 0.354
        {5, "R5_5hap_joint_stress", 2, 5, NF, 210006ULL, 340, 52, 185, 235, 13, 22, 0.11, 0.17, 17.2, 4.0, 6, 34,
         0.89, 22, 0, 0, 5, 0.72, 1.0, 0.18, 0.42, 0.30, 0.70, 0.50, 0.05, 0.08, 0.32, 0.48, 2, 3, 2, 3, 1, 1, 0.08, 0.25},
    };

    Metrics pooled;
    std::cout << std::fixed << std::setprecision(4);
    for (const auto& sp : specs) {
        std::string in_f = "/tmp/calib_r" + std::to_string(sp.id) + ".in";
        std::string out_f = "/tmp/calib_r" + std::to_string(sp.id) + ".out";
        std::vector<TruthFam> truths;
        auto t0 = std::chrono::steady_clock::now();
        generate_regime(sp, in_f, truths);
        auto t1 = std::chrono::steady_clock::now();
        std::string cmd = mapper + " < " + in_f + " > " + out_f;
        int rc = std::system(cmd.c_str());
        auto t2 = std::chrono::steady_clock::now();
        if (rc != 0) {
            std::cerr << "Mapper failed on R" << sp.id << " rc=" << rc << "\n";
            return 2;
        }
        Metrics M;
        if (!score_output(out_f, truths, M)) {
            std::cerr << "Scoring failed on R" << sp.id << "\n";
            return 3;
        }
        double gen_s = std::chrono::duration<double>(t1 - t0).count();
        double run_s = std::chrono::duration<double>(t2 - t1).count();
        double vals[6] = {
            M.loc_sum / M.loc_n, M.path_sum / M.path_n, M.exh_sum / M.exh_n,
            M.junc_sum / M.junc_n, M.trans_sum / M.trans_n, M.dos_sum / M.dos_n
        };
        std::cout << "R" << sp.id << " (" << sp.name << ") [gen=" << std::setprecision(2) << gen_s
                  << "s run=" << run_s << "s inv=" << M.inv_violations
                  << " lnk=" << M.link_violations << " prb=" << M.prob_violations
                  << " maxInv=" << std::scientific << std::setprecision(2) << M.max_inv_err
                  << std::fixed << std::setprecision(4) << "]\n  val: ";
        for (int k = 0; k < 6; ++k) std::cout << vals[k] << " (" << (1.0 - vals[k] / LIMITS[sp.id][k]) * 100.0 << "%)  ";
        std::cout << "\n" << std::flush;

        pooled.loc_sum += M.loc_sum; pooled.loc_n += M.loc_n;
        pooled.path_sum += M.path_sum; pooled.path_n += M.path_n;
        pooled.exh_sum += M.exh_sum; pooled.exh_n += M.exh_n;
        pooled.junc_sum += M.junc_sum; pooled.junc_n += M.junc_n;
        pooled.trans_sum += M.trans_sum; pooled.trans_n += M.trans_n;
        pooled.dos_sum += M.dos_sum; pooled.dos_n += M.dos_n;
    }
    double pvals[6] = {
        pooled.loc_sum / pooled.loc_n, pooled.path_sum / pooled.path_n, pooled.exh_sum / pooled.exh_n,
        pooled.junc_sum / pooled.junc_n, pooled.trans_sum / pooled.trans_n, pooled.dos_sum / pooled.dos_n
    };
    std::cout << "POOLED:\n  val: ";
    for (int k = 0; k < 6; ++k) std::cout << pvals[k] << " (" << (1.0 - pvals[k] / LIMITS[6][k]) * 100.0 << "%)  ";
    std::cout << "\n";
    return 0;
}
