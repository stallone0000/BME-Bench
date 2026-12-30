#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

static constexpr int CAP = 256;
static constexpr int MAXH = 512;

struct Weight {
    double p, o, e, e2;
    int32_t exp, pad;
};
static_assert(sizeof(Weight) == 40, "Weight size mismatch");

struct Boundary {
    Weight m[CAP], i[CAP], d[CAP], total;
};
static_assert(sizeof(Boundary) == 769 * 40, "Boundary size mismatch");

struct Answer {
    double log10p, mean_open, mean_ext, var_ext;
};
static_assert(sizeof(Answer) == 32, "Answer size mismatch");

struct CacheCopy {
    int32_t src_kind;
    int32_t src_idx;
    int32_t dst_idx;
};
static_assert(sizeof(CacheCopy) == 12, "CacheCopy size mismatch");

struct ExtW {
    double p = 0.0, o = 0.0, e = 0.0, e2 = 0.0;
    int32_t exp = 0;
};

static inline ExtW norm_w(ExtW w) {
    if (w.p == 0.0) {
        return {0.0, 0.0, 0.0, 0.0, 0};
    }
    int s = 0;
    double np = std::frexp(w.p, &s);
    w.p = np;
    w.o = std::ldexp(w.o, -s);
    w.e = std::ldexp(w.e, -s);
    w.e2 = std::ldexp(w.e2, -s);
    w.exp += s;
    return w;
}

static inline ExtW maybe_norm(ExtW w) {
    if (w.p == 0.0) return {0.0, 0.0, 0.0, 0.0, 0};
    if (w.p >= 1e-20 && w.p <= 1e20) return w;
    return norm_w(w);
}

static inline ExtW add_w(const ExtW& a, const ExtW& b) {
    if (a.p == 0.0) return b;
    if (b.p == 0.0) return a;
    if (a.exp == b.exp) {
        return maybe_norm({a.p + b.p, a.o + b.o, a.e + b.e, a.e2 + b.e2, a.exp});
    }
    if (a.exp > b.exp) {
        int d = a.exp - b.exp;
        if (d > 300) return a;
        double sc = std::ldexp(1.0, -d);
        return maybe_norm({a.p + b.p * sc, a.o + b.o * sc, a.e + b.e * sc, a.e2 + b.e2 * sc, a.exp});
    } else {
        int d = b.exp - a.exp;
        if (d > 300) return b;
        double sc = std::ldexp(1.0, -d);
        return maybe_norm({b.p + a.p * sc, b.o + a.o * sc, b.e + a.e * sc, b.e2 + a.e2 * sc, b.exp});
    }
}

static inline ExtW scale_w(const ExtW& a, double c) {
    if (a.p == 0.0 || c == 0.0) return {};
    ExtW res{a.p * c, a.o * c, a.e * c, a.e2 * c, a.exp};
    if (res.p >= 1e-20 && res.p <= 1e20) return res;
    int cs = 0;
    double nc = std::frexp(c, &cs);
    return norm_w({a.p * nc, a.o * nc, a.e * nc, a.e2 * nc, a.exp + cs});
}

static inline ExtW add_open(const ExtW& a) {
    if (a.p == 0.0) return {};
    return {a.p, a.o + a.p, a.e, a.e2, a.exp};
}

static inline ExtW add_ext(const ExtW& a) {
    if (a.p == 0.0) return {};
    return {a.p, a.o, a.e + a.p, a.e2 + 2.0 * a.e + a.p, a.exp};
}

static inline ExtW mul_w(const ExtW& a_in, const ExtW& b_in) {
    if (a_in.p == 0.0 || b_in.p == 0.0) return {};
    ExtW a = norm_w(a_in);
    ExtW b = norm_w(b_in);
    return norm_w({
        a.p * b.p,
        a.o * b.p + a.p * b.o,
        a.e * b.p + a.p * b.e,
        a.e2 * b.p + 2.0 * a.e * b.e + a.p * b.e2,
        a.exp + b.exp
    });
}

struct ReadData {
    std::string seq;
    std::vector<double> q, delta, sigma, eps, alpha, beta;
    int m = 0;
};

static double PH2PR[128];

static void init_ph2pr() {
    for (int i = 0; i < 128; ++i) {
        PH2PR[i] = std::pow(10.0, -0.1 * i);
    }
}

static ReadData make_read(const std::string& seq, const std::string& qs,
                          const std::string& inss, const std::string& dels,
                          const std::string& gaps) {
    ReadData rd;
    rd.seq = seq;
    rd.m = int(seq.size());
    rd.q.resize(rd.m);
    rd.delta.resize(rd.m);
    rd.sigma.resize(rd.m);
    rd.eps.resize(rd.m);
    rd.alpha.resize(rd.m);
    rd.beta.resize(rd.m);
    for (int i = 0; i < rd.m; ++i) {
        rd.q[i] = PH2PR[uint8_t(qs[i] - 33)];
        rd.delta[i] = PH2PR[uint8_t(inss[i] - 33)];
        rd.sigma[i] = PH2PR[uint8_t(dels[i] - 33)];
        rd.eps[i] = PH2PR[uint8_t(gaps[i] - 33)];
        rd.alpha[i] = 1.0 - (rd.delta[i] + rd.sigma[i]);
        rd.beta[i] = 1.0 - rd.eps[i];
    }
    return rd;
}

static inline double emit_prob(const ReadData& rd, int i0, char hch) {
    char rch = rd.seq[i0];
    if (rch == hch || rch == 'N' || hch == 'N') return 1.0 - rd.q[i0];
    return rd.q[i0] / 3.0;
}

struct RefBoundary {
    std::vector<ExtW> m, i, d;
    ExtW total;
};

static RefBoundary compute_left(const ReadData& rd, const std::string& frag) {
    const int m = rd.m;
    const int c = int(frag.size());
    std::vector<ExtW> prevM(m), prevI(m), prevD(m);
    std::vector<ExtW> curM(m), curI(m), curD(m);
    ExtW total{};
    const ExtW ONE{1.0, 0.0, 0.0, 0.0, 0};

    for (int j = 0; j < c; ++j) {
        char hch = frag[j];
        for (int i = 0; i < m; ++i) {
            double em = emit_prob(rd, i, hch);
            if (i == 0) {
                curM[0] = scale_w(ONE, rd.beta[0] * em);
                curI[0] = {};
            } else {
                if (j == 0) {
                    curM[i] = {};
                } else {
                    ExtW fromM = scale_w(prevM[i - 1], rd.alpha[i]);
                    ExtW fromID = scale_w(add_w(prevI[i - 1], prevD[i - 1]), rd.beta[i]);
                    curM[i] = scale_w(add_w(fromM, fromID), em);
                }
                ExtW fromM_i = scale_w(add_open(curM[i - 1]), rd.delta[i]);
                ExtW fromI_i = scale_w(add_ext(curI[i - 1]), rd.eps[i]);
                curI[i] = add_w(fromM_i, fromI_i);
            }
            if (j == 0) {
                curD[i] = {};
            } else {
                ExtW fromM_d = scale_w(add_open(prevM[i]), rd.sigma[i]);
                ExtW fromD_d = scale_w(add_ext(prevD[i]), rd.eps[i]);
                curD[i] = add_w(fromM_d, fromD_d);
            }
        }
        total = add_w(total, add_w(curM[m - 1], curI[m - 1]));
        prevM.swap(curM);
        prevI.swap(curI);
        prevD.swap(curD);
    }

    RefBoundary out;
    out.m.resize(m);
    out.i.resize(m);
    out.d.resize(m);
    for (int i = 0; i < m; ++i) {
        out.m[i] = norm_w(prevM[i]);
        out.i[i] = norm_w(prevI[i]);
        out.d[i] = norm_w(prevD[i]);
    }
    out.total = norm_w(total);
    return out;
}

static RefBoundary compute_right(const ReadData& rd, const std::string& frag) {
    const int m = rd.m;
    const int rlen = int(frag.size());
    std::vector<ExtW> nextM(m), nextI(m), nextD(m);
    std::vector<ExtW> curM(m), curI(m), curD(m);
    ExtW total{};
    const ExtW ONE{1.0, 0.0, 0.0, 0.0, 0};

    for (int k = rlen - 1; k >= 0; --k) {
        char hch_next = (k + 1 < rlen) ? frag[k + 1] : 0;
        for (int i = m - 1; i >= 0; --i) {
            ExtW bm{}, bi{}, bd{};
            if (i == m - 1) {
                bm = ONE;
                bi = ONE;
                bd = {};
            } else {
                bm = add_w(bm, scale_w(add_open(curI[i + 1]), rd.delta[i + 1]));
                bi = add_w(bi, scale_w(add_ext(curI[i + 1]), rd.eps[i + 1]));
                if (k + 1 < rlen) {
                    double em_next = emit_prob(rd, i + 1, hch_next);
                    ExtW toM_a = scale_w(nextM[i + 1], rd.alpha[i + 1] * em_next);
                    ExtW toM_b = scale_w(nextM[i + 1], rd.beta[i + 1] * em_next);
                    ExtW toD_m = scale_w(add_open(nextD[i]), rd.sigma[i]);
                    ExtW toD_d = scale_w(add_ext(nextD[i]), rd.eps[i]);
                    bm = add_w(bm, add_w(toM_a, toD_m));
                    bi = add_w(bi, toM_b);
                    bd = add_w(bd, add_w(toM_b, toD_d));
                }
            }
            curM[i] = bm;
            curI[i] = bi;
            curD[i] = bd;
        }
        double em0 = emit_prob(rd, 0, frag[k]);
        total = add_w(total, scale_w(curM[0], rd.beta[0] * em0));
        nextM.swap(curM);
        nextI.swap(curI);
        nextD.swap(curD);
    }

    RefBoundary out;
    out.m.resize(m);
    out.i.resize(m);
    out.d.resize(m);
    char hch0 = frag[0];
    for (int i = 0; i < m; ++i) {
        if (i + 1 < m) {
            double em1 = emit_prob(rd, i + 1, hch0);
            ExtW toM_a = scale_w(nextM[i + 1], rd.alpha[i + 1] * em1);
            ExtW toM_b = scale_w(nextM[i + 1], rd.beta[i + 1] * em1);
            ExtW toD_m = scale_w(add_open(nextD[i]), rd.sigma[i]);
            ExtW toD_d = scale_w(add_ext(nextD[i]), rd.eps[i]);
            out.m[i] = norm_w(add_w(toM_a, toD_m));
            out.i[i] = norm_w(toM_b);
            out.d[i] = norm_w(add_w(toM_b, toD_d));
        } else {
            out.m[i] = {};
            out.i[i] = {};
            out.d[i] = {};
        }
    }
    out.total = norm_w(total);
    return out;
}

static Answer to_answer(const ExtW& tot, int n) {
    Answer ans{};
    ExtW w = norm_w(tot);
    ans.log10p = std::log10(w.p) + double(w.exp) * std::log10(2.0) - std::log10(double(n));
    ans.mean_open = w.o / w.p;
    ans.mean_ext = w.e / w.p;
    double v = w.e2 / w.p - ans.mean_ext * ans.mean_ext;
    ans.var_ext = (v < 0.0) ? 0.0 : v;
    return ans;
}

static ExtW combine_ref(const RefBoundary& lb, const RefBoundary& rb, int m) {
    ExtW tot = add_w(lb.total, rb.total);
    for (int i = 0; i < m; ++i) {
        tot = add_w(tot, mul_w(lb.m[i], rb.m[i]));
        tot = add_w(tot, mul_w(lb.i[i], rb.i[i]));
        tot = add_w(tot, mul_w(lb.d[i], rb.d[i]));
    }
    return norm_w(tot);
}

static bool check_weight(const Weight& x, const ExtW& y_raw, std::string& err) {
    if (!std::isfinite(x.p) || !std::isfinite(x.o) || !std::isfinite(x.e) || !std::isfinite(x.e2)) {
        err = "non-finite mantissa";
        return false;
    }
    if (x.p < 0.0 || x.o < 0.0 || x.e < 0.0 || x.e2 < 0.0) {
        err = "negative mantissa";
        return false;
    }
    if (std::abs(x.exp) > 100000) {
        err = "exp out of range";
        return false;
    }
    ExtW y = norm_w(y_raw);
    if (y.p == 0.0) {
        if (x.p != 0.0 || x.o != 0.0 || x.e != 0.0 || x.e2 != 0.0) {
            err = "expected empty weight";
            return false;
        }
        return true;
    }
    if (x.p <= 0.0) {
        err = "expected positive p";
        return false;
    }
    int sx = 0;
    double nxp = std::frexp(x.p, &sx);
    int nx_exp = x.exp + sx;
    if (std::abs(nx_exp - y.exp) > 1) {
        std::ostringstream oss;
        oss << "exp mismatch got=" << nx_exp << " ref=" << y.exp;
        err = oss.str();
        return false;
    }
    double nxo = std::ldexp(x.o, -sx);
    double nxe = std::ldexp(x.e, -sx);
    double nxe2 = std::ldexp(x.e2, -sx);
    int shift = nx_exp - y.exp; // in {-1, 0, 1}
    double xp = std::ldexp(nxp, shift);
    double xo = std::ldexp(nxo, shift);
    double xe = std::ldexp(nxe, shift);
    double xe2 = std::ldexp(nxe2, shift);
    if (!std::isfinite(xp) || !std::isfinite(xo) || !std::isfinite(xe) || !std::isfinite(xe2)) {
        err = "non-finite aligned weight";
        return false;
    }
    if (std::abs(xp - y.p) > 1e-7 * y.p) {
        std::ostringstream oss;
        oss << "p rel err=" << std::abs(xp - y.p) / y.p;
        err = oss.str();
        return false;
    }
    if (std::abs(xo - y.o) > 1e-250 + 1e-7 * y.o) {
        std::ostringstream oss;
        oss << "o err=" << std::abs(xo - y.o) << " ref=" << y.o;
        err = oss.str();
        return false;
    }
    if (std::abs(xe - y.e) > 1e-250 + 1e-7 * y.e) {
        std::ostringstream oss;
        oss << "e err=" << std::abs(xe - y.e) << " ref=" << y.e;
        err = oss.str();
        return false;
    }
    if (std::abs(xe2 - y.e2) > 1e-250 + 1e-7 * y.e2) {
        std::ostringstream oss;
        oss << "e2 err=" << std::abs(xe2 - y.e2) << " ref=" << y.e2;
        err = oss.str();
        return false;
    }
    return true;
}

static bool check_answer(const Answer& got, const Answer& ref, std::string& err) {
    if (!std::isfinite(got.log10p) || !std::isfinite(got.mean_open) ||
        !std::isfinite(got.mean_ext) || !std::isfinite(got.var_ext)) {
        err = "non-finite answer";
        return false;
    }
    if (got.mean_open < 0.0 || got.mean_ext < 0.0 || got.var_ext < 0.0) {
        err = "negative answer moment";
        return false;
    }
    if (std::abs(got.log10p - ref.log10p) > 1e-7) {
        std::ostringstream oss;
        oss << "log10p diff=" << std::abs(got.log10p - ref.log10p);
        err = oss.str();
        return false;
    }
    if (std::abs(got.mean_open - ref.mean_open) > 1e-7) {
        std::ostringstream oss;
        oss << "mean_open diff=" << std::abs(got.mean_open - ref.mean_open);
        err = oss.str();
        return false;
    }
    if (std::abs(got.mean_ext - ref.mean_ext) > 1e-7) {
        std::ostringstream oss;
        oss << "mean_ext diff=" << std::abs(got.mean_ext - ref.mean_ext);
        err = oss.str();
        return false;
    }
    if (std::abs(got.var_ext - ref.var_ext) > 1e-6) {
        std::ostringstream oss;
        oss << "var_ext diff=" << std::abs(got.var_ext - ref.var_ext);
        err = oss.str();
        return false;
    }
    return true;
}

static int run_self_test() {
    std::mt19937_64 rng(20261230ULL);
    const char* alpha = "ACGTN";
    std::vector<int> ms = {1, 2, 3, 4, 7, 16, 127, 128, 129, 132, 255, 256};
    int checked = 0;
    int min_exp = 0;
    double max_var = 0.0;

    for (int m : ms) {
        for (int trial = 0; trial < 3; ++trial) {
            std::string rseq(m, 'A'), rq(m, 'I'), rins(m, '?'), rdel(m, '?'), rgap(m, '+');
            for (int i = 0; i < m; ++i) {
                rseq[i] = alpha[rng() % 5];
                int qv = (trial == 2) ? 42 : int(4 + rng() % 39);
                int iv = (trial == 2) ? 44 : int(5 + rng() % 40);
                int dv = (trial == 2) ? 44 : int(5 + rng() % 40);
                int gv = (trial == 1) ? int(1 + rng() % 5) : int(1 + rng() % 16);
                rq[i] = char(33 + qv);
                rins[i] = char(33 + iv);
                rdel[i] = char(33 + dv);
                rgap[i] = char(33 + gv);
            }
            ReadData rd = make_read(rseq, rq, rins, rdel, rgap);
            int n = (m == 1) ? 2 : std::min(512, std::max(2, m + int(rng() % 20) - 5));
            std::string hap(n, 'A');
            for (int j = 0; j < n; ++j) {
                if (trial == 2) {
                    hap[j] = (rseq[j % m] == 'A') ? 'C' : 'A';
                } else {
                    hap[j] = alpha[rng() % 5];
                }
            }
            RefBoundary full = compute_left(rd, hap);
            Answer full_ans = to_answer(full.total, n);
            min_exp = std::min(min_exp, full.total.exp);
            max_var = std::max(max_var, full_ans.var_ext);

            std::vector<int> cuts = {1, n - 1, n / 2};
            if (n > 4) cuts.push_back(n / 3);
            if (n > 6) cuts.push_back((2 * n) / 3);
            for (int c : cuts) {
                if (c < 1 || c >= n) continue;
                RefBoundary lb = compute_left(rd, hap.substr(0, c));
                RefBoundary rb = compute_right(rd, hap.substr(c));
                ExtW comb = combine_ref(lb, rb, m);
                Answer comb_ans = to_answer(comb, n);
                std::string err;
                if (!check_answer(comb_ans, full_ans, err)) {
                    std::cerr << "SELF-TEST FAIL m=" << m << " n=" << n << " c=" << c
                              << " trial=" << trial << " err=" << err << "\n";
                    return 1;
                }
                ++checked;
            }
        }
    }
    std::cout << "SELF-TEST OK: checked=" << checked
              << " min_exp=" << min_exp
              << " max_var_ext=" << std::fixed << std::setprecision(4) << max_var << "\n";
    return 0;
}

struct StreamMetrics {
    int64_t N = 0;
    int64_t F = 0;
    int64_t G = 0;
    int64_t U_miss = 0;
    int64_t V = 0;
    int64_t S_tot = 0;
    int64_t W_tot = 0;
    int64_t C_tot = 0;
    int64_t checked_boundaries = 0;
    int64_t checked_answers = 0;
    int32_t min_exp_seen = 0;
    double max_var_ext_seen = 0.0;
    double max_ans_err[4] = {0.0, 0.0, 0.0, 0.0};
};

struct FragKey {
    bool right;
    std::string seq;
    bool operator<(const FragKey& o) const {
        return std::tie(right, seq) < std::tie(o.right, o.seq);
    }
    bool operator==(const FragKey& o) const {
        return right == o.right && seq == o.seq;
    }
};

static int64_t warp_idle_bases(const std::vector<int>& lens) {
    std::vector<int> sorted = lens;
    std::stable_sort(sorted.begin(), sorted.end(), std::greater<int>());
    int64_t idle = 0;
    for (size_t i = 0; i < sorted.size(); i += 4) {
        int mx = sorted[i];
        size_t end = std::min(sorted.size(), i + 4);
        for (size_t j = i; j < end; ++j) {
            idle += (mx - sorted[j]);
        }
    }
    return idle;
}

static int verify_binary(const std::string& in_path, const std::string& bin_path,
                         const std::string& out_json_path, bool dump_plans) {
    std::ifstream in(in_path);
    if (!in) {
        std::cerr << "Cannot open input: " << in_path << "\n";
        return 2;
    }
    std::ifstream bin(bin_path, std::ios::binary);
    if (!bin) {
        std::cerr << "Cannot open binary: " << bin_path << "\n";
        return 2;
    }

    auto read_exact = [&](void* dst, size_t nbytes, const char* what) -> bool {
        if (nbytes == 0) return true;
        bin.read(reinterpret_cast<char*>(dst), nbytes);
        if (!bin || size_t(bin.gcount()) != nbytes) {
            std::cerr << "Truncated binary while reading " << what << "\n";
            return false;
        }
        return true;
    };

    std::vector<StreamMetrics> stream_metrics;
    // Optional plan dump for causality/determinism check: stream -> epoch -> {cuts, retain_keys}
    std::vector<std::vector<std::pair<std::vector<int32_t>, std::vector<FragKey>>>> plans;

    int stream_idx = 0;
    int R = 0, E = 0, K_cap = 0;
    while (in >> R >> E >> K_cap) {
        StreamMetrics sm;
        std::vector<ReadData> reads(R);
        int64_t T_s = 0;
        for (int r = 0; r < R; ++r) {
            std::string seq, qs, inss, dels, gaps;
            if (!(in >> seq >> qs >> inss >> dels >> gaps)) {
                std::cerr << "Malformed input read\n";
                return 2;
            }
            reads[r] = make_read(seq, qs, inss, dels, gaps);
            T_s += reads[r].m;
        }

        // Per-stream memoization of exact unsplit complete answers per unique haplotype string
        std::unordered_map<std::string, std::vector<std::pair<Answer, int32_t>>> full_cache;

        std::vector<FragKey> resident;
        std::map<FragKey, int> res_map;
        std::vector<std::pair<std::vector<int32_t>, std::vector<FragKey>>> stream_plans;

        for (int ep = 0; ep < E; ++ep) {
            int H = 0;
            if (!(in >> H)) {
                std::cerr << "Malformed input epoch\n";
                return 2;
            }
            std::vector<std::string> haps(H);
            for (int i = 0; i < H; ++i) in >> haps[i];

            std::vector<int32_t> cuts(H);
            if (!read_exact(cuts.data(), size_t(H) * sizeof(int32_t), "cuts")) return 1;

            std::vector<std::string> miss_left, miss_right;
            std::map<std::string, int> ml_map, mr_map;
            for (int i = 0; i < H; ++i) {
                int n = int(haps[i].size());
                int c = cuts[i];
                if (c < 1 || c >= n) {
                    std::cerr << "Invalid cut s=" << stream_idx << " ep=" << ep
                              << " i=" << i << " c=" << c << " n=" << n << "\n";
                    return 1;
                }
                sm.N += T_s * int64_t(n);
                sm.S_tot += T_s * int64_t(std::abs(2 * c - n));

                std::string ls = haps[i].substr(0, c);
                std::string rs = haps[i].substr(c);
                if (res_map.find({false, ls}) == res_map.end()) {
                    if (ml_map.emplace(ls, int(miss_left.size())).second) {
                        miss_left.push_back(ls);
                    }
                }
                if (res_map.find({true, rs}) == res_map.end()) {
                    if (mr_map.emplace(rs, int(miss_right.size())).second) {
                        miss_right.push_back(rs);
                    }
                }
            }

            const int f = int(miss_left.size());
            const int b = int(miss_right.size());
            std::vector<int> l_lens, r_lens;
            l_lens.reserve(f);
            r_lens.reserve(b);
            for (const auto& s : miss_left) {
                sm.F += T_s * int64_t(s.size());
                l_lens.push_back(int(s.size()));
            }
            for (const auto& s : miss_right) {
                sm.G += T_s * int64_t(s.size());
                r_lens.push_back(int(s.size()));
            }
            sm.U_miss += int64_t(R) * int64_t(f + b);
            sm.V += int64_t(R) * int64_t(H);
            sm.W_tot += T_s * (warp_idle_bases(l_lens) + warp_idle_bases(r_lens));

            std::vector<Boundary> left_b(size_t(R) * f);
            std::vector<Boundary> right_b(size_t(R) * b);
            std::vector<Answer> answers(size_t(R) * H);

            if (!read_exact(left_b.data(), left_b.size() * sizeof(Boundary), "left_b")) return 1;
            if (!read_exact(right_b.data(), right_b.size() * sizeof(Boundary), "right_b")) return 1;
            if (!read_exact(answers.data(), answers.size() * sizeof(Answer), "answers")) return 1;

            int32_t ret_n = 0;
            if (!read_exact(&ret_n, sizeof(int32_t), "ret_n")) return 1;
            if (ret_n < 0 || ret_n > K_cap) {
                std::cerr << "Invalid retain count s=" << stream_idx << " ep=" << ep
                          << " ret_n=" << ret_n << " cap=" << K_cap << "\n";
                return 1;
            }
            std::vector<CacheCopy> ops(ret_n);
            if (!read_exact(ops.data(), size_t(ret_n) * sizeof(CacheCopy), "ops")) return 1;

            std::vector<FragKey> next_res;
            next_res.reserve(ret_n);
            std::map<FragKey, int> next_map;
            int64_t admit_cnt = 0;
            for (int j = 0; j < ret_n; ++j) {
                const auto& op = ops[j];
                if (op.dst_idx != j) {
                    std::cerr << "Bad CacheCopy dst_idx=" << op.dst_idx << " expected=" << j << "\n";
                    return 1;
                }
                FragKey fk;
                if (op.src_kind == 0) {
                    if (op.src_idx < 0 || op.src_idx >= int(resident.size())) {
                        std::cerr << "Bad CacheCopy prev src_idx=" << op.src_idx << "\n";
                        return 1;
                    }
                    fk = resident[op.src_idx];
                } else if (op.src_kind == 1) {
                    if (op.src_idx < 0 || op.src_idx >= f) {
                        std::cerr << "Bad CacheCopy left src_idx=" << op.src_idx << "\n";
                        return 1;
                    }
                    fk = {false, miss_left[op.src_idx]};
                    ++admit_cnt;
                } else if (op.src_kind == 2) {
                    if (op.src_idx < 0 || op.src_idx >= b) {
                        std::cerr << "Bad CacheCopy right src_idx=" << op.src_idx << "\n";
                        return 1;
                    }
                    fk = {true, miss_right[op.src_idx]};
                    ++admit_cnt;
                } else {
                    std::cerr << "Bad CacheCopy src_kind=" << op.src_kind << "\n";
                    return 1;
                }
                if (!next_map.emplace(fk, j).second) {
                    std::cerr << "Duplicate retained key s=" << stream_idx << " ep=" << ep << "\n";
                    return 1;
                }
                next_res.push_back(std::move(fk));
            }
            sm.C_tot += int64_t(R) * admit_cnt;

            if (dump_plans) {
                stream_plans.emplace_back(cuts, next_res);
            }

            // Parallel verification of every miss left & right boundary
            std::atomic<bool> failed{false};
            std::string first_err;
            std::mutex err_mu;

            #pragma omp parallel for schedule(dynamic)
            for (int job = 0; job < R * (f + b); ++job) {
                if (failed.load(std::memory_order_relaxed)) continue;
                int r = job / (f + b);
                int idx = job % (f + b);
                const auto& rd = reads[r];
                std::string err;
                if (idx < f) {
                    RefBoundary ref = compute_left(rd, miss_left[idx]);
                    const Boundary& got = left_b[size_t(r) * f + idx];
                    for (int row = 0; row < rd.m; ++row) {
                        if (!check_weight(got.m[row], ref.m[row], err) ||
                            !check_weight(got.i[row], ref.i[row], err) ||
                            !check_weight(got.d[row], ref.d[row], err)) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            if (!failed.exchange(true)) {
                                std::ostringstream oss;
                                oss << "Left boundary mismatch s=" << stream_idx << " ep=" << ep
                                    << " r=" << r << " fi=" << idx << " row=" << row << " err=" << err;
                                first_err = oss.str();
                            }
                            break;
                        }
                    }
                    if (!failed.load(std::memory_order_relaxed) && !check_weight(got.total, ref.total, err)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (!failed.exchange(true)) {
                            std::ostringstream oss;
                            oss << "Left total mismatch s=" << stream_idx << " ep=" << ep
                                << " r=" << r << " fi=" << idx << " err=" << err;
                            first_err = oss.str();
                        }
                    }
                } else {
                    int bi = idx - f;
                    RefBoundary ref = compute_right(rd, miss_right[bi]);
                    const Boundary& got = right_b[size_t(r) * b + bi];
                    for (int row = 0; row < rd.m; ++row) {
                        if (!check_weight(got.m[row], ref.m[row], err) ||
                            !check_weight(got.i[row], ref.i[row], err) ||
                            !check_weight(got.d[row], ref.d[row], err)) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            if (!failed.exchange(true)) {
                                std::ostringstream oss;
                                oss << "Right boundary mismatch s=" << stream_idx << " ep=" << ep
                                    << " r=" << r << " bi=" << bi << " row=" << row << " err=" << err;
                                first_err = oss.str();
                            }
                            break;
                        }
                    }
                    if (!failed.load(std::memory_order_relaxed) && !check_weight(got.total, ref.total, err)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (!failed.exchange(true)) {
                            std::ostringstream oss;
                            oss << "Right total mismatch s=" << stream_idx << " ep=" << ep
                                << " r=" << r << " bi=" << bi << " err=" << err;
                            first_err = oss.str();
                        }
                    }
                }
            }
            if (failed.load()) {
                std::cerr << first_err << "\n";
                return 1;
            }
            sm.checked_boundaries += int64_t(R) * int64_t(f + b);

            // Find newly-seen unique haplotypes in this epoch and compute their exact unsplit reference in parallel
            std::vector<std::string> uncached_haps;
            {
                std::set<std::string> ep_uniq(haps.begin(), haps.end());
                for (const auto& hs : ep_uniq) {
                    if (full_cache.find(hs) == full_cache.end()) {
                        uncached_haps.push_back(hs);
                    }
                }
            }
            std::vector<std::vector<std::pair<Answer, int32_t>>> computed(uncached_haps.size(),
                                                                          std::vector<std::pair<Answer, int32_t>>(R));
            #pragma omp parallel for schedule(dynamic)
            for (int uj = 0; uj < int(uncached_haps.size()) * R; ++uj) {
                int u = uj / R;
                int r = uj % R;
                const auto& hs = uncached_haps[u];
                RefBoundary full = compute_left(reads[r], hs);
                computed[u][r] = {to_answer(full.total, int(hs.size())), full.total.exp};
            }
            for (size_t u = 0; u < uncached_haps.size(); ++u) {
                full_cache.emplace(uncached_haps[u], std::move(computed[u]));
            }

            // Check EVERY (read, haplotype) answer in this epoch (including duplicates and cache hits)
            for (int i = 0; i < H; ++i) {
                const auto& ref_vec = full_cache.at(haps[i]);
                for (int r = 0; r < R; ++r) {
                    const Answer& ref_ans = ref_vec[r].first;
                    sm.min_exp_seen = std::min(sm.min_exp_seen, ref_vec[r].second);
                    sm.max_var_ext_seen = std::max(sm.max_var_ext_seen, ref_ans.var_ext);
                    const Answer& got = answers[size_t(r) * H + i];
                    std::string err;
                    if (!check_answer(got, ref_ans, err)) {
                        std::cerr << "Answer mismatch s=" << stream_idx << " ep=" << ep
                                  << " r=" << r << " h=" << i << " err=" << err
                                  << " got=(" << got.log10p << "," << got.mean_open << ","
                                  << got.mean_ext << "," << got.var_ext << ")"
                                  << " ref=(" << ref_ans.log10p << "," << ref_ans.mean_open << ","
                                  << ref_ans.mean_ext << "," << ref_ans.var_ext << ")\n";
                        return 1;
                    }
                    sm.max_ans_err[0] = std::max(sm.max_ans_err[0], std::abs(got.log10p - ref_ans.log10p));
                    sm.max_ans_err[1] = std::max(sm.max_ans_err[1], std::abs(got.mean_open - ref_ans.mean_open));
                    sm.max_ans_err[2] = std::max(sm.max_ans_err[2], std::abs(got.mean_ext - ref_ans.mean_ext));
                    sm.max_ans_err[3] = std::max(sm.max_ans_err[3], std::abs(got.var_ext - ref_ans.var_ext));
                    ++sm.checked_answers;
                }
            }

            resident.swap(next_res);
            res_map.swap(next_map);
        }

        if (dump_plans) plans.push_back(std::move(stream_plans));
        stream_metrics.push_back(sm);
        ++stream_idx;
    }

    char extra = 0;
    if (bin.read(&extra, 1)) {
        std::cerr << "Trailing bytes in binary output\n";
        return 1;
    }

    std::ofstream out(out_json_path);
    out << "{\n  \"streams\": [\n";
    for (size_t i = 0; i < stream_metrics.size(); ++i) {
        const auto& s = stream_metrics[i];
        out << "    {\"stream\": " << i
            << ", \"N\": " << s.N
            << ", \"F\": " << s.F
            << ", \"G\": " << s.G
            << ", \"U_miss\": " << s.U_miss
            << ", \"V\": " << s.V
            << ", \"S_tot\": " << s.S_tot
            << ", \"W_tot\": " << s.W_tot
            << ", \"C_tot\": " << s.C_tot
            << ", \"checked_boundaries\": " << s.checked_boundaries
            << ", \"checked_answers\": " << s.checked_answers
            << ", \"min_exp_seen\": " << s.min_exp_seen
            << ", \"max_var_ext_seen\": " << std::setprecision(12) << s.max_var_ext_seen
            << ", \"max_ans_err\": [" << s.max_ans_err[0] << ", " << s.max_ans_err[1]
            << ", " << s.max_ans_err[2] << ", " << s.max_ans_err[3] << "]";
        if (dump_plans) {
            out << ", \"plan_epochs\": [";
            for (size_t ep = 0; ep < plans[i].size(); ++ep) {
                out << "{\"cuts\": [";
                const auto& cv = plans[i][ep].first;
                for (size_t j = 0; j < cv.size(); ++j) {
                    out << cv[j] << (j + 1 < cv.size() ? "," : "");
                }
                out << "], \"retain\": [";
                const auto& rv = plans[i][ep].second;
                for (size_t j = 0; j < rv.size(); ++j) {
                    out << "\"" << (rv[j].right ? "R:" : "L:") << rv[j].seq << "\""
                        << (j + 1 < rv.size() ? "," : "");
                }
                out << "]}" << (ep + 1 < plans[i].size() ? "," : "");
            }
            out << "]";
        }
        out << "}" << (i + 1 < stream_metrics.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
    return 0;
}

int main(int argc, char** argv) {
    init_ph2pr();
    if (argc == 2 && std::string(argv[1]) == "--self-test") {
        return run_self_test();
    }
    if (argc == 4) {
        return verify_binary(argv[1], argv[2], argv[3], false);
    }
    if (argc == 5 && std::string(argv[1]) == "--dump-plans") {
        return verify_binary(argv[2], argv[3], argv[4], true);
    }
    std::cerr << "Usage: ref_cpu --self-test | ref_cpu [--dump-plans] INPUT BIN OUT_JSON\n";
    return 2;
}
