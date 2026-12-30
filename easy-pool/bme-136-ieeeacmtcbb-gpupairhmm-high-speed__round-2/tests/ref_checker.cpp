#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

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

struct FragmentKey {
    bool right;
    std::string seq;
    bool operator<(const FragmentKey& o) const {
        return std::tie(right, seq) < std::tie(o.right, o.seq);
    }
    bool operator==(const FragmentKey& o) const {
        return right == o.right && seq == o.seq;
    }
};

struct ReadData {
    int m = 0;
    std::vector<uint8_t> seq;
    std::vector<double> alpha, beta, delta, sigma, eps;
    std::array<std::vector<double>, 5> emit; // [base 0..4][i 0..m-1]
};

struct StreamData {
    int R = 0, E = 0, K_cap = 0;
    std::vector<ReadData> reads;
    std::vector<std::vector<std::string>> epochs;
};

static double PH2PR[128];
static double POW2_NEG[320];

static void init_tables() {
    for (int i = 0; i < 128; ++i) PH2PR[i] = std::pow(10.0, -0.1 * i);
    for (int i = 0; i < 320; ++i) POW2_NEG[i] = std::ldexp(1.0, -i);
}

static inline uint8_t encode_base(char c) {
    if (c == 'A') return 0;
    if (c == 'C') return 1;
    if (c == 'G') return 2;
    if (c == 'T') return 3;
    return 4;
}

static ReadData make_read(const std::string& seq, const std::string& q,
                          const std::string& ins, const std::string& del,
                          const std::string& gap) {
    ReadData rd;
    rd.m = int(seq.size());
    rd.seq.resize(rd.m);
    rd.alpha.resize(rd.m);
    rd.beta.resize(rd.m);
    rd.delta.resize(rd.m);
    rd.sigma.resize(rd.m);
    rd.eps.resize(rd.m);
    for (int b = 0; b < 5; ++b) rd.emit[b].resize(rd.m);
    for (int i = 0; i < rd.m; ++i) {
        uint8_t lb = encode_base(seq[i]);
        rd.seq[i] = lb;
        double pq = PH2PR[uint8_t(q[i] - 33)];
        double pd = PH2PR[uint8_t(ins[i] - 33)];
        double ps = PH2PR[uint8_t(del[i] - 33)];
        double pe = PH2PR[uint8_t(gap[i] - 33)];
        rd.delta[i] = pd;
        rd.sigma[i] = ps;
        rd.alpha[i] = 1.0 - (pd + ps);
        rd.eps[i] = pe;
        rd.beta[i] = 1.0 - pe;
        rd.emit[4][i] = 1.0 - pq;
        for (int b = 0; b < 4; ++b) {
            rd.emit[b][i] = (lb == 4 || lb == b) ? (1.0 - pq) : (pq / 3.0);
        }
    }
    return rd;
}

static constexpr Weight W_ZERO{0.0, 0.0, 0.0, 0.0, 0, 0};
static constexpr Weight W_ONE{1.0, 0.0, 0.0, 0.0, 0, 0};

static inline Weight w_norm(Weight w) {
    if (w.p == 0.0) return W_ZERO;
    int sh = 0;
    double mp = std::frexp(w.p, &sh);
    double sc = std::ldexp(1.0, -sh);
    return {mp, w.o * sc, w.e * sc, w.e2 * sc, w.exp + sh, 0};
}

static inline Weight w_add(Weight a, Weight b) {
    if (a.p == 0.0) return b;
    if (b.p == 0.0) return a;
    Weight na = w_norm(a), nb = w_norm(b);
    if (na.exp < nb.exp) std::swap(na, nb);
    int de = na.exp - nb.exp;
    if (de >= 260) return na;
    double sc = POW2_NEG[de];
    return w_norm({na.p + nb.p * sc, na.o + nb.o * sc, na.e + nb.e * sc, na.e2 + nb.e2 * sc, na.exp, 0});
}

static inline Weight w_scale(Weight w, double c) {
    if (w.p == 0.0 || c == 0.0) return W_ZERO;
    return w_norm({w.p * c, w.o * c, w.e * c, w.e2 * c, w.exp, 0});
}

static inline Weight w_open1(Weight w, double c) {
    if (w.p == 0.0 || c == 0.0) return W_ZERO;
    return w_norm({w.p * c, (w.o + w.p) * c, w.e * c, w.e2 * c, w.exp, 0});
}

static inline Weight w_ext1(Weight w, double c) {
    if (w.p == 0.0 || c == 0.0) return W_ZERO;
    return w_norm({w.p * c, w.o * c, (w.e + w.p) * c, (w.e2 + 2.0 * w.e + w.p) * c, w.exp, 0});
}

static inline Weight w_mul(Weight a, Weight b) {
    if (a.p == 0.0 || b.p == 0.0) return W_ZERO;
    Weight na = w_norm(a);
    Weight nb = w_norm(b);
    return w_norm({
        na.p * nb.p,
        na.o * nb.p + na.p * nb.o,
        na.e * nb.p + na.p * nb.e,
        na.e2 * nb.p + 2.0 * na.e * nb.e + na.p * nb.e2,
        na.exp + nb.exp,
        0
    });
}

// Fast block-exponent (16 rows/block) forward left boundary (no heap allocs, pure FMA inner loop)
static constexpr int BLK = 16;

static inline double safe_ldexp_diff(int diff) {
    if (diff < -1000) return 0.0;
    return std::ldexp(1.0, diff);
}

static Boundary ref_left_boundary(const ReadData& rd, const std::string& frag,
                                  const Boundary* seed = nullptr) {
    const int m = rd.m;
    const int L = int(frag.size());
    const int nblk = (m + BLK - 1) / BLK;

    double Mp[CAP], Mo[CAP], Me[CAP], Me2[CAP];
    double Ip[CAP], Io[CAP], Ie[CAP], Ie2[CAP];
    double Dp[CAP], Do[CAP], De[CAP], De2[CAP];
    double nMp[CAP], nMo[CAP], nMe[CAP], nMe2[CAP];
    double nIp[CAP], nIo[CAP], nIe[CAP], nIe2[CAP];
    double nDp[CAP], nDo[CAP], nDe[CAP], nDe2[CAP];
    int be[CAP / BLK];
    bool bzero[CAP / BLK];

    Weight total = W_ZERO;
    if (!seed) {
        std::memset(Mp, 0, sizeof(double) * m);
        std::memset(Mo, 0, sizeof(double) * m);
        std::memset(Me, 0, sizeof(double) * m);
        std::memset(Me2, 0, sizeof(double) * m);
        std::memset(Ip, 0, sizeof(double) * m);
        std::memset(Io, 0, sizeof(double) * m);
        std::memset(Ie, 0, sizeof(double) * m);
        std::memset(Ie2, 0, sizeof(double) * m);
        std::memset(Dp, 0, sizeof(double) * m);
        std::memset(Do, 0, sizeof(double) * m);
        std::memset(De, 0, sizeof(double) * m);
        std::memset(De2, 0, sizeof(double) * m);
        for (int b = 0; b < nblk; ++b) {
            be[b] = 0;
            bzero[b] = true;
        }
    } else {
        total = w_norm(seed->total);
        for (int b = 0; b < nblk; ++b) {
            int lo = b * BLK, hi = std::min(m, lo + BLK);
            int mx_e = std::numeric_limits<int>::min();
            bool any = false;
            for (int i = lo; i < hi; ++i) {
                for (const Weight& w : {seed->m[i], seed->i[i], seed->d[i]}) {
                    if (w.p > 0.0) {
                        Weight wn = w_norm(w);
                        if (!any || wn.exp > mx_e) mx_e = wn.exp;
                        any = true;
                    }
                }
            }
            if (!any) {
                be[b] = 0;
                bzero[b] = true;
                for (int i = lo; i < hi; ++i) {
                    Mp[i]=Mo[i]=Me[i]=Me2[i]=0.0;
                    Ip[i]=Io[i]=Ie[i]=Ie2[i]=0.0;
                    Dp[i]=Do[i]=De[i]=De2[i]=0.0;
                }
            } else {
                be[b] = mx_e;
                bzero[b] = false;
                auto load_w = [&](const Weight& w, double& p, double& o, double& e, double& e2) {
                    if (w.p == 0.0) { p = o = e = e2 = 0.0; return; }
                    Weight wn = w_norm(w);
                    double sc = safe_ldexp_diff(wn.exp - mx_e);
                    p = wn.p * sc; o = wn.o * sc; e = wn.e * sc; e2 = wn.e2 * sc;
                };
                for (int i = lo; i < hi; ++i) {
                    load_w(seed->m[i], Mp[i], Mo[i], Me[i], Me2[i]);
                    load_w(seed->i[i], Ip[i], Io[i], Ie[i], Ie2[i]);
                    load_w(seed->d[i], Dp[i], Do[i], De[i], De2[i]);
                }
            }
        }
    }

    const double* alpha = rd.alpha.data();
    const double* beta = rd.beta.data();
    const double* delta = rd.delta.data();
    const double* sigma = rd.sigma.data();
    const double* eps = rd.eps.data();

    for (int j = 0; j < L; ++j) {
        uint8_t hb = encode_base(frag[j]);
        const double* em = rd.emit[hb].data();

        // Ensure block 0 has exponent near 0 (virtual start D(0,j-1)=1 enters at row 0)
        if (bzero[0]) {
            be[0] = 0;
        } else if (be[0] < -200 || be[0] > 200) {
            double sc = safe_ldexp_diff(be[0]);
            int hi0 = std::min(m, BLK);
            for (int i = 0; i < hi0; ++i) {
                Mp[i]*=sc; Mo[i]*=sc; Me[i]*=sc; Me2[i]*=sc;
                Ip[i]*=sc; Io[i]*=sc; Ie[i]*=sc; Ie2[i]*=sc;
                Dp[i]*=sc; Do[i]*=sc; De[i]*=sc; De2[i]*=sc;
            }
            be[0] = 0;
        }

        int new_be[CAP / BLK];
        bool new_bzero[CAP / BLK];
        for (int b = 0; b < nblk; ++b) {
            const int lo = b * BLK;
            const int hi = std::min(m, lo + BLK);
            int cur_e = be[b];
            double old_self_sc = 1.0;
            double prev_old_sc = 1.0;
            double prev_new_sc = 1.0;
            if (b > 0) {
                int target_e = cur_e;
                if (bzero[b]) {
                    if (!bzero[b - 1] && !new_bzero[b - 1]) target_e = std::max(be[b - 1], new_be[b - 1]);
                    else if (!new_bzero[b - 1]) target_e = new_be[b - 1];
                    else if (!bzero[b - 1]) target_e = be[b - 1];
                } else {
                    if (!bzero[b - 1] && be[b - 1] > target_e + 128) target_e = be[b - 1];
                    if (!new_bzero[b - 1] && new_be[b - 1] > target_e + 128) target_e = new_be[b - 1];
                }
                if (target_e != cur_e) {
                    old_self_sc = bzero[b] ? 0.0 : safe_ldexp_diff(cur_e - target_e);
                    cur_e = target_e;
                }
                prev_old_sc = bzero[b - 1] ? 0.0 : safe_ldexp_diff(be[b - 1] - cur_e);
                prev_new_sc = new_bzero[b - 1] ? 0.0 : safe_ldexp_diff(new_be[b - 1] - cur_e);
            }

            if (lo == 0) {
                double sc0 = safe_ldexp_diff(-cur_e);
                nMp[0] = beta[0] * em[0] * sc0;
                nMo[0] = 0.0; nMe[0] = 0.0; nMe2[0] = 0.0;
                nIp[0] = 0.0; nIo[0] = 0.0; nIe[0] = 0.0; nIe2[0] = 0.0;
                double s0 = sigma[0], e0 = eps[0];
                nDp[0] = s0 * Mp[0] + e0 * Dp[0];
                nDo[0] = s0 * (Mo[0] + Mp[0]) + e0 * Do[0];
                nDe[0] = s0 * Me[0] + e0 * (De[0] + Dp[0]);
                nDe2[0] = s0 * Me2[0] + e0 * (De2[0] + 2.0 * De[0] + Dp[0]);
            } else {
                const int i = lo;
                const int pm = i - 1;
                double al = alpha[i] * em[i], bt = beta[i] * em[i];
                double pMp = Mp[pm] * prev_old_sc, pMo = Mo[pm] * prev_old_sc, pMe = Me[pm] * prev_old_sc, pMe2 = Me2[pm] * prev_old_sc;
                double pIDp = (Ip[pm] + Dp[pm]) * prev_old_sc;
                double pIDo = (Io[pm] + Do[pm]) * prev_old_sc;
                double pIDe = (Ie[pm] + De[pm]) * prev_old_sc;
                double pIDe2 = (Ie2[pm] + De2[pm]) * prev_old_sc;
                nMp[i] = al * pMp + bt * pIDp;
                nMo[i] = al * pMo + bt * pIDo;
                nMe[i] = al * pMe + bt * pIDe;
                nMe2[i] = al * pMe2 + bt * pIDe2;

                double dl = delta[i], ep = eps[i];
                double pnMp = nMp[pm] * prev_new_sc, pnMo = nMo[pm] * prev_new_sc, pnMe = nMe[pm] * prev_new_sc, pnMe2 = nMe2[pm] * prev_new_sc;
                double pnIp = nIp[pm] * prev_new_sc, pnIo = nIo[pm] * prev_new_sc, pnIe = nIe[pm] * prev_new_sc, pnIe2 = nIe2[pm] * prev_new_sc;
                nIp[i] = dl * pnMp + ep * pnIp;
                nIo[i] = dl * (pnMo + pnMp) + ep * pnIo;
                nIe[i] = dl * pnMe + ep * (pnIe + pnIp);
                nIe2[i] = dl * pnMe2 + ep * (pnIe2 + 2.0 * pnIe + pnIp);

                double sg = sigma[i] * old_self_sc, ep_s = ep * old_self_sc;
                nDp[i] = sg * Mp[i] + ep_s * Dp[i];
                nDo[i] = sg * (Mo[i] + Mp[i]) + ep_s * Do[i];
                nDe[i] = sg * Me[i] + ep_s * (De[i] + Dp[i]);
                nDe2[i] = sg * Me2[i] + ep_s * (De2[i] + 2.0 * De[i] + Dp[i]);
            }

            if (old_self_sc == 1.0) {
                for (int i = lo + 1; i < hi; ++i) {
                    const int pm = i - 1;
                    double al = alpha[i] * em[i], bt = beta[i] * em[i];
                    nMp[i] = al * Mp[pm] + bt * (Ip[pm] + Dp[pm]);
                    nMo[i] = al * Mo[pm] + bt * (Io[pm] + Do[pm]);
                    nMe[i] = al * Me[pm] + bt * (Ie[pm] + De[pm]);
                    nMe2[i] = al * Me2[pm] + bt * (Ie2[pm] + De2[pm]);

                    double dl = delta[i], ep = eps[i];
                    nIp[i] = dl * nMp[pm] + ep * nIp[pm];
                    nIo[i] = dl * (nMo[pm] + nMp[pm]) + ep * nIo[pm];
                    nIe[i] = dl * nMe[pm] + ep * (nIe[pm] + nIp[pm]);
                    nIe2[i] = dl * nMe2[pm] + ep * (nIe2[pm] + 2.0 * nIe[pm] + nIp[pm]);

                    double sg = sigma[i];
                    nDp[i] = sg * Mp[i] + ep * Dp[i];
                    nDo[i] = sg * (Mo[i] + Mp[i]) + ep * Do[i];
                    nDe[i] = sg * Me[i] + ep * (De[i] + Dp[i]);
                    nDe2[i] = sg * Me2[i] + ep * (De2[i] + 2.0 * De[i] + Dp[i]);
                }
            } else {
                for (int i = lo + 1; i < hi; ++i) {
                    const int pm = i - 1;
                    double al = alpha[i] * em[i] * old_self_sc, bt = beta[i] * em[i] * old_self_sc;
                    nMp[i] = al * Mp[pm] + bt * (Ip[pm] + Dp[pm]);
                    nMo[i] = al * Mo[pm] + bt * (Io[pm] + Do[pm]);
                    nMe[i] = al * Me[pm] + bt * (Ie[pm] + De[pm]);
                    nMe2[i] = al * Me2[pm] + bt * (Ie2[pm] + De2[pm]);

                    double dl = delta[i], ep = eps[i];
                    nIp[i] = dl * nMp[pm] + ep * nIp[pm];
                    nIo[i] = dl * (nMo[pm] + nMp[pm]) + ep * nIo[pm];
                    nIe[i] = dl * nMe[pm] + ep * (nIe[pm] + nIp[pm]);
                    nIe2[i] = dl * nMe2[pm] + ep * (nIe2[pm] + 2.0 * nIe[pm] + nIp[pm]);

                    double sg = sigma[i] * old_self_sc, ep_s = ep * old_self_sc;
                    nDp[i] = sg * Mp[i] + ep_s * Dp[i];
                    nDo[i] = sg * (Mo[i] + Mp[i]) + ep_s * Do[i];
                    nDe[i] = sg * Me[i] + ep_s * (De[i] + Dp[i]);
                    nDe2[i] = sg * Me2[i] + ep_s * (De2[i] + 2.0 * De[i] + Dp[i]);
                }
            }

            // Immediately renormalize new block b so block b+1 receives normalized nM/nI[hi-1]!
            double mx = 0.0;
            for (int i = lo; i < hi; ++i) {
                double s = nMp[i] + nIp[i] + nDp[i];
                if (s > mx) mx = s;
            }
            if (mx == 0.0) {
                new_bzero[b] = true;
                new_be[b] = 0;
            } else {
                new_bzero[b] = false;
                if (mx < 5.421010862427522e-20 || mx > 1.8446744073709552e19) {
                    int sh = 0;
                    std::frexp(mx, &sh);
                    double sc = std::ldexp(1.0, -sh);
                    new_be[b] = cur_e + sh;
                    for (int i = lo; i < hi; ++i) {
                        nMp[i] *= sc; nMo[i] *= sc; nMe[i] *= sc; nMe2[i] *= sc;
                        nIp[i] *= sc; nIo[i] *= sc; nIe[i] *= sc; nIe2[i] *= sc;
                        nDp[i] *= sc; nDo[i] *= sc; nDe[i] *= sc; nDe2[i] *= sc;
                    }
                } else {
                    new_be[b] = cur_e;
                }
            }
        }

        for (int b = 0; b < nblk; ++b) {
            be[b] = new_be[b];
            bzero[b] = new_bzero[b];
        }
        std::memcpy(Mp, nMp, sizeof(double) * m);
        std::memcpy(Mo, nMo, sizeof(double) * m);
        std::memcpy(Me, nMe, sizeof(double) * m);
        std::memcpy(Me2, nMe2, sizeof(double) * m);
        std::memcpy(Ip, nIp, sizeof(double) * m);
        std::memcpy(Io, nIo, sizeof(double) * m);
        std::memcpy(Ie, nIe, sizeof(double) * m);
        std::memcpy(Ie2, nIe2, sizeof(double) * m);
        std::memcpy(Dp, nDp, sizeof(double) * m);
        std::memcpy(Do, nDo, sizeof(double) * m);
        std::memcpy(De, nDe, sizeof(double) * m);
        std::memcpy(De2, nDe2, sizeof(double) * m);

        // Accumulate accepted paths at i = m - 1
        int lb = (m - 1) / BLK;
        if (!bzero[lb]) {
            Weight col_acc = w_norm({
                Mp[m - 1] + Ip[m - 1],
                Mo[m - 1] + Io[m - 1],
                Me[m - 1] + Ie[m - 1],
                Me2[m - 1] + Ie2[m - 1],
                be[lb],
                0
            });
            total = w_add(total, col_acc);
        }
    }

    Boundary out{};
    for (int i = 0; i < m; ++i) {
        int b = i / BLK;
        if (bzero[b]) {
            out.m[i] = W_ZERO;
            out.i[i] = W_ZERO;
            out.d[i] = W_ZERO;
        } else {
            out.m[i] = w_norm({Mp[i], Mo[i], Me[i], Me2[i], be[b], 0});
            out.i[i] = w_norm({Ip[i], Io[i], Ie[i], Ie2[i], be[b], 0});
            out.d[i] = w_norm({Dp[i], Do[i], De[i], De2[i], be[b], 0});
        }
    }
    out.total = w_norm(total);
    return out;
}

// Fast block-exponent (16 rows/block) backward right boundary
static Boundary ref_right_boundary(const ReadData& rd, const std::string& frag,
                                   const Boundary* seed = nullptr) {
    const int m = rd.m;
    const int L = int(frag.size());
    const int nblk = (m + BLK - 1) / BLK;

    double eMp[CAP], eMo[CAP], eMe[CAP], eMe2[CAP];
    double eIp[CAP], eIo[CAP], eIe[CAP], eIe2[CAP];
    double eDp[CAP], eDo[CAP], eDe[CAP], eDe2[CAP];
    double FMp[CAP], FMo[CAP], FMe[CAP], FMe2[CAP];
    double FIp[CAP], FIo[CAP], FIe[CAP], FIe2[CAP];
    double FDp[CAP], FDo[CAP], FDe[CAP], FDe2[CAP];
    int be[CAP / BLK];
    bool bzero[CAP / BLK];

    Weight total = W_ZERO;
    if (!seed) {
        std::memset(eMp, 0, sizeof(double) * m);
        std::memset(eMo, 0, sizeof(double) * m);
        std::memset(eMe, 0, sizeof(double) * m);
        std::memset(eMe2, 0, sizeof(double) * m);
        std::memset(eIp, 0, sizeof(double) * m);
        std::memset(eIo, 0, sizeof(double) * m);
        std::memset(eIe, 0, sizeof(double) * m);
        std::memset(eIe2, 0, sizeof(double) * m);
        std::memset(eDp, 0, sizeof(double) * m);
        std::memset(eDo, 0, sizeof(double) * m);
        std::memset(eDe, 0, sizeof(double) * m);
        std::memset(eDe2, 0, sizeof(double) * m);
        for (int b = 0; b < nblk; ++b) {
            be[b] = 0;
            bzero[b] = true;
        }
    } else {
        total = w_norm(seed->total);
        for (int b = 0; b < nblk; ++b) {
            int lo = b * BLK, hi = std::min(m, lo + BLK);
            int mx_e = std::numeric_limits<int>::min();
            bool any = false;
            for (int i = lo; i < hi; ++i) {
                for (const Weight& w : {seed->m[i], seed->i[i], seed->d[i]}) {
                    if (w.p > 0.0) {
                        Weight wn = w_norm(w);
                        if (!any || wn.exp > mx_e) mx_e = wn.exp;
                        any = true;
                    }
                }
            }
            if (!any) {
                be[b] = 0;
                bzero[b] = true;
                for (int i = lo; i < hi; ++i) {
                    eMp[i]=eMo[i]=eMe[i]=eMe2[i]=0.0;
                    eIp[i]=eIo[i]=eIe[i]=eIe2[i]=0.0;
                    eDp[i]=eDo[i]=eDe[i]=eDe2[i]=0.0;
                }
            } else {
                be[b] = mx_e;
                bzero[b] = false;
                auto load_w = [&](const Weight& w, double& p, double& o, double& e, double& e2) {
                    if (w.p == 0.0) { p = o = e = e2 = 0.0; return; }
                    Weight wn = w_norm(w);
                    double sc = safe_ldexp_diff(wn.exp - mx_e);
                    p = wn.p * sc; o = wn.o * sc; e = wn.e * sc; e2 = wn.e2 * sc;
                };
                for (int i = lo; i < hi; ++i) {
                    load_w(seed->m[i], eMp[i], eMo[i], eMe[i], eMe2[i]);
                    load_w(seed->i[i], eIp[i], eIo[i], eIe[i], eIe2[i]);
                    load_w(seed->d[i], eDp[i], eDo[i], eDe[i], eDe2[i]);
                }
            }
        }
    }

    const double* alpha = rd.alpha.data();
    const double* beta = rd.beta.data();
    const double* delta = rd.delta.data();
    const double* sigma = rd.sigma.data();
    const double* eps = rd.eps.data();

    for (int j = L - 1; j >= 0; --j) {
        uint8_t hb = encode_base(frag[j]);
        const double* em = rd.emit[hb].data();

        // Last block receives unit stop weight at i = m - 1 -> keep be[nblk-1] near 0
        int lb = nblk - 1;
        if (bzero[lb]) {
            be[lb] = 0;
        } else if (be[lb] < -200 || be[lb] > 200) {
            double sc = safe_ldexp_diff(be[lb]);
            int lo = lb * BLK;
            for (int i = lo; i < m; ++i) {
                eMp[i]*=sc; eMo[i]*=sc; eMe[i]*=sc; eMe2[i]*=sc;
                eIp[i]*=sc; eIo[i]*=sc; eIe[i]*=sc; eIe2[i]*=sc;
                eDp[i]*=sc; eDo[i]*=sc; eDe[i]*=sc; eDe2[i]*=sc;
            }
            be[lb] = 0;
        }

        // Sweep blocks downward from nblk-1 down to 0, normalizing FM/FI/FD immediately per block
        int f_be[CAP / BLK];
        for (int b = nblk - 1; b >= 0; --b) {
            const int lo = b * BLK;
            const int hi = std::min(m, lo + BLK);
            double next_sc = 1.0;
            if (b + 1 < nblk) {
                if (bzero[b]) {
                    be[b] = f_be[b + 1];
                } else if (f_be[b + 1] > be[b] + 128) {
                    double sc = safe_ldexp_diff(be[b] - f_be[b + 1]);
                    for (int i = lo; i < hi; ++i) {
                        eMp[i]*=sc; eMo[i]*=sc; eMe[i]*=sc; eMe2[i]*=sc;
                        eIp[i]*=sc; eIo[i]*=sc; eIe[i]*=sc; eIe2[i]*=sc;
                        eDp[i]*=sc; eDo[i]*=sc; eDe[i]*=sc; eDe2[i]*=sc;
                    }
                    be[b] = f_be[b + 1];
                }
                next_sc = safe_ldexp_diff(f_be[b + 1] - be[b]);
            }

            {
                const int i = hi - 1;
                if (i == m - 1) {
                    double sc1 = safe_ldexp_diff(-be[b]);
                    FIp[i] = eIp[i] + sc1; FIo[i] = eIo[i]; FIe[i] = eIe[i]; FIe2[i] = eIe2[i];
                    FDp[i] = eDp[i]; FDo[i] = eDo[i]; FDe[i] = eDe[i]; FDe2[i] = eDe2[i];
                    FMp[i] = eMp[i] + sc1; FMo[i] = eMo[i]; FMe[i] = eMe[i]; FMe2[i] = eMe2[i];
                } else {
                    const int nx = i + 1;
                    double nFIp = FIp[nx] * next_sc, nFIo = FIo[nx] * next_sc, nFIe = FIe[nx] * next_sc, nFIe2 = FIe2[nx] * next_sc;
                    double ep = eps[nx], dl = delta[nx];
                    FIp[i] = eIp[i] + ep * nFIp;
                    FIo[i] = eIo[i] + ep * nFIo;
                    FIe[i] = eIe[i] + ep * (nFIe + nFIp);
                    FIe2[i] = eIe2[i] + ep * (nFIe2 + 2.0 * nFIe + nFIp);
                    FDp[i] = eDp[i]; FDo[i] = eDo[i]; FDe[i] = eDe[i]; FDe2[i] = eDe2[i];
                    FMp[i] = eMp[i] + dl * nFIp;
                    FMo[i] = eMo[i] + dl * (nFIo + nFIp);
                    FMe[i] = eMe[i] + dl * nFIe;
                    FMe2[i] = eMe2[i] + dl * nFIe2;
                }
            }
            for (int i = hi - 2; i >= lo; --i) {
                const int nx = i + 1;
                double ep = eps[nx], dl = delta[nx];
                FIp[i] = eIp[i] + ep * FIp[nx];
                FIo[i] = eIo[i] + ep * FIo[nx];
                FIe[i] = eIe[i] + ep * (FIe[nx] + FIp[nx]);
                FIe2[i] = eIe2[i] + ep * (FIe2[nx] + 2.0 * FIe[nx] + FIp[nx]);
                FDp[i] = eDp[i]; FDo[i] = eDo[i]; FDe[i] = eDe[i]; FDe2[i] = eDe2[i];
                FMp[i] = eMp[i] + dl * FIp[nx];
                FMo[i] = eMo[i] + dl * (FIo[nx] + FIp[nx]);
                FMe[i] = eMe[i] + dl * FIe[nx];
                FMe2[i] = eMe2[i] + dl * FIe2[nx];
            }

            // Cross leftward to left edge of column j (in be[b] frame)
            for (int i = lo; i < hi; ++i) {
                double dMp = 0.0, dMo = 0.0, dMe = 0.0, dMe2 = 0.0;
                double dBp = 0.0, dBo = 0.0, dBe = 0.0, dBe2 = 0.0;
                if (i + 1 < m) {
                    const int nx = i + 1;
                    double sc_nx = (nx == hi) ? next_sc : 1.0;
                    double al = alpha[nx] * em[nx] * sc_nx;
                    double bt = beta[nx] * em[nx] * sc_nx;
                    dMp = al * FMp[nx]; dMo = al * FMo[nx]; dMe = al * FMe[nx]; dMe2 = al * FMe2[nx];
                    dBp = bt * FMp[nx]; dBo = bt * FMo[nx]; dBe = bt * FMe[nx]; dBe2 = bt * FMe2[nx];
                }
                double sg = sigma[i], ep = eps[i];
                eMp[i] = dMp + sg * FDp[i];
                eMo[i] = dMo + sg * (FDo[i] + FDp[i]);
                eMe[i] = dMe + sg * FDe[i];
                eMe2[i] = dMe2 + sg * FDe2[i];

                eIp[i] = dBp; eIo[i] = dBo; eIe[i] = dBe; eIe2[i] = dBe2;

                eDp[i] = dBp + ep * FDp[i];
                eDo[i] = dBo + ep * FDo[i];
                eDe[i] = dBe + ep * (FDe[i] + FDp[i]);
                eDe2[i] = dBe2 + ep * (FDe2[i] + 2.0 * FDe[i] + FDp[i]);
            }

            // Immediately normalize FM/FI[lo] frame for block b-1!
            double mxF = 0.0;
            for (int i = lo; i < hi; ++i) {
                double s = FMp[i] + FIp[i];
                if (s > mxF) mxF = s;
            }
            f_be[b] = be[b];
            if (mxF > 0.0 && (mxF < 5.421010862427522e-20 || mxF > 1.8446744073709552e19)) {
                int sh = 0;
                std::frexp(mxF, &sh);
                double sc = std::ldexp(1.0, -sh);
                f_be[b] = be[b] + sh;
                FMp[lo] *= sc; FMo[lo] *= sc; FMe[lo] *= sc; FMe2[lo] *= sc;
                FIp[lo] *= sc; FIo[lo] *= sc; FIe[lo] *= sc; FIe2[lo] *= sc;
            }
        }

        // Accumulate total from FM[0] (in f_be[0] frame!)
        if (FMp[0] > 0.0) {
            double c0 = beta[0] * em[0];
            Weight col_acc = w_norm({c0 * FMp[0], c0 * FMo[0], c0 * FMe[0], c0 * FMe2[0], f_be[0], 0});
            total = w_add(total, col_acc);
        }

        // Renormalize each block if peak drifts outside [2^-64, 2^64]
        for (int b = 0; b < nblk; ++b) {
            const int lo = b * BLK;
            const int hi = std::min(m, lo + BLK);
            double mx = 0.0;
            for (int i = lo; i < hi; ++i) {
                double s = eMp[i] + eIp[i] + eDp[i];
                if (s > mx) mx = s;
            }
            if (mx == 0.0) {
                bzero[b] = true;
            } else {
                bzero[b] = false;
                if (mx < 5.421010862427522e-20 || mx > 1.8446744073709552e19) {
                    int sh = 0;
                    std::frexp(mx, &sh);
                    double sc = std::ldexp(1.0, -sh);
                    be[b] += sh;
                    for (int i = lo; i < hi; ++i) {
                        eMp[i] *= sc; eMo[i] *= sc; eMe[i] *= sc; eMe2[i] *= sc;
                        eIp[i] *= sc; eIo[i] *= sc; eIe[i] *= sc; eIe2[i] *= sc;
                        eDp[i] *= sc; eDo[i] *= sc; eDe[i] *= sc; eDe2[i] *= sc;
                    }
                }
            }
        }
    }

    Boundary out{};
    for (int i = 0; i < m; ++i) {
        int b = i / BLK;
        if (bzero[b]) {
            out.m[i] = W_ZERO;
            out.i[i] = W_ZERO;
            out.d[i] = W_ZERO;
        } else {
            out.m[i] = w_norm({eMp[i], eMo[i], eMe[i], eMe2[i], be[b], 0});
            out.i[i] = w_norm({eIp[i], eIo[i], eIe[i], eIe2[i], be[b], 0});
            out.d[i] = w_norm({eDp[i], eDo[i], eDe[i], eDe2[i], be[b], 0});
        }
    }
    out.total = w_norm(total);
    return out;
}

// Reference slow per-cell Weight DP used ONLY inside --selftest to cross-validate fast block DP
static Boundary ref_left_boundary_slow(const ReadData& rd, const std::string& frag) {
    const int m = rd.m, L = int(frag.size());
    std::vector<Weight> M(m, W_ZERO), I(m, W_ZERO), D(m, W_ZERO), nM(m), nI(m), nD(m);
    Weight total = W_ZERO;
    for (int j = 0; j < L; ++j) {
        const double* em = rd.emit[encode_base(frag[j])].data();
        nM[0] = w_scale(W_ONE, rd.beta[0] * em[0]);
        nI[0] = W_ZERO;
        nD[0] = w_add(w_open1(M[0], rd.sigma[0]), w_ext1(D[0], rd.eps[0]));
        for (int i = 1; i < m; ++i) {
            nM[i] = w_scale(w_add(w_scale(M[i-1], rd.alpha[i]), w_scale(w_add(I[i-1], D[i-1]), rd.beta[i])), em[i]);
            nI[i] = w_add(w_open1(nM[i-1], rd.delta[i]), w_ext1(nI[i-1], rd.eps[i]));
            nD[i] = w_add(w_open1(M[i], rd.sigma[i]), w_ext1(D[i], rd.eps[i]));
        }
        M.swap(nM); I.swap(nI); D.swap(nD);
        total = w_add(total, w_add(M[m-1], I[m-1]));
    }
    Boundary out{};
    for (int i = 0; i < m; ++i) { out.m[i]=w_norm(M[i]); out.i[i]=w_norm(I[i]); out.d[i]=w_norm(D[i]); }
    out.total = w_norm(total);
    return out;
}

static Answer weight_to_answer(Weight tot, int n) {
    tot = w_norm(tot);
    Answer a{};
    a.log10p = std::log10(tot.p) + double(tot.exp) * std::log10(2.0) - std::log10(double(n));
    a.mean_open = tot.o / tot.p;
    a.mean_ext = tot.e / tot.p;
    double v = tot.e2 / tot.p - a.mean_ext * a.mean_ext;
    a.var_ext = std::max(0.0, v);
    return a;
}

static Answer ref_combine(const Boundary& L, const Boundary& R, int m, int n) {
    Weight tot = w_add(L.total, R.total);
    for (int i = 0; i < m; ++i) {
        tot = w_add(tot, w_mul(L.m[i], R.m[i]));
        tot = w_add(tot, w_mul(L.i[i], R.i[i]));
        tot = w_add(tot, w_mul(L.d[i], R.d[i]));
    }
    return weight_to_answer(tot, n);
}

static Answer ref_unsplit_answer(const ReadData& rd, const std::string& hap) {
    Boundary full = ref_left_boundary(rd, hap, nullptr);
    return weight_to_answer(full.total, int(hap.size()));
}

static void brute_dfs(const ReadData& rd, const std::string& hap,
                      int i, int j, int st,
                      double w, int O, int E,
                      int cut,
                      double& tot_p, double& tot_o, double& tot_e, double& tot_e2,
                      std::vector<std::array<double, 4>>& Lm,
                      std::vector<std::array<double, 4>>& Li,
                      std::vector<std::array<double, 4>>& Ld,
                      std::array<double, 4>& Ltot) {
    const int m = rd.m;
    const int n = int(hap.size());
    if (j == cut) {
        auto& dst = (st == 0) ? Lm[i - 1] : (st == 1 ? Li[i - 1] : Ld[i - 1]);
        dst[0] += w; dst[1] += w * O; dst[2] += w * E; dst[3] += w * E * E;
    }
    if (i == m && (st == 0 || st == 1)) {
        tot_p += w; tot_o += w * O; tot_e += w * E; tot_e2 += w * E * E;
        if (j <= cut) {
            Ltot[0] += w; Ltot[1] += w * O; Ltot[2] += w * E; Ltot[3] += w * E * E;
        }
    }
    if (i < m && j < n) {
        double tr = (st == 0) ? rd.alpha[i] : rd.beta[i];
        double em = rd.emit[encode_base(hap[j])][i];
        brute_dfs(rd, hap, i + 1, j + 1, 0, w * tr * em, O, E, cut, tot_p, tot_o, tot_e, tot_e2, Lm, Li, Ld, Ltot);
    }
    if (i < m && st != 2) {
        double tr = (st == 0) ? rd.delta[i] : rd.eps[i];
        brute_dfs(rd, hap, i + 1, j, 1, w * tr, O + (st == 0 ? 1 : 0), E + (st == 1 ? 1 : 0),
                  cut, tot_p, tot_o, tot_e, tot_e2, Lm, Li, Ld, Ltot);
    }
    if (j < n && st != 1) {
        double tr = (st == 0) ? rd.sigma[i - 1] : rd.eps[i - 1];
        brute_dfs(rd, hap, i, j + 1, 2, w * tr, O + (st == 0 ? 1 : 0), E + (st == 2 ? 1 : 0),
                  cut, tot_p, tot_o, tot_e, tot_e2, Lm, Li, Ld, Ltot);
    }
}

static bool check_weight_tol(const Weight& x, const Weight& y_in, std::string& err, double rel_tol = 1e-7) {
    if (!std::isfinite(x.p) || !std::isfinite(x.o) || !std::isfinite(x.e) || !std::isfinite(x.e2)) {
        err = "non-finite mantissa";
        return false;
    }
    if (x.p < 0.0 || x.o < 0.0 || x.e < 0.0 || x.e2 < 0.0) {
        err = "negative mantissa";
        return false;
    }
    if (std::abs(x.exp) > 100000) {
        err = "exponent out of bounds: " + std::to_string(x.exp);
        return false;
    }
    Weight y = w_norm(y_in);
    if (y.p == 0.0) {
        if (x.p != 0.0 || x.o != 0.0 || x.e != 0.0 || x.e2 != 0.0) {
            err = "expected empty zero weight";
            return false;
        }
        return true;
    }
    if (x.p <= 0.0) {
        err = "expected positive weight, got p=0";
        return false;
    }
    Weight xn = w_norm(x);
    int de = xn.exp - y.exp;
    if (std::abs(de) > 1) {
        err = "normalized exponent mismatch: cand=" + std::to_string(xn.exp) +
              " ref=" + std::to_string(y.exp);
        return false;
    }
    double sc = std::ldexp(1.0, de);
    double xp = xn.p * sc, xo = xn.o * sc, xe = xn.e * sc, xe2 = xn.e2 * sc;
    if (std::abs(xp - y.p) > rel_tol * y.p) {
        err = "p mismatch: cand=" + std::to_string(xp) + " ref=" + std::to_string(y.p);
        return false;
    }
    if (std::abs(xo - y.o) > 1e-250 + rel_tol * y.o) {
        err = "o mismatch: cand=" + std::to_string(xo) + " ref=" + std::to_string(y.o);
        return false;
    }
    if (std::abs(xe - y.e) > 1e-250 + rel_tol * y.e) {
        err = "e mismatch: cand=" + std::to_string(xe) + " ref=" + std::to_string(y.e);
        return false;
    }
    if (std::abs(xe2 - y.e2) > 1e-250 + rel_tol * y.e2) {
        err = "e2 mismatch: cand=" + std::to_string(xe2) + " ref=" + std::to_string(y.e2);
        return false;
    }
    return true;
}

static bool check_answer_tol(const Answer& a, const Answer& r, std::string& err) {
    if (!std::isfinite(a.log10p) || !std::isfinite(a.mean_open) ||
        !std::isfinite(a.mean_ext) || !std::isfinite(a.var_ext)) {
        err = "non-finite answer field";
        return false;
    }
    if (a.mean_open < 0.0 || a.mean_ext < 0.0 || a.var_ext < 0.0) {
        err = "negative answer moment";
        return false;
    }
    if (std::abs(a.log10p - r.log10p) > 1e-7) {
        err = "log10p err=" + std::to_string(std::abs(a.log10p - r.log10p));
        return false;
    }
    if (std::abs(a.mean_open - r.mean_open) > 1e-7) {
        err = "mean_open err=" + std::to_string(std::abs(a.mean_open - r.mean_open));
        return false;
    }
    if (std::abs(a.mean_ext - r.mean_ext) > 1e-7) {
        err = "mean_ext err=" + std::to_string(std::abs(a.mean_ext - r.mean_ext));
        return false;
    }
    if (std::abs(a.var_ext - r.var_ext) > 1e-6) {
        err = "var_ext err=" + std::to_string(std::abs(a.var_ext - r.var_ext));
        return false;
    }
    return true;
}

static int run_selftest() {
    auto assert_close = [](double a, double b, double tol, const char* msg) {
        if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) > tol) {
            std::cerr << "SELFTEST FAIL: " << msg << " a=" << a << " b=" << b << "\n";
            std::exit(1);
        }
    };

    struct SmallCase { std::string rseq, rq, rins, rdel, rgap, hap; };
    std::vector<SmallCase> cases = {
        {"A", "I", "?", "?", "+", "AC"},
        {"N", "%", "F", "F", "\"", "NT"},
        {"ACN", "I%K", "?&M", "&?M", "+!0", "ANGT"},
        {"ATNG", "K#?I", "F&?@", "@?&F", "\"+0#", "CATNG"},
    };
    for (const auto& tc : cases) {
        ReadData rd = make_read(tc.rseq, tc.rq, tc.rins, tc.rdel, tc.rgap);
        int n = int(tc.hap.size());
        for (int cut = 1; cut < n; ++cut) {
            double tp = 0, to = 0, te = 0, te2 = 0;
            std::vector<std::array<double, 4>> Lm(rd.m, {0,0,0,0}), Li(rd.m, {0,0,0,0}), Ld(rd.m, {0,0,0,0});
            std::array<double, 4> Ltot{0,0,0,0};
            for (int j0 = 0; j0 < n; ++j0) {
                double w0 = rd.beta[0] * rd.emit[encode_base(tc.hap[j0])][0];
                brute_dfs(rd, tc.hap, 1, j0 + 1, 0, w0, 0, 0, cut, tp, to, te, te2, Lm, Li, Ld, Ltot);
            }
            Boundary L = ref_left_boundary(rd, tc.hap.substr(0, cut));
            Boundary R = ref_right_boundary(rd, tc.hap.substr(cut));
            Answer comb = ref_combine(L, R, rd.m, n);
            Answer uns = ref_unsplit_answer(rd, tc.hap);

            double ref_log10p = std::log10(tp / n);
            double ref_mo = to / tp;
            double ref_me = te / tp;
            double ref_ve = std::max(0.0, te2 / tp - ref_me * ref_me);
            assert_close(comb.log10p, ref_log10p, 1e-12, "comb vs brute log10p");
            assert_close(comb.mean_open, ref_mo, 1e-12, "comb vs brute mean_open");
            assert_close(comb.mean_ext, ref_me, 1e-12, "comb vs brute mean_ext");
            assert_close(comb.var_ext, ref_ve, 1e-11, "comb vs brute var_ext");
            assert_close(uns.log10p, ref_log10p, 1e-12, "uns vs brute log10p");
            assert_close(uns.var_ext, ref_ve, 1e-11, "uns vs brute var_ext");

            if (L.i[0].p != 0.0 || R.i[rd.m - 1].p != 0.0) {
                std::cerr << "SELFTEST FAIL: expected empty boundary at L.i[0] or R.i[m-1]\n";
                return 1;
            }
        }
        for (int c1 = 1; c1 < n - 1; ++c1) {
            for (int c2 = c1 + 1; c2 < n; ++c2) {
                std::string err;
                Boundary L1 = ref_left_boundary(rd, tc.hap.substr(0, c1));
                Boundary L2_res = ref_left_boundary(rd, tc.hap.substr(c1, c2 - c1), &L1);
                Boundary L2_full = ref_left_boundary(rd, tc.hap.substr(0, c2));
                if (!check_weight_tol(L2_res.total, L2_full.total, err, 1e-12)) {
                    std::cerr << "SELFTEST FAIL: left restart total: " << err << "\n"; return 1;
                }
                Boundary R2 = ref_right_boundary(rd, tc.hap.substr(c2));
                Boundary R1_res = ref_right_boundary(rd, tc.hap.substr(c1, c2 - c1), &R2);
                Boundary R1_full = ref_right_boundary(rd, tc.hap.substr(c1));
                if (!check_weight_tol(R1_res.total, R1_full.total, err, 1e-12)) {
                    std::cerr << "SELFTEST FAIL: right restart total: " << err << "\n"; return 1;
                }
            }
        }
    }

    // 2. Extreme underflow test: m=256, n=512, cross-check fast block DP vs slow per-cell DP
    std::string r256(256, 'A'), q256(256, char(33 + 42)), i256(256, char(33 + 44)), d256(256, char(33 + 44)), g256(256, char(33 + 16));
    std::string h512(512, 'C');
    ReadData rd256 = make_read(r256, q256, i256, d256, g256);
    Boundary full_fast = ref_left_boundary(rd256, h512, nullptr);
    Boundary full_slow = ref_left_boundary_slow(rd256, h512);
    std::string err;
    if (!check_weight_tol(full_fast.total, full_slow.total, err, 1e-12)) {
        std::cerr << "SELFTEST FAIL: fast vs slow underflow total: " << err << "\n";
        return 1;
    }
    for (int row = 0; row < 256; ++row) {
        if (!check_weight_tol(full_fast.m[row], full_slow.m[row], err, 1e-12) ||
            !check_weight_tol(full_fast.i[row], full_slow.i[row], err, 1e-12) ||
            !check_weight_tol(full_fast.d[row], full_slow.d[row], err, 1e-12)) {
            std::cerr << "SELFTEST FAIL: fast vs slow underflow row=" << row << ": " << err << "\n";
            return 1;
        }
    }
    Answer uns256 = weight_to_answer(full_fast.total, 512);
    if (!(uns256.log10p < -350.0 && std::isfinite(uns256.log10p))) {
        std::cerr << "SELFTEST FAIL: expected extreme underflow < -350, got " << uns256.log10p << "\n";
        return 1;
    }
    for (int cut : {1, 127, 256, 384, 511}) {
        Boundary L = ref_left_boundary(rd256, h512.substr(0, cut));
        Boundary R = ref_right_boundary(rd256, h512.substr(cut));
        Answer comb = ref_combine(L, R, 256, 512);
        if (!check_answer_tol(comb, uns256, err)) {
            std::cerr << "SELFTEST FAIL: underflow split cut=" << cut << " " << err << "\n";
            return 1;
        }
    }
    // Mixed-regime multi-block test (m=193, alternating high/low quality and match/mismatch blocks)
    std::string rm(193, 'A'), qm(193, 'I'), im(193, '?'), dm(193, '?'), gm(193, '+'), hm(250, 'C');
    for (int k = 0; k < 193; ++k) {
        if ((k / 32) % 2 == 0) { rm[k] = 'A'; qm[k] = char(33 + 42); gm[k] = char(33 + 16); }
        else { rm[k] = 'C'; qm[k] = char(33 + 5); gm[k] = char(33 + 2); }
    }
    for (int k = 60; k < 140; ++k) hm[k] = 'A';
    ReadData rdm = make_read(rm, qm, im, dm, gm);
    Boundary mf_fast = ref_left_boundary(rdm, hm, nullptr);
    Boundary mf_slow = ref_left_boundary_slow(rdm, hm);
    if (!check_weight_tol(mf_fast.total, mf_slow.total, err, 1e-12)) {
        std::cerr << "SELFTEST FAIL: mixed fast vs slow total: " << err << "\n";
        return 1;
    }
    Answer uns_m = weight_to_answer(mf_fast.total, int(hm.size()));
    Boundary ml = ref_left_boundary(rdm, hm.substr(0, 121));
    Boundary mr = ref_right_boundary(rdm, hm.substr(121));
    Answer comb_m = ref_combine(ml, mr, 193, int(hm.size()));
    if (!check_answer_tol(comb_m, uns_m, err)) {
        std::cerr << "SELFTEST FAIL: mixed split combine: " << err << "\n";
        return 1;
    }
    std::cout << "SELFTEST OK (underflow log10p=" << uns256.log10p << ")\n";
    return 0;
}

static std::string i128_str(__int128 v) {
    if (v == 0) return "0";
    bool neg = v < 0;
    unsigned __int128 uv = neg ? -static_cast<unsigned __int128>(v) : static_cast<unsigned __int128>(v);
    std::string s;
    while (uv > 0) {
        s.push_back(char('0' + int(uv % 10)));
        uv /= 10;
    }
    if (neg) s.push_back('-');
    std::reverse(s.begin(), s.end());
    return s;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else out.push_back(c);
    }
    return out;
}

static std::vector<StreamData> load_input(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open input: " + path);
    std::vector<StreamData> streams;
    int R, E, K;
    while (in >> R >> E >> K) {
        StreamData s;
        s.R = R; s.E = E; s.K_cap = K;
        s.reads.reserve(R);
        for (int r = 0; r < R; ++r) {
            std::string seq, q, ins, del, gap;
            if (!(in >> seq >> q >> ins >> del >> gap))
                throw std::runtime_error("truncated read in input");
            s.reads.push_back(make_read(seq, q, ins, del, gap));
        }
        s.epochs.resize(E);
        for (int e = 0; e < E; ++e) {
            int H = 0;
            if (!(in >> H)) throw std::runtime_error("truncated epoch H");
            s.epochs[e].resize(H);
            for (int h = 0; h < H; ++h) {
                if (!(in >> s.epochs[e][h])) throw std::runtime_error("truncated haplotype");
            }
        }
        streams.push_back(std::move(s));
    }
    return streams;
}

struct StreamMetrics {
    __int128 N = 0, F = 0, G = 0, U_miss = 0, V = 0, S_tot = 0, W_tot = 0, C_tot = 0;
    uint64_t checked_boundaries = 0;
    uint64_t checked_answers = 0;
};

struct EpochPlanDump {
    std::vector<int32_t> cuts;
    int32_t resume = 0;
    std::vector<FragmentKey> retain;
};

static int compute_depth(const std::map<FragmentKey, int>& resident, bool right, const std::string& seq, bool resume) {
    if (!resume) return 0;
    int depth = 0;
    const int klen = int(seq.size());
    for (const auto& [fk, slot] : resident) {
        (void)slot;
        int len = int(fk.seq.size());
        if (fk.right != right || len <= depth || len >= klen) continue;
        if (seq.compare(right ? (klen - len) : 0, len, fk.seq) == 0) {
            depth = len;
        }
    }
    return depth;
}

static __int128 wavefront_charge(const std::vector<int>& executed_lengths) {
    if (executed_lengths.empty()) return 0;
    std::vector<int> ord(executed_lengths.size());
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
        return executed_lengths[a] > executed_lengths[b];
    });
    __int128 w = 0;
    for (size_t i = 0; i < ord.size(); i += 4) {
        int mx = executed_lengths[ord[i]];
        size_t end = std::min(ord.size(), i + 4);
        for (size_t k = i; k < end; ++k) {
            w += 31 + (mx - executed_lengths[ord[k]]);
        }
    }
    return w;
}

static int run_verify(const std::string& in_path, const std::string& bin_path,
                      const std::string& metrics_path, const std::string& plan_path) {
    std::vector<StreamData> streams = load_input(in_path);
    std::ifstream bin(bin_path, std::ios::binary);
    if (!bin) {
        std::cerr << "ERROR: cannot open binary output: " << bin_path << "\n";
        return 2;
    }

    std::vector<StreamMetrics> all_metrics(streams.size());
    std::vector<std::vector<EpochPlanDump>> all_plans(streams.size());

    auto read_exact = [&](void* dst, size_t bytes, const std::string& what) {
        if (bytes == 0) return;
        bin.read(reinterpret_cast<char*>(dst), std::streamsize(bytes));
        if (!bin || size_t(bin.gcount()) != bytes) {
            throw std::runtime_error("unexpected EOF reading " + what);
        }
    };

    try {
        for (size_t si = 0; si < streams.size(); ++si) {
            const StreamData& st = streams[si];
            StreamMetrics& sm = all_metrics[si];
            if (!plan_path.empty()) all_plans[si].resize(st.E);

            __int128 T_s = 0;
            for (const auto& rd : st.reads) T_s += rd.m;

            std::vector<FragmentKey> resident_vec;
            std::map<FragmentKey, int> resident_map;

            std::vector<std::unordered_map<std::string, Answer>> unsplit_memo(st.R);

            for (int e = 0; e < st.E; ++e) {
                const auto& panel = st.epochs[e];
                const int H = int(panel.size());
                std::vector<int32_t> cuts(H);
                read_exact(cuts.data(), size_t(H) * sizeof(int32_t), "cuts");
                int32_t resume_i32 = 0;
                read_exact(&resume_i32, sizeof(int32_t), "resume");
                if (resume_i32 != 0 && resume_i32 != 1) {
                    throw std::runtime_error("invalid resume value " + std::to_string(resume_i32));
                }
                bool resume = (resume_i32 == 1);

                std::vector<std::string> miss_left, miss_right;
                std::map<std::string, int> ml_idx, mr_idx;

                __int128 sum_h = 0, sum_imbal = 0;
                for (int h = 0; h < H; ++h) {
                    int n = int(panel[h].size());
                    int c = cuts[h];
                    if (c < 1 || c >= n) {
                        throw std::runtime_error("invalid cut c=" + std::to_string(c) + " n=" + std::to_string(n) +
                                                 " at stream " + std::to_string(si) + " epoch " + std::to_string(e));
                    }
                    sum_h += n;
                    sum_imbal += std::abs(2 * c - n);
                    std::string ls = panel[h].substr(0, c);
                    std::string rs = panel[h].substr(c);
                    if (resident_map.find({false, ls}) == resident_map.end()) {
                        if (ml_idx.emplace(ls, int(miss_left.size())).second) {
                            miss_left.push_back(ls);
                        }
                    }
                    if (resident_map.find({true, rs}) == resident_map.end()) {
                        if (mr_idx.emplace(rs, int(miss_right.size())).second) {
                            miss_right.push_back(rs);
                        }
                    }
                }

                const int f = int(miss_left.size());
                const int b = int(miss_right.size());
                std::vector<int> aL(f), aR(b);
                __int128 sum_aL = 0, sum_aR = 0;
                for (int i = 0; i < f; ++i) {
                    int d = compute_depth(resident_map, false, miss_left[i], resume);
                    aL[i] = int(miss_left[i].size()) - d;
                    sum_aL += aL[i];
                }
                for (int i = 0; i < b; ++i) {
                    int d = compute_depth(resident_map, true, miss_right[i], resume);
                    aR[i] = int(miss_right[i].size()) - d;
                    sum_aR += aR[i];
                }

                std::vector<Boundary> left_bnds(size_t(st.R) * f);
                std::vector<Boundary> right_bnds(size_t(st.R) * b);
                std::vector<Answer> answers(size_t(st.R) * H);
                read_exact(left_bnds.data(), left_bnds.size() * sizeof(Boundary), "left boundaries");
                read_exact(right_bnds.data(), right_bnds.size() * sizeof(Boundary), "right boundaries");
                read_exact(answers.data(), answers.size() * sizeof(Answer), "answers");

                int32_t ret_n = 0;
                read_exact(&ret_n, sizeof(int32_t), "retain_count");
                if (ret_n < 0 || ret_n > st.K_cap) {
                    throw std::runtime_error("invalid retain_count=" + std::to_string(ret_n) +
                                             " cap=" + std::to_string(st.K_cap));
                }
                std::vector<CacheCopy> ops(ret_n);
                read_exact(ops.data(), size_t(ret_n) * sizeof(CacheCopy), "CacheCopy ops");

                std::vector<FragmentKey> next_vec;
                next_vec.reserve(ret_n);
                std::map<FragmentKey, int> next_map;
                int admissions = 0;
                for (int j = 0; j < ret_n; ++j) {
                    if (ops[j].dst_idx != j) {
                        throw std::runtime_error("CacheCopy dst_idx mismatch at j=" + std::to_string(j));
                    }
                    FragmentKey fk;
                    if (ops[j].src_kind == 0) {
                        if (ops[j].src_idx < 0 || ops[j].src_idx >= int(resident_vec.size()))
                            throw std::runtime_error("CacheCopy src_idx out of range for prev cache");
                        fk = resident_vec[ops[j].src_idx];
                    } else if (ops[j].src_kind == 1) {
                        if (ops[j].src_idx < 0 || ops[j].src_idx >= f)
                            throw std::runtime_error("CacheCopy src_idx out of range for miss_left");
                        fk = {false, miss_left[ops[j].src_idx]};
                    } else if (ops[j].src_kind == 2) {
                        if (ops[j].src_idx < 0 || ops[j].src_idx >= b)
                            throw std::runtime_error("CacheCopy src_idx out of range for miss_right");
                        fk = {true, miss_right[ops[j].src_idx]};
                    } else {
                        throw std::runtime_error("invalid CacheCopy src_kind=" + std::to_string(ops[j].src_kind));
                    }
                    if (!next_map.emplace(fk, j).second) {
                        throw std::runtime_error("duplicate retained key in CacheCopy");
                    }
                    if (resident_map.find(fk) == resident_map.end()) {
                        admissions++;
                    }
                    next_vec.push_back(std::move(fk));
                }

                std::string first_err;
                bool failed = false;

                #pragma omp parallel for schedule(dynamic, 1)
                for (int idx = 0; idx < st.R * f; ++idx) {
                    if (failed) continue;
                    int r = idx / f;
                    int j = idx % f;
                    Boundary ref = ref_left_boundary(st.reads[r], miss_left[j], nullptr);
                    const Boundary& got = left_bnds[idx];
                    std::string err;
                    bool ok = check_weight_tol(got.total, ref.total, err);
                    if (!ok) {
                        #pragma omp critical
                        if (!failed) {
                            failed = true;
                            first_err = "stream " + std::to_string(si) + " epoch " + std::to_string(e) +
                                        " r=" + std::to_string(r) + " left_miss=" + std::to_string(j) +
                                        " total: " + err;
                        }
                        continue;
                    }
                    int m = st.reads[r].m;
                    for (int row = 0; row < m; ++row) {
                        if (!check_weight_tol(got.m[row], ref.m[row], err) ||
                            !check_weight_tol(got.i[row], ref.i[row], err) ||
                            !check_weight_tol(got.d[row], ref.d[row], err)) {
                            #pragma omp critical
                            if (!failed) {
                                failed = true;
                                first_err = "stream " + std::to_string(si) + " epoch " + std::to_string(e) +
                                            " r=" + std::to_string(r) + " left_miss=" + std::to_string(j) +
                                            " row=" + std::to_string(row) + ": " + err;
                            }
                            break;
                        }
                    }
                }
                if (failed) throw std::runtime_error(first_err);

                #pragma omp parallel for schedule(dynamic, 1)
                for (int idx = 0; idx < st.R * b; ++idx) {
                    if (failed) continue;
                    int r = idx / b;
                    int j = idx % b;
                    Boundary ref = ref_right_boundary(st.reads[r], miss_right[j], nullptr);
                    const Boundary& got = right_bnds[idx];
                    std::string err;
                    bool ok = check_weight_tol(got.total, ref.total, err);
                    if (!ok) {
                        #pragma omp critical
                        if (!failed) {
                            failed = true;
                            first_err = "stream " + std::to_string(si) + " epoch " + std::to_string(e) +
                                        " r=" + std::to_string(r) + " right_miss=" + std::to_string(j) +
                                        " total: " + err;
                        }
                        continue;
                    }
                    int m = st.reads[r].m;
                    for (int row = 0; row < m; ++row) {
                        if (!check_weight_tol(got.m[row], ref.m[row], err) ||
                            !check_weight_tol(got.i[row], ref.i[row], err) ||
                            !check_weight_tol(got.d[row], ref.d[row], err)) {
                            #pragma omp critical
                            if (!failed) {
                                failed = true;
                                first_err = "stream " + std::to_string(si) + " epoch " + std::to_string(e) +
                                            " r=" + std::to_string(r) + " right_miss=" + std::to_string(j) +
                                            " row=" + std::to_string(row) + ": " + err;
                            }
                            break;
                        }
                    }
                }
                if (failed) throw std::runtime_error(first_err);

                std::vector<std::string> unique_haps;
                std::unordered_map<std::string, int> hap_to_uid;
                for (int h = 0; h < H; ++h) {
                    if (hap_to_uid.emplace(panel[h], int(unique_haps.size())).second) {
                        unique_haps.push_back(panel[h]);
                    }
                }
                const int U_h = int(unique_haps.size());
                std::vector<std::pair<int, int>> to_compute;
                for (int r = 0; r < st.R; ++r) {
                    for (int u = 0; u < U_h; ++u) {
                        if (unsplit_memo[r].find(unique_haps[u]) == unsplit_memo[r].end()) {
                            to_compute.emplace_back(r, u);
                        }
                    }
                }
                std::vector<Answer> computed_ans(to_compute.size());
                #pragma omp parallel for schedule(dynamic, 1)
                for (int k = 0; k < int(to_compute.size()); ++k) {
                    int r = to_compute[k].first;
                    int u = to_compute[k].second;
                    computed_ans[k] = ref_unsplit_answer(st.reads[r], unique_haps[u]);
                }
                for (size_t k = 0; k < to_compute.size(); ++k) {
                    unsplit_memo[to_compute[k].first].emplace(unique_haps[to_compute[k].second], computed_ans[k]);
                }
                for (int r = 0; r < st.R; ++r) {
                    for (int h = 0; h < H; ++h) {
                        const Answer& ref = unsplit_memo[r].at(panel[h]);
                        const Answer& got = answers[size_t(r) * H + h];
                        std::string err;
                        if (!check_answer_tol(got, ref, err)) {
                            throw std::runtime_error("stream " + std::to_string(si) + " epoch " + std::to_string(e) +
                                                     " r=" + std::to_string(r) + " h=" + std::to_string(h) +
                                                     " answer: " + err);
                        }
                    }
                }

                sm.N += T_s * sum_h;
                sm.F += T_s * sum_aL;
                sm.G += T_s * sum_aR;
                sm.U_miss += __int128(st.R) * __int128(f + b);
                sm.V += __int128(st.R) * __int128(H);
                sm.S_tot += T_s * sum_imbal;
                sm.W_tot += T_s * (wavefront_charge(aL) + wavefront_charge(aR));
                sm.C_tot += __int128(st.R) * __int128(admissions);
                sm.checked_boundaries += uint64_t(st.R) * uint64_t(f + b);
                sm.checked_answers += uint64_t(st.R) * uint64_t(H);

                if (!plan_path.empty()) {
                    all_plans[si][e] = {std::move(cuts), resume_i32, next_vec};
                }
                resident_vec.swap(next_vec);
                resident_map.swap(next_map);
            }
        }

        char extra = 0;
        if (bin.read(&extra, 1)) {
            throw std::runtime_error("trailing bytes in binary output");
        }
    } catch (const std::exception& ex) {
        std::cerr << "VERIFY FAIL: " << ex.what() << "\n";
        return 1;
    }

    if (!metrics_path.empty()) {
        std::ofstream mf(metrics_path);
        mf << "{\n  \"streams\": [\n";
        for (size_t i = 0; i < all_metrics.size(); ++i) {
            const auto& m = all_metrics[i];
            mf << "    {\"stream_idx\": " << i
               << ", \"N\": \"" << i128_str(m.N) << "\""
               << ", \"F\": \"" << i128_str(m.F) << "\""
               << ", \"G\": \"" << i128_str(m.G) << "\""
               << ", \"U_miss\": \"" << i128_str(m.U_miss) << "\""
               << ", \"V\": \"" << i128_str(m.V) << "\""
               << ", \"S_tot\": \"" << i128_str(m.S_tot) << "\""
               << ", \"W_tot\": \"" << i128_str(m.W_tot) << "\""
               << ", \"C_tot\": \"" << i128_str(m.C_tot) << "\""
               << ", \"checked_boundaries\": " << m.checked_boundaries
               << ", \"checked_answers\": " << m.checked_answers
               << "}" << (i + 1 < all_metrics.size() ? "," : "") << "\n";
        }
        mf << "  ]\n}\n";
    }

    if (!plan_path.empty()) {
        std::ofstream pf(plan_path);
        pf << "{\n  \"streams\": [\n";
        for (size_t si = 0; si < all_plans.size(); ++si) {
            pf << "    [\n";
            for (size_t e = 0; e < all_plans[si].size(); ++e) {
                const auto& ep = all_plans[si][e];
                pf << "      {\"resume\": " << ep.resume << ", \"cuts\": [";
                for (size_t k = 0; k < ep.cuts.size(); ++k) {
                    if (k) pf << ",";
                    pf << ep.cuts[k];
                }
                pf << "], \"retain\": [";
                for (size_t k = 0; k < ep.retain.size(); ++k) {
                    if (k) pf << ",";
                    pf << "[" << (ep.retain[k].right ? 1 : 0) << ",\"" << json_escape(ep.retain[k].seq) << "\"]";
                }
                pf << "]}" << (e + 1 < all_plans[si].size() ? "," : "") << "\n";
            }
            pf << "    ]" << (si + 1 < all_plans.size() ? "," : "") << "\n";
        }
        pf << "  ]\n}\n";
    }

    std::cout << "VERIFY OK streams=" << streams.size() << "\n";
    return 0;
}

int main(int argc, char** argv) {
    init_tables();
    if (argc == 2 && std::string(argv[1]) == "--selftest") {
        return run_selftest();
    }
    if (argc >= 4 && std::string(argv[1]) == "--verify") {
        std::string in_path = argv[2];
        std::string bin_path = argv[3];
        std::string metrics_path, plan_path;
        for (int i = 4; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--metrics-json" && i + 1 < argc) metrics_path = argv[++i];
            else if (arg == "--dump-plan" && i + 1 < argc) plan_path = argv[++i];
            else {
                std::cerr << "Unknown arg: " << arg << "\n";
                return 2;
            }
        }
        return run_verify(in_path, bin_path, metrics_path, plan_path);
    }
    std::cerr << "Usage: ref_checker --selftest | --verify INPUT BIN [--metrics-json OUT] [--dump-plan OUT]\n";
    return 2;
}
