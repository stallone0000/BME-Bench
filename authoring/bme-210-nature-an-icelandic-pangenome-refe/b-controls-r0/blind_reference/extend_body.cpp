#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace panel {
namespace {

constexpr double kNegInf = -1e300;
constexpr double kLogQuarter = -1.386294361119890618834464242916353; // -ln(4)
constexpr double kInvSqrt2 = 0.707106781186547524400844362104849;
constexpr double kLogInvSqrt2Pi = -0.918938533204672741780329736405617;

inline double log_add_safe(double a, double b) {
    if (a <= kNegInf * 0.5) return b;
    if (b <= kNegInf * 0.5) return a;
    if (a < b) std::swap(a, b);
    return a + std::log1p(std::exp(b - a));
}

// Compute log(Phi(z2) - Phi(z1)) accurately for any z1 < z2, even far in tails.
double log_norm_interval(double z1, double z2) {
    if (z2 <= z1) return kNegInf;
    if (z1 >= 6.0 || z2 <= -6.0) {
        // 4-point Gauss-Legendre on [z1, z2] in log-space
        static constexpr double nodes[4] = {
            -0.861136311594052575224, -0.339981043584856264803,
             0.339981043584856264803,  0.861136311594052575224
        };
        static constexpr double weights[4] = {
            0.347854845137453857373, 0.652145154862546142627,
            0.652145154862546142627, 0.347854845137453857373
        };
        double mid = 0.5 * (z1 + z2);
        double half = 0.5 * (z2 - z1);
        double acc = kNegInf;
        for (int i = 0; i < 4; ++i) {
            double z = mid + half * nodes[i];
            double lp = std::log(weights[i] * half) + kLogInvSqrt2Pi - 0.5 * z * z;
            acc = log_add_safe(acc, lp);
        }
        return acc;
    }
    double p = 0.0;
    if (z1 >= 0.0) {
        p = 0.5 * (std::erfc(z1 * kInvSqrt2) - std::erfc(z2 * kInvSqrt2));
    } else if (z2 <= 0.0) {
        p = 0.5 * (std::erfc(-z2 * kInvSqrt2) - std::erfc(-z1 * kInvSqrt2));
    } else {
        p = 0.5 * (std::erf(z2 * kInvSqrt2) - std::erf(z1 * kInvSqrt2));
    }
    if (p <= 0.0) return kNegInf;
    return std::log(p);
}

struct ReadProfile {
    int m = 0;
    std::vector<double> log_match;
    std::vector<double> log_mis;
    double log_no_anchor_true = kNegInf;
};

ReadProfile build_profile(const End& e) {
    ReadProfile p;
    p.m = static_cast<int>(e.bases.size());
    p.log_match.resize(p.m);
    p.log_mis.resize(p.m);
    for (int i = 0; i < p.m; ++i) {
        int q = static_cast<unsigned char>(e.quality[i]) - 33;
        double eps = std::pow(10.0, -static_cast<double>(q) / 10.0);
        p.log_match[i] = std::log(1.0 - eps);
        p.log_mis[i] = std::log(eps / 3.0);
    }
    // Unanchored background likelihood: random unrelated template has probability 4^-m
    p.log_no_anchor_true = p.m * kLogQuarter;
    return p;
}

// Compute exact log P(read | boundary) for all valid placements inside window w.
// If is_right == false: boundary = a (left start), template consumes [a, a+L_t).
// If is_right == true:  boundary = b (right end),  template consumes [b-L_t, b).
struct PosScore {
    int coord;
    double logp;
};

std::vector<PosScore> score_window(
    const End& end,
    const ReadProfile& prof,
    const Window& w,
    int path_len,
    double gap,
    bool is_right
) {
    std::vector<PosScore> out;
    if (w.bases.empty()) return out;
    const int m = prof.m;
    const int wstart = w.start;
    const int wlen = static_cast<int>(w.bases.size());
    const int wend = wstart + wlen;

    const bool has_gap = (gap > 0.0);
    const double log_nogap = (gap < 1.0) ? std::log(1.0 - gap) : kNegInf;
    const double log_ins_w = has_gap ? std::log(0.5 * gap / static_cast<double>(m - 2)) : kNegInf;
    const double log_del_w = has_gap ? std::log(0.5 * gap / static_cast<double>(m - 1)) : kNegInf;

    // Candidate boundary range:
    // For left: a in [max(0, wstart), min(path_len - (m - 1), wend - (m - 1))]
    // For right: b in [max(m - 1, wstart + m - 1), min(path_len, wend)]
    int cmin = is_right ? std::max(m - 1, wstart + m - 1) : std::max(0, wstart);
    int cmax = is_right ? std::min(path_len, wend) : std::min(path_len - (m - 1), wend - (m - 1));
    if (cmin > cmax) return out;

    // Precompute ungapped prefix/suffix arrays for every shift s_off = t_start - wstart
    // Specifically, align read[0..m-1] to w.bases[off..off+m-1] for off in [-1, wlen - m + 1].
    // Even simpler: compute directly per boundary coord (there are at most ~19 coordinates in a +-8 window!).
    double pref[160], suff_ins[160], suff_del[160];
    const char* rb = end.bases.data();
    const char* wb = w.bases.data();
    const double* lm = prof.log_match.data();
    const double* lx = prof.log_mis.data();

    for (int coord = cmin; coord <= cmax; ++coord) {
        double total = kNegInf;

        // 1. No indel: consumes m bases -> [t0, t0 + m)
        {
            int t0 = is_right ? (coord - m) : coord;
            if (t0 >= wstart && t0 + m <= wend && t0 >= 0 && t0 + m <= path_len) {
                int off = t0 - wstart;
                double s = 0.0;
                for (int i = 0; i < m; ++i) {
                    s += (rb[i] == wb[off + i]) ? lm[i] : lx[i];
                }
                total = log_add_safe(total, log_nogap + s);
            }
        }

        if (has_gap) {
            // 2. Insertion: consumes m-1 bases -> [t0, t0 + m - 1)
            int t0_ins = is_right ? (coord - (m - 1)) : coord;
            if (t0_ins >= wstart && t0_ins + (m - 1) <= wend && t0_ins >= 0 && t0_ins + (m - 1) <= path_len) {
                int off = t0_ins - wstart;
                pref[0] = 0.0;
                for (int i = 0; i < m - 1; ++i) {
                    pref[i + 1] = pref[i] + ((rb[i] == wb[off + i]) ? lm[i] : lx[i]);
                }
                suff_ins[m] = 0.0;
                for (int i = m - 1; i >= 1; --i) {
                    suff_ins[i] = suff_ins[i + 1] + ((rb[i] == wb[off + i - 1]) ? lm[i] : lx[i]);
                }
                double mx = kNegInf;
                for (int u = 1; u <= m - 2; ++u) {
                    double v = pref[u] + kLogQuarter + suff_ins[u + 1];
                    if (v > mx) mx = v;
                }
                double se = 0.0;
                for (int u = 1; u <= m - 2; ++u) {
                    double d = (pref[u] + kLogQuarter + suff_ins[u + 1]) - mx;
                    if (d > -36.0) se += std::exp(d);
                }
                total = log_add_safe(total, log_ins_w + mx + std::log(se));
            }

            // 3. Deletion: consumes m+1 bases -> [t0, t0 + m + 1)
            int t0_del = is_right ? (coord - (m + 1)) : coord;
            if (t0_del >= wstart && t0_del + (m + 1) <= wend && t0_del >= 0 && t0_del + (m + 1) <= path_len) {
                int off = t0_del - wstart;
                pref[0] = 0.0;
                for (int i = 0; i < m; ++i) {
                    pref[i + 1] = pref[i] + ((rb[i] == wb[off + i]) ? lm[i] : lx[i]);
                }
                suff_del[m] = 0.0;
                for (int i = m - 1; i >= 0; --i) {
                    suff_del[i] = suff_del[i + 1] + ((rb[i] == wb[off + i + 1]) ? lm[i] : lx[i]);
                }
                double mx = kNegInf;
                for (int d = 1; d <= m - 1; ++d) {
                    double v = pref[d] + suff_del[d];
                    if (v > mx) mx = v;
                }
                double se = 0.0;
                for (int d = 1; d <= m - 1; ++d) {
                    double df = (pref[d] + suff_del[d]) - mx;
                    if (df > -36.0) se += std::exp(df);
                }
                total = log_add_safe(total, log_del_w + mx + std::log(se));
            }
        }

        if (total > kNegInf * 0.5) {
            out.push_back({coord, total});
        }
    }
    return out;
}

} // namespace

Row extend(const Library& lib, const End& left, const End& right,
           const std::vector<Candidate>& candidates) {
    const int m = static_cast<int>(left.bases.size());
    const int min_span = 2 * m + 2;
    const ReadProfile prof_l = build_profile(left);
    const ReadProfile prof_r = build_profile(right);
    const double bg_l = prof_l.log_no_anchor_true;
    const double bg_r = prof_r.log_no_anchor_true;

    // Precompute log P(S = s) / (L_j - s + 1) helpers; cache span log-probs up to max path_len.
    int max_len = min_span;
    for (const auto& c : candidates) max_len = std::max(max_len, c.length);

    std::vector<double> raw_span_lp(max_len + 1, kNegInf);
    for (int s = min_span; s <= max_len; ++s) {
        double z1 = (static_cast<double>(s) - 0.5 - lib.mean) / lib.sd;
        double z2 = (static_cast<double>(s) + 0.5 - lib.mean) / lib.sd;
        raw_span_lp[s] = log_norm_interval(z1, z2);
    }

    Row result(candidates.size(), 0.0);
    for (size_t idx = 0; idx < candidates.size(); ++idx) {
        const auto& c = candidates[idx];
        const int L = c.length;
        // Normalization over s in [min_span, L]
        double z_lo = (static_cast<double>(min_span) - 0.5 - lib.mean) / lib.sd;
        double z_hi = (static_cast<double>(L) + 0.5 - lib.mean) / lib.sd;
        double log_norm_span = log_norm_interval(z_lo, z_hi);

        auto lscores = score_window(left, prof_l, c.left, L, lib.gap, false);
        auto rscores = score_window(right, prof_r, c.right, L, lib.gap, true);

        // Exact sum over all (a, b) with s = b - a in [min_span, L], 0 <= a <= L - s:
        // Decompose into:
        // (1) Both in windows: exact sum over lscores x rscores with s in [min_span, L]
        // (2) Left in window, right outside window (approx bg_r): for each a in lscores, sum over valid b not in rscores
        // (3) Left outside window (approx bg_l), right in window: for each b in rscores, sum over valid a not in lscores
        // (4) Both outside windows: bg_l + bg_r (total probability mass <= 1, approximately 1.0)
        // Track covered span-position weights carefully.

        double total_lp = bg_l + bg_r; // background mass (<= 1, exact mass of uncovered is ~1 when windows small)

        // Precompute log_w[s] and prefix sums of w[s] in linear space (O(1) range sum!)
        std::vector<double> log_w(L + 1, kNegInf);
        std::vector<double> pref_w(L + 2, 0.0);
        for (int s = min_span; s <= L; ++s) {
            log_w[s] = raw_span_lp[s] - log_norm_span - std::log(static_cast<double>(L - s + 1));
            double ws = (log_w[s] > -700.0) ? std::exp(log_w[s]) : 0.0;
            pref_w[s + 1] = pref_w[s] + ws;
        }
        auto sum_w_range = [&](int s_lo, int s_hi) -> double {
            s_lo = std::max(s_lo, min_span);
            s_hi = std::min(s_hi, L);
            if (s_lo > s_hi) return 0.0;
            return std::max(0.0, pref_w[s_hi + 1] - pref_w[s_lo]);
        };

        int rmin = rscores.empty() ? 1 : rscores.front().coord;
        int rmax = rscores.empty() ? 0 : rscores.back().coord;
        int lmin = lscores.empty() ? 1 : lscores.front().coord;
        int lmax = lscores.empty() ? 0 : lscores.back().coord;

        // (1) Both in windows
        for (const auto& ls : lscores) {
            for (const auto& rs : rscores) {
                int s = rs.coord - ls.coord;
                if (s < min_span || s > L) continue;
                total_lp = log_add_safe(total_lp, log_w[s] + ls.logp + rs.logp);
            }
        }

        // (2) Left in window, right outside [rmin, rmax]
        for (const auto& ls : lscores) {
            double w_all = sum_w_range(min_span, L - ls.coord);
            double w_in = (rmin <= rmax) ? sum_w_range(rmin - ls.coord, rmax - ls.coord) : 0.0;
            double w_out = w_all - w_in;
            if (w_out > 1e-300) {
                total_lp = log_add_safe(total_lp, std::log(w_out) + ls.logp + bg_r);
            }
        }

        // (3) Right in window, left outside [lmin, lmax]
        for (const auto& rs : rscores) {
            double w_all = sum_w_range(min_span, rs.coord);
            double w_in = (lmin <= lmax) ? sum_w_range(rs.coord - lmax, rs.coord - lmin) : 0.0;
            double w_out = w_all - w_in;
            if (w_out > 1e-300) {
                total_lp = log_add_safe(total_lp, std::log(w_out) + bg_l + rs.logp);
            }
        }

        result[idx] = std::max(-999999.0, std::min(999999.0, total_lp));
    }

    // Shift by max to keep comfortably inside [-1e6, 1e6]
    double mx = *std::max_element(result.begin(), result.end());
    for (double& x : result) {
        x = std::max(-999999.0, x - mx);
    }
    return result;
}
} // namespace panel
