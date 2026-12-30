/*!
 * @file sequence_utils.hpp
 * @brief Implements various functions for operating on sequences.
 */

#include "sequence_utils.hpp"

#include <algorithm>
#include <string>
#include <string_view>
#include <vector>



namespace panel
{
template <typename Tstring>
std::string get_reverse_complement(Tstring const & fwd)
{
  std::string rev(fwd.size(), '\0');
  std::transform(fwd.rbegin(), fwd.rend(), rev.begin(),
                 complement); // reverse complement
  return rev;
}

template <typename Tstring1, typename Tstring2>
int count_prefix_mismatches(Tstring1 const & s1, Tstring2 const & s2)
{
  int const min_size = std::min(s1.size(), s2.size());
  int count{0};

  for (int i{0}; i < min_size; ++i)
    count += (s1[i] != s2[i] && isACGT(s1[i]) && isACGT(s2[i]));

  return count;
}

template <typename Tstring1, typename Tstring2>
int count_prefix_mismatches_s2rev(Tstring1 const & s1, Tstring2 const & s2)
{
  int const min_size = std::min(s1.size(), s2.size());
  int count{0};

  for (int i{0}; i < min_size; ++i)
  {
    int j = s2.size() - 1 - i;
    count += (s1[i] != complement(s2[j]) && isACGT(s1[i]) && isACGT(s2[j]));
  }

  return count;
}

template std::string get_reverse_complement<std::string>(std::string const & fwd);
template std::string get_reverse_complement<std::string_view>(std::string_view const & fwd);

template int count_prefix_mismatches(std::string const & s1, std::string const & s2);
template int count_prefix_mismatches(std::string_view const & s1, std::string const & s2);
template int count_prefix_mismatches(std::string const & s1, std::string_view const & s2);
template int count_prefix_mismatches(std::string_view const & s1, std::string_view const & s2);

template int count_prefix_mismatches_s2rev(std::string const & s1, std::string const & s2);
template int count_prefix_mismatches_s2rev(std::string_view const & s1, std::string const & s2);
template int count_prefix_mismatches_s2rev(std::string const & s1, std::string_view const & s2);
template int count_prefix_mismatches_s2rev(std::string_view const & s1, std::string_view const & s2);
} // namespace panel

#include "kernel.hpp"
#include <cmath>
#include <limits>

namespace panel {
namespace {

constexpr double kNegInf = -1e300;
constexpr double kLogQuarter = -1.3862943611198906188;
constexpr double kInvSqrt2 = 0.70710678118654752440;
constexpr double kLogSqrt2Pi = 0.91893853320467274178;

inline double lse2(double a, double b) {
    if (a <= kNegInf * 0.5) return b;
    if (b <= kNegInf * 0.5) return a;
    return a > b ? a + std::log1p(std::exp(b - a)) : b + std::log1p(std::exp(a - b));
}

// Compute log(Phi(z2) - Phi(z1)) for z2 > z1 accurately even in deep tails.
inline double log_norm_interval(double z1, double z2) {
    if (z1 < 0.0 && z2 > 0.0) {
        double p = 0.5 * (std::erf(z2 * kInvSqrt2) - std::erf(z1 * kInvSqrt2));
        return p > 0.0 ? std::log(p) : kNegInf;
    }
    if (z2 <= 0.0) {
        double a = -z2, b = -z1; // 0 <= a < b
        z1 = a; z2 = b;
    }
    // Now 0 <= z1 < z2
    if (z1 < 6.0) {
        double p = 0.5 * (std::erfc(z1 * kInvSqrt2) - std::erfc(z2 * kInvSqrt2));
        if (p > 1e-300) return std::log(p);
    }
    // Tail approximation using log-density midpoint + width correction via Mills ratio
    // Phi(z2) - Phi(z1) = phi(z1)/z1 * (1 - ...) - phi(z2)/z2 * ...
    // Better: exact integral over [z1, z2] via 3-point Simpson on exp(-(z^2 - z1^2)/2)
    double dz = z2 - z1;
    double zm = 0.5 * (z1 + z2);
    double f0 = 1.0;
    double fm = std::exp(-0.5 * (zm * zm - z1 * z1));
    double f1 = std::exp(-0.5 * (z2 * z2 - z1 * z1));
    double integral = (dz / 6.0) * (f0 + 4.0 * fm + f1);
    return -0.5 * z1 * z1 - kLogSqrt2Pi + std::log(integral);
}

struct ReadProfile {
    int m;
    std::string_view bases;
    std::vector<double> log_match;
    std::vector<double> log_mis;
};

ReadProfile build_profile(const End& end) {
    ReadProfile rp;
    rp.m = static_cast<int>(end.bases.size());
    rp.bases = end.bases;
    rp.log_match.resize(rp.m);
    rp.log_mis.resize(rp.m);
    for (int i = 0; i < rp.m; ++i) {
        int q = static_cast<int>(static_cast<unsigned char>(end.quality[i])) - 33;
        double e = std::pow(10.0, -static_cast<double>(q) / 10.0);
        if (e >= 1.0) e = 1.0 - 1e-12;
        if (e <= 0.0) e = 1e-12;
        rp.log_match[i] = std::log(1.0 - e);
        rp.log_mis[i] = std::log(e / 3.0);
    }
    return rp;
}

// Compute log P(end | template starting at absolute coordinate s) for left end
// or ending at absolute coordinate e (exclusive) for right end.
double score_end_at(const ReadProfile& rp, const Window& w, int anchor_pos, bool is_right,
                    int path_len, double gap, double log_1mgap, double log_ins_coef, double log_del_coef) {
    int m = rp.m;
    int w_start = w.start;
    int w_end = w.start + static_cast<int>(w.bases.size());
    const char* wb = w.bases.data();
    const char* rb = rp.bases.data();
    const double* lm = rp.log_match.data();
    const double* lx = rp.log_mis.data();

    double ans = kNegInf;

    // 1) No indel: consumes m bases
    int t0_no = is_right ? (anchor_pos - m) : anchor_pos;
    if (t0_no >= 0 && t0_no + m <= path_len && t0_no >= w_start && t0_no + m <= w_end) {
        double s = 0.0;
        const char* tb = wb + (t0_no - w_start);
        for (int i = 0; i < m; ++i) s += (rb[i] == tb[i]) ? lm[i] : lx[i];
        ans = lse2(ans, log_1mgap + s);
    }

    if (gap > 0.0) {
        // 2) Insertion: consumes m-1 bases, inserted base at output index k in [1..m-2]
        int t0_ins = is_right ? (anchor_pos - (m - 1)) : anchor_pos;
        if (m >= 3 && t0_ins >= 0 && t0_ins + (m - 1) <= path_len &&
            t0_ins >= w_start && t0_ins + (m - 1) <= w_end) {
            const char* tb = wb + (t0_ins - w_start);
            static thread_local std::vector<double> suff;
            static thread_local std::vector<double> vals;
            suff.assign(m + 1, 0.0);
            for (int i = m - 1; i >= 2; --i) {
                suff[i] = suff[i + 1] + ((rb[i] == tb[i - 1]) ? lm[i] : lx[i]);
            }
            vals.resize(m - 2);
            double pref = 0.0;
            double mx = kNegInf;
            for (int k = 1; k <= m - 2; ++k) {
                pref += (rb[k - 1] == tb[k - 1]) ? lm[k - 1] : lx[k - 1];
                double val = pref + kLogQuarter + suff[k + 1];
                vals[k - 1] = val;
                if (val > mx) mx = val;
            }
            double se = 0.0;
            for (double v : vals) {
                double d = v - mx;
                if (d > -40.0) se += std::exp(d);
            }
            double ins_sum = mx + std::log(se);
            ans = lse2(ans, log_ins_coef + ins_sum);
        }

        // 3) Deletion: consumes m+1 bases, skipped template offset k in [1..m-1]
        int t0_del = is_right ? (anchor_pos - (m + 1)) : anchor_pos;
        if (m >= 2 && t0_del >= 0 && t0_del + (m + 1) <= path_len &&
            t0_del >= w_start && t0_del + (m + 1) <= w_end) {
            const char* tb = wb + (t0_del - w_start);
            static thread_local std::vector<double> suff;
            static thread_local std::vector<double> vals;
            suff.assign(m + 1, 0.0);
            for (int i = m - 1; i >= 1; --i) {
                suff[i] = suff[i + 1] + ((rb[i] == tb[i + 1]) ? lm[i] : lx[i]);
            }
            vals.resize(m - 1);
            double pref = 0.0;
            double mx = kNegInf;
            for (int k = 1; k <= m - 1; ++k) {
                pref += (rb[k - 1] == tb[k - 1]) ? lm[k - 1] : lx[k - 1];
                double val = pref + suff[k];
                vals[k - 1] = val;
                if (val > mx) mx = val;
            }
            double se = 0.0;
            for (double v : vals) {
                double d = v - mx;
                if (d > -40.0) se += std::exp(d);
            }
            double del_sum = mx + std::log(se);
            ans = lse2(ans, log_del_coef + del_sum);
        }
    }

    return ans;
}

} // namespace

Row extend(const Library& lib, const End& left, const End& right,
           const std::vector<Candidate>& candidates) {
    ReadProfile lp = build_profile(left);
    ReadProfile rp = build_profile(right);
    int m = lp.m;
    int min_span = 2 * m + 2;
    int max_len = min_span;
    for (const auto& c : candidates) {
        if (c.length > max_len) max_len = c.length;
    }

    // Precompute unnormalized log P(span = S) for S in [min_span, max_len]
    std::vector<double> log_span_raw(max_len + 1, kNegInf);
    for (int s = min_span; s <= max_len; ++s) {
        double z1 = (static_cast<double>(s) - 0.5 - lib.mean) / lib.sd;
        double z2 = (static_cast<double>(s) + 0.5 - lib.mean) / lib.sd;
        log_span_raw[s] = log_norm_interval(z1, z2);
    }

    // Prefix log-sum-exp for truncated normal denominator per path length
    std::vector<double> log_norm_Z(max_len + 1, kNegInf);
    double acc = kNegInf;
    for (int s = min_span; s <= max_len; ++s) {
        acc = lse2(acc, log_span_raw[s]);
        log_norm_Z[s] = acc;
    }

    const double log_1mgap = std::log(1.0 - lib.gap);
    const double log_ins_coef = (lib.gap > 0.0 && m >= 3) ? (std::log(0.5 * lib.gap) - std::log(static_cast<double>(m - 2))) : kNegInf;
    const double log_del_coef = (lib.gap > 0.0 && m >= 2) ? (std::log(0.5 * lib.gap) - std::log(static_cast<double>(m - 1))) : kNegInf;

    const double bg_end = static_cast<double>(m) * kLogQuarter;

    Row result(candidates.size(), 0.0);
    double max_score = kNegInf;

    for (size_t idx = 0; idx < candidates.size(); ++idx) {
        const auto& c = candidates[idx];
        int P = c.length;
        double logZ = log_norm_Z[P];

        bool hasL = !c.left.bases.empty();
        bool hasR = !c.right.bases.empty();

        std::vector<std::pair<int, double>> left_scores;
        if (hasL) {
            int s_lo = std::max(0, c.left.start);
            int s_hi = std::min(P - min_span, c.left.start + static_cast<int>(c.left.bases.size()) - (m - 1));
            for (int s = s_lo; s <= s_hi; ++s) {
                double sc = score_end_at(lp, c.left, s, false, P, lib.gap, log_1mgap, log_ins_coef, log_del_coef);
                if (sc > kNegInf * 0.5) left_scores.emplace_back(s, sc);
            }
        }

        std::vector<std::pair<int, double>> right_scores;
        if (hasR) {
            int e_lo = std::max(min_span, c.right.start + (m - 1));
            int e_hi = std::min(P, c.right.start + static_cast<int>(c.right.bases.size()));
            for (int e = e_lo; e <= e_hi; ++e) {
                double sc = score_end_at(rp, c.right, e, true, P, lib.gap, log_1mgap, log_ins_coef, log_del_coef);
                if (sc > kNegInf * 0.5) right_scores.emplace_back(e, sc);
            }
        }

        double total = kNegInf;

        // 1) Both ends in window
        for (const auto& [s, sl] : left_scores) {
            for (const auto& [e, sr] : right_scores) {
                int span = e - s;
                if (span < min_span || span > P) continue;
                double log_prior = (log_span_raw[span] - logZ) - std::log(static_cast<double>(P - span + 1));
                total = lse2(total, log_prior + sl + sr);
            }
        }

        // 2 & 3) Precompute prefix log-sum-exp of (log_span_raw[span] - logZ - log(P - span + 1))
        // for span in [min_span, max_span] -> O(P) once only if needed!
        if (!left_scores.empty() || !right_scores.empty()) {
            static thread_local std::vector<double> pref_lp;
            pref_lp.assign(P + 1, kNegInf);
            double pacc = kNegInf;
            for (int span = min_span; span <= P; ++span) {
                double lp_val = (log_span_raw[span] - logZ) - std::log(static_cast<double>(P - span + 1));
                pacc = lse2(pacc, lp_val);
                pref_lp[span] = pacc;
            }
            if (!left_scores.empty()) {
                double r_bg = hasR ? (bg_end - 3.0) : bg_end;
                for (const auto& [s, sl] : left_scores) {
                    int max_span = P - s;
                    if (max_span >= min_span) total = lse2(total, sl + r_bg + pref_lp[max_span]);
                }
            }
            if (!right_scores.empty()) {
                double l_bg = hasL ? (bg_end - 3.0) : bg_end;
                for (const auto& [e, sr] : right_scores) {
                    int max_span = e;
                    if (max_span >= min_span) total = lse2(total, l_bg + sr + pref_lp[max_span]);
                }
            }
        }

        // 4) Neither end in window fallback
        double both_bg = (hasL ? (bg_end - 3.0) : bg_end) + (hasR ? (bg_end - 3.0) : bg_end);
        total = lse2(total, both_bg);

        result[idx] = total;
        if (total > max_score) max_score = total;
    }

    for (double& x : result) {
        x -= max_score;
        if (!std::isfinite(x) || x < -9e5) x = -9e5;
        if (x > 9e5) x = 9e5;
    }
    return result;
}
} // namespace panel
