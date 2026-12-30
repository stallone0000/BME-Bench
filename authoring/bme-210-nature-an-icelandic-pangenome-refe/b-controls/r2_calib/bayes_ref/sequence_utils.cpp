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
#include <array>
#include <cmath>
#include <limits>

namespace panel {
namespace {

constexpr double kNegInf = -1e300;
constexpr double kLogQuarter = -1.38629436111989061883;
constexpr double kInvSqrt2 = 0.70710678118654752440;
constexpr double kLogSqrt2Pi = 0.91893853320467274178;

inline double log_add_safe(double a, double b) {
    if (a <= kNegInf * 0.5) return b;
    if (b <= kNegInf * 0.5) return a;
    if (a < b) std::swap(a, b);
    double d = b - a;
    if (d < -40.0) return a;
    return a + std::log1p(std::exp(d));
}

inline double log_sum_arr(const double* v, int n) {
    if (n <= 0) return kNegInf;
    double mx = v[0];
    for (int i = 1; i < n; ++i) if (v[i] > mx) mx = v[i];
    if (mx <= kNegInf * 0.5) return kNegInf;
    double s = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = v[i] - mx;
        if (d > -40.0) s += std::exp(d);
    }
    return mx + std::log(s);
}

inline double log_normal_bin(int s, double mean, double sd) {
    double a = (s - 0.5 - mean) / sd;
    double b = (s + 0.5 - mean) / sd;
    double diff = 0.0;
    if (a >= 0.0) {
        diff = 0.5 * (std::erfc(a * kInvSqrt2) - std::erfc(b * kInvSqrt2));
    } else if (b <= 0.0) {
        diff = 0.5 * (std::erfc(-b * kInvSqrt2) - std::erfc(-a * kInvSqrt2));
    } else {
        diff = 0.5 * (std::erf(b * kInvSqrt2) - std::erf(a * kInvSqrt2));
    }
    if (diff > 1e-300) return std::log(diff);
    double z = (s - mean) / sd;
    return -0.5 * z * z - kLogSqrt2Pi - std::log(sd);
}

struct PhredTable {
    double lm[128], lmm[128];
    PhredTable() {
        for (int q = 0; q < 128; ++q) {
            double err = std::pow(10.0, -double(q) / 10.0);
            if (err >= 1.0) err = 0.999999;
            lm[q] = std::log(1.0 - err);
            lmm[q] = std::log(err / 3.0);
        }
    }
};
static const PhredTable kPhred;

struct EndTables {
    int m;
    double lm[160], lmm[160];
};

inline void fill_end_tables(const End& e, EndTables& t) {
    t.m = static_cast<int>(e.bases.size());
    for (int i = 0; i < t.m; ++i) {
        int q = static_cast<int>(static_cast<unsigned char>(e.quality[i])) - 33;
        if (q < 0) q = 0;
        if (q > 127) q = 127;
        t.lm[i] = kPhred.lm[q];
        t.lmm[i] = kPhred.lmm[q];
    }
}

int score_left_window(const End& left, const EndTables& tab, const Window& w, double gap,
                      std::pair<int, double>* out) {
    int m = tab.m;
    int wlen = static_cast<int>(w.bases.size());
    if (wlen < m - 1) return 0;

    double log_no = std::log(1.0 - gap);
    double log_ins_w = (gap > 0.0 && m >= 3) ? std::log(gap / (2.0 * (m - 2))) + kLogQuarter : kNegInf;
    double log_del_w = (gap > 0.0 && m >= 2) ? std::log(gap / (2.0 * (m - 1))) : kNegInf;

    double pref[160], suff[160], tmp[160];
    const char* rb = left.bases.data();
    const char* wb = w.bases.data();
    int nout = 0;

    for (int off = 0; off <= wlen - (m - 1); ++off) {
        double ll = kNegInf;
        int max_no = std::min(m, wlen - off);
        pref[0] = 0.0;
        for (int i = 0; i < max_no; ++i) {
            pref[i + 1] = pref[i] + (rb[i] == wb[off + i] ? tab.lm[i] : tab.lmm[i]);
        }
        if (off + m <= wlen) {
            ll = log_add_safe(ll, log_no + pref[m]);
        }
        if (gap > 0.0 && m >= 3 && off + m - 1 <= wlen) {
            suff[m] = 0.0;
            for (int i = m - 1; i >= 1; --i) {
                suff[i] = suff[i + 1] + (rb[i] == wb[off + i - 1] ? tab.lm[i] : tab.lmm[i]);
            }
            for (int k = 1; k <= m - 2; ++k) tmp[k - 1] = pref[k] + suff[k + 1];
            ll = log_add_safe(ll, log_ins_w + log_sum_arr(tmp, m - 2));
        }
        if (gap > 0.0 && m >= 2 && off + m + 1 <= wlen) {
            suff[m] = 0.0;
            for (int i = m - 1; i >= 1; --i) {
                suff[i] = suff[i + 1] + (rb[i] == wb[off + i + 1] ? tab.lm[i] : tab.lmm[i]);
            }
            for (int d = 1; d <= m - 1; ++d) tmp[d - 1] = pref[d] + suff[d];
            ll = log_add_safe(ll, log_del_w + log_sum_arr(tmp, m - 1));
        }
        if (ll > kNegInf * 0.5) out[nout++] = {w.start + off, ll};
    }
    return nout;
}

int score_right_window(const End& right, const EndTables& tab, const Window& w, double gap,
                       std::pair<int, double>* out) {
    int m = tab.m;
    int wlen = static_cast<int>(w.bases.size());
    if (wlen < m - 1) return 0;

    double log_no = std::log(1.0 - gap);
    double log_ins_w = (gap > 0.0 && m >= 3) ? std::log(gap / (2.0 * (m - 2))) + kLogQuarter : kNegInf;
    double log_del_w = (gap > 0.0 && m >= 2) ? std::log(gap / (2.0 * (m - 1))) : kNegInf;

    double suff[160], pref[160], tmp[160];
    const char* rb = right.bases.data();
    const char* wb = w.bases.data();
    int nout = 0;

    for (int r_off = m - 1; r_off <= wlen; ++r_off) {
        double ll = kNegInf;
        int min_i = std::max(0, m - r_off);
        suff[m] = 0.0;
        for (int i = m - 1; i >= min_i; --i) {
            suff[i] = suff[i + 1] + (rb[i] == wb[r_off - m + i] ? tab.lm[i] : tab.lmm[i]);
        }
        if (r_off >= m) {
            ll = log_add_safe(ll, log_no + suff[0]);
        }
        if (gap > 0.0 && m >= 3 && r_off >= m - 1) {
            pref[0] = 0.0;
            for (int i = 0; i < m - 1; ++i) {
                pref[i + 1] = pref[i] + (rb[i] == wb[r_off - m + 1 + i] ? tab.lm[i] : tab.lmm[i]);
            }
            for (int k = 1; k <= m - 2; ++k) tmp[k - 1] = pref[k] + suff[k + 1];
            ll = log_add_safe(ll, log_ins_w + log_sum_arr(tmp, m - 2));
        }
        if (gap > 0.0 && m >= 2 && r_off >= m + 1) {
            pref[0] = 0.0;
            for (int i = 0; i < m - 1; ++i) {
                pref[i + 1] = pref[i] + (rb[i] == wb[r_off - m - 1 + i] ? tab.lm[i] : tab.lmm[i]);
            }
            for (int k = 1; k <= m - 1; ++k) tmp[k - 1] = pref[k] + suff[k];
            ll = log_add_safe(ll, log_del_w + log_sum_arr(tmp, m - 1));
        }
        if (ll > kNegInf * 0.5) out[nout++] = {w.start + r_off, ll};
    }
    return nout;
}

} // namespace

Row extend(const Library& lib, const End& left, const End& right,
           const std::vector<Candidate>& candidates) {
    int k = static_cast<int>(candidates.size());
    EndTables t_left, t_right;
    fill_end_tables(left, t_left);
    fill_end_tables(right, t_right);
    int m = t_left.m;
    int min_span = 2 * m + 2;
    double bg_mate = m * kLogQuarter;

    int max_plen = 0;
    for (int j = 0; j < k; ++j) if (candidates[j].length > max_plen) max_plen = candidates[j].length;

    // Precompute log_normal_bin once for all s in [min_span, max_plen]
    double lbin[910];
    double lpref_sum[910];
    if (max_plen >= min_span) {
        double run = kNegInf;
        for (int s = min_span; s <= max_plen; ++s) {
            lbin[s] = log_normal_bin(s, lib.mean, lib.sd);
            run = log_add_safe(run, lbin[s]);
            lpref_sum[s] = run;
        }
    }

    static double log_int[910];
    static bool log_init = false;
    if (!log_init) {
        for (int i = 1; i < 910; ++i) log_int[i] = std::log(double(i));
        log_init = true;
    }

    std::pair<int, double> lvec[32], rvec[32];
    Row scores(k, kNegInf);

    for (int j = 0; j < k; ++j) {
        int plen = candidates[j].length;
        if (plen < min_span) {
            scores[j] = 2.0 * bg_mate;
            continue;
        }
        double lnorm = lpref_sum[plen];
        int nl = score_left_window(left, t_left, candidates[j].left, lib.gap, lvec);
        int nr = score_right_window(right, t_right, candidates[j].right, lib.gap, rvec);

        double total = kNegInf;
        if (nl > 0 && nr > 0) {
            for (int a = 0; a < nl; ++a) {
                int pos = lvec[a].first;
                if (pos < 0 || pos + min_span > plen) continue;
                double ll = lvec[a].second;
                for (int b = 0; b < nr; ++b) {
                    int R = rvec[b].first;
                    int S = R - pos;
                    if (S >= min_span && S <= plen && R <= plen) {
                        double lp = lbin[S] - lnorm - log_int[plen - S + 1];
                        total = log_add_safe(total, lp + ll + rvec[b].second);
                    }
                }
            }
        }
        if (total <= kNegInf * 0.5) {
            double fb = kNegInf;
            for (int a = 0; a < nl; ++a) {
                int pos = lvec[a].first;
                if (pos < 0 || pos + min_span > plen) continue;
                int max_s = plen - pos;
                double sp = kNegInf;
                for (int s = min_span; s <= max_s; ++s) {
                    sp = log_add_safe(sp, lbin[s] - lnorm - log_int[plen - s + 1]);
                }
                fb = log_add_safe(fb, sp + lvec[a].second + bg_mate);
            }
            for (int b = 0; b < nr; ++b) {
                int R = rvec[b].first;
                if (R < min_span || R > plen) continue;
                int max_s = R;
                double sp = kNegInf;
                for (int s = min_span; s <= max_s; ++s) {
                    sp = log_add_safe(sp, lbin[s] - lnorm - log_int[plen - s + 1]);
                }
                fb = log_add_safe(fb, sp + rvec[b].second + bg_mate);
            }
            if (fb <= kNegInf * 0.5) fb = 2.0 * bg_mate;
            total = fb;
        }
        scores[j] = total;
    }

    double mx = *std::max_element(scores.begin(), scores.end());
    if (!std::isfinite(mx)) {
        std::fill(scores.begin(), scores.end(), 0.0);
        return scores;
    }
    for (double& x : scores) {
        x -= mx;
        if (!std::isfinite(x) || x < -1e6) x = -1e6;
        if (x > 1e6) x = 1e6;
    }
    return scores;
}

} // namespace panel
