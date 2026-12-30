#include <algorithm>
#include <cmath>
#include <vector>

namespace panel {
namespace {
constexpr double kNegInf = -1e300;
constexpr double kLogQuarter = -1.3862943611198906;
constexpr double kInvSqrt2 = 0.707106781186547524400844362104849;

inline double log_add_safe(double a, double b) {
    if (a <= kNegInf * 0.5) return b;
    if (b <= kNegInf * 0.5) return a;
    if (a < b) std::swap(a, b);
    return a + std::log1p(std::exp(b - a));
}

double log_norm_interval(double z1, double z2) {
    double p = 0.0;
    if (z1 >= 0.0) p = 0.5 * (std::erfc(z1 * kInvSqrt2) - std::erfc(z2 * kInvSqrt2));
    else if (z2 <= 0.0) p = 0.5 * (std::erfc(-z2 * kInvSqrt2) - std::erfc(-z1 * kInvSqrt2));
    else p = 0.5 * (std::erf(z2 * kInvSqrt2) - std::erf(z1 * kInvSqrt2));
    return (p > 0.0) ? std::log(p) : (-0.5 * 0.25 * (z1 + z2) * (z1 + z2) - 5.0);
}
} // namespace

// Strong ungapped Stage 1: Phred-weighted window scan + exact insert size, NO indel model
Row extend(const Library& lib, const End& left, const End& right,
           const std::vector<Candidate>& candidates) {
    const int m = static_cast<int>(left.bases.size());
    const int min_span = 2 * m + 2;
    std::vector<double> lm_l(m), lx_l(m), lm_r(m), lx_r(m);
    for (int i = 0; i < m; ++i) {
        double el = std::pow(10.0, -(static_cast<unsigned char>(left.quality[i]) - 33) / 10.0);
        double er = std::pow(10.0, -(static_cast<unsigned char>(right.quality[i]) - 33) / 10.0);
        lm_l[i] = std::log(1.0 - el); lx_l[i] = std::log(el / 3.0);
        lm_r[i] = std::log(1.0 - er); lx_r[i] = std::log(er / 3.0);
    }
    const double bg = m * kLogQuarter;
    int max_len = min_span;
    for (const auto& c : candidates) max_len = std::max(max_len, c.length);
    std::vector<double> raw_s(max_len + 1, kNegInf);
    for (int s = min_span; s <= max_len; ++s) {
        raw_s[s] = log_norm_interval((s - 0.5 - lib.mean) / lib.sd, (s + 0.5 - lib.mean) / lib.sd);
    }

    Row res(candidates.size(), 0.0);
    for (size_t idx = 0; idx < candidates.size(); ++idx) {
        const auto& c = candidates[idx];
        int L = c.length;
        double lnorm = log_norm_interval((min_span - 0.5 - lib.mean) / lib.sd, (L + 0.5 - lib.mean) / lib.sd);

        std::vector<std::pair<int, double>> ls, rs;
        if (!c.left.bases.empty()) {
            int wl = static_cast<int>(c.left.bases.size());
            for (int off = 0; off + m <= wl; ++off) {
                double s = 0.0;
                for (int i = 0; i < m; ++i)
                    s += (left.bases[i] == c.left.bases[off + i]) ? lm_l[i] : lx_l[i];
                ls.push_back({c.left.start + off, s});
            }
        }
        if (!c.right.bases.empty()) {
            int wr = static_cast<int>(c.right.bases.size());
            for (int off = 0; off + m <= wr; ++off) {
                double s = 0.0;
                for (int i = 0; i < m; ++i)
                    s += (right.bases[i] == c.right.bases[off + i]) ? lm_r[i] : lx_r[i];
                rs.push_back({c.right.start + off + m, s});
            }
        }

        double tot = 2.0 * bg;
        for (auto [a, la] : ls) {
            for (auto [b, rb] : rs) {
                int s = b - a;
                if (s < min_span || s > L) continue;
                tot = log_add_safe(tot, raw_s[s] - lnorm - std::log(double(L - s + 1)) + la + rb);
            }
        }
        for (auto [a, la] : ls) tot = log_add_safe(tot, la + bg - std::log(double(L)));
        for (auto [b, rb] : rs) tot = log_add_safe(tot, bg + rb - std::log(double(L)));
        res[idx] = tot;
    }
    double mx = *std::max_element(res.begin(), res.end());
    for (double& x : res) x = std::max(-999999.0, x - mx);
    return res;
}
} // namespace panel
