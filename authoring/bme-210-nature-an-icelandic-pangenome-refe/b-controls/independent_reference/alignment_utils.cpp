#include <algorithm> // std::max_element
#include <cassert>
#include <cmath> // std::exp, std::log1p
#include <cstdint>
#include <limits>
#include <vector>

namespace panel
{
double add_log(double const x, double const y)
{
  assert(not std::isinf(x));
  assert(not std::isinf(y));

  return x > y ? x + std::log1p(std::exp(y - x)) : y + std::log1p(std::exp(x - y));
}

void add_log_ref(double & x, double const y)
{
  assert(not std::isinf(x));
  assert(not std::isinf(y));

  x = x > y ? x + std::log1p(std::exp(y - x)) : y + std::log1p(std::exp(x - y));
}

template <typename T>
double log_sum(std::vector<T> const & vals)
{
  assert(vals.size() > 0);
  auto max_it = std::max_element(vals.begin(), vals.end());
  double sum_exp{0.0};

  for (auto it = vals.begin(); it != vals.end(); ++it)
  {
    if (it == max_it)
      continue;

    sum_exp += std::exp(*it - *max_it);
  }

  return *max_it + std::log1p(sum_exp);
}

template <typename T>
double log_sum_base(std::vector<T> const & vals, double const base)
{
  assert(vals.size() > 0);

  if (base >= 0)
  {
    auto max_it = std::max_element(vals.begin(), vals.end());
    double sum_exp{0.0};

    for (auto it = vals.begin(); it != vals.end(); ++it)
    {
      if (it == max_it)
        continue;

      sum_exp += std::exp(static_cast<double>(*it) * base - static_cast<double>(*max_it) * base);
    }

    return static_cast<double>(*max_it) * base + std::log1p(sum_exp);
  }
  else
  {
    auto max_it = std::min_element(vals.begin(), vals.end());
    double sum_exp{0.0};

    for (auto it = vals.begin(); it != vals.end(); ++it)
    {
      if (it == max_it)
        continue;

      sum_exp += std::exp(static_cast<double>(*it) * base - static_cast<double>(*max_it) * base);
    }

    return static_cast<double>(*max_it) * base + std::log1p(sum_exp);
  }
}

template <typename T>
double log_sum_max_first(std::vector<T> const & vals)
{
  assert(vals.size() > 0);
  assert(vals.begin() == std::max_element(vals.begin(), vals.end()));

  double sum_exp{0.0};

  for (int i{1}; i < static_cast<int>(vals.size()); ++i)
    sum_exp += std::exp(vals[i] - vals[0]);

  return vals[0] + std::log1p(sum_exp);
}

double subtract_log(double const x, double const y)
{
  assert(y <= x);
  assert(not std::isinf(y));
  return x + std::log1p(-std::exp(y - x));
}

double phred_to_prob(double const phred)
{
  return std::pow(10.0, -phred / 10.0);
}

double prob_to_phred(double prob_error)
{
  return -10.0 * std::log10(prob_error);
}

template double log_sum(std::vector<double> const & vals);
template double log_sum(std::vector<float> const & vals);
template double log_sum(std::vector<int> const & vals);
template double log_sum(std::vector<int64_t> const & vals);

template double log_sum_max_first(std::vector<double> const & vals);

template double log_sum_base(std::vector<double> const & vals, double base);
template double log_sum_base(std::vector<uint8_t> const & vals, double base);
} // namespace panel

#include "kernel.hpp"
#include <array>
#include <numeric>

namespace panel {
namespace {

struct PartCache {
    int begin, count, member;
    double coll;
    std::vector<double> a;       // K
    std::vector<double> S;       // K (scaled)
    std::vector<double> D;       // K * K (scaled by same factor as S)
    // M[t * K * K + j0 * K + j1] = alpha_t(0; j0, j1) * beta_t(0; j0, j1) (scaled by same factor)
    std::vector<double> M;
    std::vector<double> aS;      // a[j] * S[j]
    std::vector<double> aaD;     // a[j0] * a[j1] * D[j0*K + j1]
    bool has_doublet;
};

PartCache build_part_cache(const Family& fam, const Partition& p, int K) {
    PartCache pc;
    pc.begin = p.begin;
    pc.count = p.count;
    pc.member = fam.member[p.begin];
    pc.coll = p.collision;
    pc.a = p.capture;
    pc.has_doublet = (p.collision > 0.0);

    int cnt = p.count;
    // Scale each fragment's evidence row so max is 1.0 (avoid underflow for cnt <= 16)
    std::vector<std::vector<double>> E(cnt, std::vector<double>(K));
    for (int t = 0; t < cnt; ++t) {
        const Row& row = fam.evidence[p.begin + t];
        double mx = 0.0;
        for (int j = 0; j < K; ++j) if (row[j] > mx) mx = row[j];
        if (mx <= 0.0) {
            for (int j = 0; j < K; ++j) E[t][j] = 1.0;
        } else {
            double inv = 1.0 / mx;
            for (int j = 0; j < K; ++j) E[t][j] = row[j] * inv;
        }
    }

    pc.S.assign(K, 1.0);
    for (int j = 0; j < K; ++j) {
        double prod = 1.0;
        for (int t = 0; t < cnt; ++t) prod *= E[t][j];
        pc.S[j] = prod;
    }

    pc.aS.resize(K);
    for (int j = 0; j < K; ++j) pc.aS[j] = pc.a[j] * pc.S[j];

    if (pc.has_doublet) {
        pc.D.assign(K * K, 0.0);
        pc.M.assign(cnt * K * K, 0.0);
        std::vector<double> f0(cnt), f1(cnt), b0(cnt), b1(cnt);

        for (int j0 = 0; j0 < K; ++j0) {
            pc.D[j0 * K + j0] = pc.S[j0];
            for (int t = 0; t < cnt; ++t) {
                pc.M[t * K * K + j0 * K + j0] = 0.5 * pc.S[j0];
            }
            for (int j1 = j0 + 1; j1 < K; ++j1) {
                f0[0] = 0.5 * E[0][j0];
                f1[0] = 0.5 * E[0][j1];
                for (int t = 1; t < cnt; ++t) {
                    double u = p.switch_prob[t - 1];
                    double v = 1.0 - u;
                    f0[t] = (f0[t - 1] * v + f1[t - 1] * u) * E[t][j0];
                    f1[t] = (f1[t - 1] * v + f0[t - 1] * u) * E[t][j1];
                }
                double tot = f0[cnt - 1] + f1[cnt - 1];
                pc.D[j0 * K + j1] = tot;
                pc.D[j1 * K + j0] = tot;

                b0[cnt - 1] = 1.0;
                b1[cnt - 1] = 1.0;
                for (int t = cnt - 2; t >= 0; --t) {
                    double u = p.switch_prob[t];
                    double v = 1.0 - u;
                    double nb0 = v * E[t + 1][j0] * b0[t + 1] + u * E[t + 1][j1] * b1[t + 1];
                    double nb1 = u * E[t + 1][j0] * b0[t + 1] + v * E[t + 1][j1] * b1[t + 1];
                    b0[t] = nb0;
                    b1[t] = nb1;
                }
                for (int t = 0; t < cnt; ++t) {
                    pc.M[t * K * K + j0 * K + j1] = f0[t] * b0[t];
                    pc.M[t * K * K + j1 * K + j0] = f1[t] * b1[t];
                }
            }
        }
        pc.aaD.resize(K * K);
        for (int j0 = 0; j0 < K; ++j0) {
            for (int j1 = 0; j1 < K; ++j1) {
                pc.aaD[j0 * K + j1] = pc.a[j0] * pc.a[j1] * pc.D[j0 * K + j1];
            }
        }
    }
    return pc;
}

} // namespace

Calls resolve(const Family& family) {
    const int L = family.loci;
    const int H = family.h;
    const int K = L * H;
    const int N = static_cast<int>(family.evidence.size());
    const int U = H * (H + 1) / 2;

    // Normalize per-locus frequencies
    std::vector<double> freq(K);
    for (int l = 0; l < L; ++l) {
        double s = 0.0;
        for (int h = 0; h < H; ++h) s += family.frequency[l * H + h];
        for (int h = 0; h < H; ++h) freq[l * H + h] = family.frequency[l * H + h] / s;
    }

    // Build unordered genotype index map: (h1, h2) -> u in [0..U-1]
    std::vector<int> pair_to_u(H * H);
    std::vector<std::pair<int, int>> u_to_pair(U);
    {
        int idx = 0;
        for (int a = 0; a < H; ++a) {
            for (int b = a; b < H; ++b) {
                u_to_pair[idx] = {a, b};
                pair_to_u[a * H + b] = idx;
                pair_to_u[b * H + a] = idx;
                ++idx;
            }
        }
    }

    int U_pow = 1;
    int H_pow = 1;
    for (int l = 0; l < L; ++l) {
        U_pow *= U;
        H_pow *= H;
    }

    // Build partition caches grouped by member
    std::vector<PartCache> parts;
    parts.reserve(family.partitions.size());
    std::array<std::vector<int>, 3> mem_parts;
    for (const auto& p : family.partitions) {
        int pid = static_cast<int>(parts.size());
        parts.push_back(build_part_cache(family, p, K));
        mem_parts[parts.back().member].push_back(pid);
    }

    // Precompute column copies for each member joint unordered genotype u_idx in [0..U_pow-1]
    // Each u_idx has exactly 2*L copies: cols[u_idx * 2L + 0..2L-1]
    std::vector<int> u_cols(U_pow * 2 * L);
    for (int u_idx = 0; u_idx < U_pow; ++u_idx) {
        int tmp = u_idx;
        for (int l = L - 1; l >= 0; --l) {
            int ul = tmp % U;
            tmp /= U;
            u_cols[u_idx * 2 * L + 2 * l]     = l * H + u_to_pair[ul].first;
            u_cols[u_idx * 2 * L + 2 * l + 1] = l * H + u_to_pair[ul].second;
        }
    }

    // Compute exact member log-likelihood LL[m][u_idx] for m in {0,1,2}
    std::array<std::vector<double>, 3> LL;
    std::array<double, 3> max_LL{-1e300, -1e300, -1e300};
    for (int m = 0; m < 3; ++m) {
        LL[m].assign(U_pow, 0.0);
        const auto& pids = mem_parts[m];
        for (int u_idx = 0; u_idx < U_pow; ++u_idx) {
            const int* cols = &u_cols[u_idx * 2 * L];
            double ll = 0.0;
            bool impossible = false;
            for (int pid : pids) {
                const auto& pc = parts[pid];
                double Z = 0.0;
                double A = 0.0;
                for (int r = 0; r < 2 * L; ++r) {
                    int c = cols[r];
                    Z += pc.a[c];
                    A += pc.aS[c];
                }
                double Lp = (1.0 - pc.coll) * (A / Z);
                if (pc.has_doublet) {
                    double B = 0.0;
                    const double* aaD = pc.aaD.data();
                    for (int r0 = 0; r0 < 2 * L; ++r0) {
                        int c0 = cols[r0];
                        B += aaD[c0 * K + c0];
                        const double* row_aaD = aaD + c0 * K;
                        for (int r1 = r0 + 1; r1 < 2 * L; ++r1) {
                            B += 2.0 * row_aaD[cols[r1]];
                        }
                    }
                    Lp += pc.coll * (B / (Z * Z));
                }
                if (Lp <= 0.0) {
                    impossible = true;
                    break;
                }
                ll += std::log(Lp);
            }
            if (impossible) ll = -1e300;
            LL[m][u_idx] = ll;
            if (ll > max_LL[m]) max_LL[m] = ll;
        }
    }

    // Exp-shifted member likelihoods
    std::array<std::vector<double>, 3> expL;
    for (int m = 0; m < 3; ++m) {
        expL[m].resize(U_pow);
        for (int u = 0; u < U_pow; ++u) {
            double d = LL[m][u] - max_LL[m];
            expL[m][u] = (d < -700.0) ? 0.0 : std::exp(d);
        }
    }

    // Precompute prior(h_vec) and locus alleles for all h_idx in [0..H_pow-1]
    std::vector<double> h_prior(H_pow, 1.0);
    std::vector<int> h_alleles(H_pow * L);
    for (int h_idx = 0; h_idx < H_pow; ++h_idx) {
        int tmp = h_idx;
        double pr = 1.0;
        for (int l = L - 1; l >= 0; --l) {
            int hl = tmp % H;
            tmp /= H;
            h_alleles[h_idx * L + l] = hl;
            pr *= freq[l * H + hl];
        }
        h_prior[h_idx] = pr;
    }

    // Precompute mapping combine_u[h1 * H_pow + h2] -> u_idx in [0..U_pow-1]
    std::vector<int> combine_u(H_pow * H_pow);
    for (int h1 = 0; h1 < H_pow; ++h1) {
        const int* a1 = &h_alleles[h1 * L];
        for (int h2 = 0; h2 < H_pow; ++h2) {
            const int* a2 = &h_alleles[h2 * L];
            int u_idx = 0;
            for (int l = 0; l < L; ++l) {
                u_idx = u_idx * U + pair_to_u[a1[l] * H + a2[l]];
            }
            combine_u[h1 * H_pow + h2] = u_idx;
        }
    }

    // Marginalize remaining copies r0 and r1 exactly
    std::vector<double> F0(H_pow, 0.0), F1(H_pow, 0.0);
    for (int t = 0; t < H_pow; ++t) {
        const int* cu = &combine_u[t * H_pow];
        double s0 = 0.0, s1 = 0.0;
        for (int r = 0; r < H_pow; ++r) {
            double pr = h_prior[r];
            int u = cu[r];
            s0 += pr * expL[0][u];
            s1 += pr * expL[1][u];
        }
        F0[t] = s0;
        F1[t] = s1;
    }

    // Joint posterior over (t0, t1)
    std::vector<double> post_t0(H_pow, 0.0), post_t1(H_pow, 0.0);
    std::array<std::vector<double>, 3> post_u;
    for (int m = 0; m < 3; ++m) post_u[m].assign(U_pow, 0.0);

    double Z_tot = 0.0;
    for (int t0 = 0; t0 < H_pow; ++t0) {
        double w0 = h_prior[t0] * F0[t0];
        if (w0 == 0.0) continue;
        const int* cu = &combine_u[t0 * H_pow];
        double sum_t1 = 0.0;
        for (int t1 = 0; t1 < H_pow; ++t1) {
            int u2 = cu[t1];
            double w = w0 * h_prior[t1] * F1[t1] * expL[2][u2];
            if (w == 0.0) continue;
            sum_t1 += w;
            post_t1[t1] += w;
            post_u[2][u2] += w;
        }
        post_t0[t0] = sum_t1;
        Z_tot += sum_t1;
    }

    // Fallback if all likelihoods were 0 (extreme adversarial numerical underflow)
    if (Z_tot <= 0.0) {
        Calls fallback;
        fallback.origin = family.evidence;
        fallback.copies.assign(4, freq);
        // Ensure locked links even in degenerate fallback
        for (const auto& p : family.partitions) {
            for (int t = 0; t < p.count; ++t) {
                if (p.collision == 0.0 && t > 0) {
                    fallback.origin[p.begin + t] = fallback.origin[p.begin];
                } else if (t > 0 && p.switch_prob[t - 1] == 0.0) {
                    fallback.origin[p.begin + t] = fallback.origin[p.begin + t - 1];
                }
            }
        }
        return fallback;
    }

    double inv_Z = 1.0 / Z_tot;
    for (int t = 0; t < H_pow; ++t) {
        post_t0[t] *= inv_Z;
        post_t1[t] *= inv_Z;
    }
    for (int u = 0; u < U_pow; ++u) post_u[2][u] *= inv_Z;

    // Exact marginal posteriors for r0 (copies row 1) and r1 (copies row 3)
    // and member 0, 1 unordered genotype posteriors
    std::vector<double> post_r0(H_pow, 0.0), post_r1(H_pow, 0.0);
    for (int t0 = 0; t0 < H_pow; ++t0) {
        if (post_t0[t0] == 0.0 || F0[t0] == 0.0) continue;
        double scale = post_t0[t0] / F0[t0];
        const int* cu = &combine_u[t0 * H_pow];
        for (int r0 = 0; r0 < H_pow; ++r0) {
            int u0 = cu[r0];
            double w = scale * h_prior[r0] * expL[0][u0];
            post_r0[r0] += w;
            post_u[0][u0] += w;
        }
    }
    for (int t1 = 0; t1 < H_pow; ++t1) {
        if (post_t1[t1] == 0.0 || F1[t1] == 0.0) continue;
        double scale = post_t1[t1] / F1[t1];
        const int* cu = &combine_u[t1 * H_pow];
        for (int r1 = 0; r1 < H_pow; ++r1) {
            int u1 = cu[r1];
            double w = scale * h_prior[r1] * expL[1][u1];
            post_r1[r1] += w;
            post_u[1][u1] += w;
        }
    }

    // Build copies matrix (4 x K)
    Calls calls;
    calls.copies.assign(4, Row(K, 0.0));
    const std::array<const std::vector<double>*, 4> h_posts{&post_t0, &post_r0, &post_t1, &post_r1};
    for (int row = 0; row < 4; ++row) {
        const auto& hp = *h_posts[row];
        for (int h_idx = 0; h_idx < H_pow; ++h_idx) {
            double p = hp[h_idx];
            if (p == 0.0) continue;
            const int* al = &h_alleles[h_idx * L];
            for (int l = 0; l < L; ++l) {
                calls.copies[row][l * H + al[l]] += p;
            }
        }
        // Renormalize each locus block cleanly
        for (int l = 0; l < L; ++l) {
            double s = 0.0;
            for (int h = 0; h < H; ++h) {
                double& v = calls.copies[row][l * H + h];
                if (v < 0.0) v = 0.0;
                if (v > 1.0) v = 1.0;
                s += v;
            }
            if (s > 0.0) {
                for (int h = 0; h < H; ++h) calls.copies[row][l * H + h] /= s;
            }
        }
    }

    // Build exact fragment origin posteriors (N x K)
    calls.origin.assign(N, Row(K, 0.0));
    std::vector<double> EW_sing(K);
    std::vector<double> EW_doub(K * K);
    std::vector<int> active_u;
    active_u.reserve(U_pow);

    for (int m = 0; m < 3; ++m) {
        active_u.clear();
        for (int u = 0; u < U_pow; ++u) {
            if (post_u[m][u] > 1e-18) active_u.push_back(u);
        }
        for (int pid : mem_parts[m]) {
            const auto& pc = parts[pid];
            std::fill(EW_sing.begin(), EW_sing.end(), 0.0);
            if (pc.has_doublet) std::fill(EW_doub.begin(), EW_doub.end(), 0.0);

            for (int u_idx : active_u) {
                double pu = post_u[m][u_idx];
                const int* cols = &u_cols[u_idx * 2 * L];
                double Z = 0.0;
                double A = 0.0;
                for (int r = 0; r < 2 * L; ++r) {
                    int c = cols[r];
                    Z += pc.a[c];
                    A += pc.aS[c];
                }
                double Lp = (1.0 - pc.coll) * (A / Z);
                if (pc.has_doublet) {
                    double B = 0.0;
                    const double* aaD = pc.aaD.data();
                    for (int r0 = 0; r0 < 2 * L; ++r0) {
                        int c0 = cols[r0];
                        B += aaD[c0 * K + c0];
                        const double* row_aaD = aaD + c0 * K;
                        for (int r1 = r0 + 1; r1 < 2 * L; ++r1) {
                            B += 2.0 * row_aaD[cols[r1]];
                        }
                    }
                    Lp += pc.coll * (B / (Z * Z));
                }
                if (Lp <= 0.0) continue;

                double coef_s = pu * (1.0 - pc.coll) / (Z * Lp);
                if (coef_s > 0.0) {
                    for (int r = 0; r < 2 * L; ++r) {
                        int c = cols[r];
                        EW_sing[c] += coef_s * pc.a[c];
                    }
                }
                if (pc.has_doublet) {
                    double coef_d = pu * pc.coll / (Z * Z * Lp);
                    for (int r0 = 0; r0 < 2 * L; ++r0) {
                        int c0 = cols[r0];
                        double w0 = coef_d * pc.a[c0];
                        for (int r1 = 0; r1 < 2 * L; ++r1) {
                            int c1 = cols[r1];
                            EW_doub[c0 * K + c1] += w0 * pc.a[c1];
                        }
                    }
                }
            }

            // Emit fragment origin probabilities for each t in partition
            for (int t = 0; t < pc.count; ++t) {
                Row& out = calls.origin[pc.begin + t];
                double s = 0.0;
                for (int j = 0; j < K; ++j) {
                    double val = EW_sing[j] * pc.S[j];
                    if (pc.has_doublet) {
                        val += EW_doub[j * K + j] * pc.S[j];
                        const double* M_row = &pc.M[t * K * K + j * K];
                        const double* EW_row = &EW_doub[j * K];
                        double dsum = 0.0;
                        for (int j1 = 0; j1 < K; ++j1) {
                            if (j1 == j) continue;
                            dsum += EW_row[j1] * M_row[j1];
                        }
                        val += 2.0 * dsum;
                    }
                    if (val < 0.0) val = 0.0;
                    out[j] = val;
                    s += val;
                }
                if (s > 0.0) {
                    double inv_s = 1.0 / s;
                    for (int j = 0; j < K; ++j) {
                        out[j] *= inv_s;
                        if (out[j] > 1.0) out[j] = 1.0;
                    }
                }
            }
        }
    }

    return calls;
}
} // namespace panel
