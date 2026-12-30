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

// Strong Competent Baseline 4a:
// Exact 2-template doublet HMM per partition + Exact Mendelian trio per locus + Capture weights,
// BUT factorizes loci independently (mean-field / independent-locus EM approximation,
// ignoring joint cross-locus genotype correlations in Z_p and cross-locus doublets).
namespace panel {
namespace {

struct PartCache {
    int begin, count, member;
    double coll;
    std::vector<double> a, S, D, M, aS, aaD;
    bool has_doublet;
};

PartCache build_part_cache(const Family& fam, const Partition& p, int K) {
    PartCache pc;
    pc.begin = p.begin; pc.count = p.count; pc.member = fam.member[p.begin];
    pc.coll = p.collision; pc.a = p.capture; pc.has_doublet = (p.collision > 0.0);
    int cnt = p.count;
    std::vector<std::vector<double>> E(cnt, std::vector<double>(K));
    for (int t = 0; t < cnt; ++t) {
        const Row& row = fam.evidence[p.begin + t];
        double mx = 0.0;
        for (int j = 0; j < K; ++j) if (row[j] > mx) mx = row[j];
        double inv = (mx > 0.0) ? (1.0 / mx) : 1.0;
        for (int j = 0; j < K; ++j) E[t][j] = (mx > 0.0) ? row[j] * inv : 1.0;
    }
    pc.S.assign(K, 1.0);
    for (int j = 0; j < K; ++j) {
        double pr = 1.0;
        for (int t = 0; t < cnt; ++t) pr *= E[t][j];
        pc.S[j] = pr;
    }
    pc.aS.resize(K);
    for (int j = 0; j < K; ++j) pc.aS[j] = pc.a[j] * pc.S[j];
    if (pc.has_doublet) {
        pc.D.assign(K * K, 0.0);
        pc.M.assign(cnt * K * K, 0.0);
        std::vector<double> f0(cnt), f1(cnt), b0(cnt), b1(cnt);
        for (int j0 = 0; j0 < K; ++j0) {
            pc.D[j0 * K + j0] = pc.S[j0];
            for (int t = 0; t < cnt; ++t) pc.M[t * K * K + j0 * K + j0] = 0.5 * pc.S[j0];
            for (int j1 = j0 + 1; j1 < K; ++j1) {
                f0[0] = 0.5 * E[0][j0]; f1[0] = 0.5 * E[0][j1];
                for (int t = 1; t < cnt; ++t) {
                    double u = p.switch_prob[t - 1], v = 1.0 - u;
                    f0[t] = (f0[t - 1] * v + f1[t - 1] * u) * E[t][j0];
                    f1[t] = (f1[t - 1] * v + f0[t - 1] * u) * E[t][j1];
                }
                double tot = f0[cnt - 1] + f1[cnt - 1];
                pc.D[j0 * K + j1] = pc.D[j1 * K + j0] = tot;
                b0[cnt - 1] = b1[cnt - 1] = 1.0;
                for (int t = cnt - 2; t >= 0; --t) {
                    double u = p.switch_prob[t], v = 1.0 - u;
                    b0[t] = v * E[t + 1][j0] * b0[t + 1] + u * E[t + 1][j1] * b1[t + 1];
                    b1[t] = u * E[t + 1][j0] * b0[t + 1] + v * E[t + 1][j1] * b1[t + 1];
                }
                for (int t = 0; t < cnt; ++t) {
                    pc.M[t * K * K + j0 * K + j1] = f0[t] * b0[t];
                    pc.M[t * K * K + j1 * K + j0] = f1[t] * b1[t];
                }
            }
        }
        pc.aaD.resize(K * K);
        for (int j0 = 0; j0 < K; ++j0)
            for (int j1 = 0; j1 < K; ++j1)
                pc.aaD[j0 * K + j1] = pc.a[j0] * pc.a[j1] * pc.D[j0 * K + j1];
    }
    return pc;
}

} // namespace

Calls resolve(const Family& family) {
    const int L = family.loci, H = family.h, K = L * H;
    const int N = static_cast<int>(family.evidence.size());
    const int U = H * (H + 1) / 2;

    std::vector<double> freq(K);
    for (int l = 0; l < L; ++l) {
        double s = 0.0;
        for (int h = 0; h < H; ++h) s += family.frequency[l * H + h];
        for (int h = 0; h < H; ++h) freq[l * H + h] = family.frequency[l * H + h] / s;
    }

    std::vector<int> pair_to_u(H * H);
    std::vector<std::pair<int, int>> u_to_pair(U);
    int idx = 0;
    for (int a = 0; a < H; ++a)
        for (int b = a; b < H; ++b) {
            u_to_pair[idx] = {a, b};
            pair_to_u[a * H + b] = pair_to_u[b * H + a] = idx++;
        }

    std::vector<PartCache> parts;
    std::array<std::vector<int>, 3> mem_parts;
    for (const auto& p : family.partitions) {
        int pid = static_cast<int>(parts.size());
        parts.push_back(build_part_cache(family, p, K));
        mem_parts[parts.back().member].push_back(pid);
    }

    // Factorized per-locus mean-field dosage for each member (initialized to 2 * freq)
    std::array<std::vector<double>, 3> exp_d;
    for (int m = 0; m < 3; ++m) {
        exp_d[m].resize(K);
        for (int j = 0; j < K; ++j) exp_d[m][j] = 2.0 * freq[j];
    }

    Calls calls;
    calls.copies.assign(4, freq);
    calls.origin.assign(N, Row(K, 0.0));

    // 4 coordinate-ascent sweeps updating one locus at a time using expected dosages of other loci
    for (int iter = 0; iter < 4; ++iter) {
        for (int l = 0; l < L; ++l) {
            std::array<std::vector<double>, 3> LL;
            std::array<double, 3> max_LL{-1e300, -1e300, -1e300};
            for (int m = 0; m < 3; ++m) {
                LL[m].assign(U, 0.0);
                for (int u = 0; u < U; ++u) {
                    int c0 = l * H + u_to_pair[u].first;
                    int c1 = l * H + u_to_pair[u].second;
                    double ll = 0.0;
                    for (int pid : mem_parts[m]) {
                        const auto& pc = parts[pid];
                        double Z = pc.a[c0] + pc.a[c1];
                        double A = pc.aS[c0] + pc.aS[c1];
                        for (int j = 0; j < K; ++j) {
                            if (j / H == l) continue;
                            Z += exp_d[m][j] * pc.a[j];
                            A += exp_d[m][j] * pc.aS[j];
                        }
                        double Lp = (1.0 - pc.coll) * (A / Z);
                        if (pc.has_doublet) {
                            // Mean-field quadratic form
                            std::vector<double> w(K);
                            for (int j = 0; j < K; ++j) w[j] = (j / H == l) ? 0.0 : exp_d[m][j];
                            w[c0] += 1.0; w[c1] += 1.0;
                            double B = 0.0;
                            for (int j0 = 0; j0 < K; ++j0) {
                                if (w[j0] == 0.0) continue;
                                for (int j1 = 0; j1 < K; ++j1) {
                                    if (w[j1] == 0.0) continue;
                                    B += w[j0] * w[j1] * pc.aaD[j0 * K + j1];
                                }
                            }
                            Lp += pc.coll * (B / (Z * Z));
                        }
                        ll += (Lp > 0.0) ? std::log(Lp) : -1e300;
                    }
                    LL[m][u] = ll;
                    if (ll > max_LL[m]) max_LL[m] = ll;
                }
            }
            // Exact single-locus trio marginalization
            std::array<std::vector<double>, 4> marg;
            for (int r = 0; r < 4; ++r) marg[r].assign(H, 0.0);
            double Ztot = 0.0;
            for (int t0 = 0; t0 < H; ++t0)
            for (int r0 = 0; r0 < H; ++r0)
            for (int t1 = 0; t1 < H; ++t1)
            for (int r1 = 0; r1 < H; ++r1) {
                double pr = freq[l*H+t0]*freq[l*H+r0]*freq[l*H+t1]*freq[l*H+r1];
                double d = (LL[0][pair_to_u[t0*H+r0]] - max_LL[0])
                         + (LL[1][pair_to_u[t1*H+r1]] - max_LL[1])
                         + (LL[2][pair_to_u[t0*H+t1]] - max_LL[2]);
                double w = (d < -700.0) ? 0.0 : pr * std::exp(d);
                marg[0][t0] += w; marg[1][r0] += w; marg[2][t1] += w; marg[3][r1] += w;
                Ztot += w;
            }
            if (Ztot > 0.0) {
                for (int r = 0; r < 4; ++r)
                    for (int h = 0; h < H; ++h) calls.copies[r][l*H+h] = marg[r][h] / Ztot;
                for (int h = 0; h < H; ++h) {
                    exp_d[0][l*H+h] = calls.copies[0][l*H+h] + calls.copies[1][l*H+h];
                    exp_d[1][l*H+h] = calls.copies[2][l*H+h] + calls.copies[3][l*H+h];
                    exp_d[2][l*H+h] = calls.copies[0][l*H+h] + calls.copies[2][l*H+h];
                }
            }
        }
    }

    // Emit origin probabilities using converged mean-field expected dosage per member
    for (int m = 0; m < 3; ++m) {
        const auto& d = exp_d[m];
        for (int pid : mem_parts[m]) {
            const auto& pc = parts[pid];
            double Z = 0.0, A = 0.0;
            for (int j = 0; j < K; ++j) { Z += d[j] * pc.a[j]; A += d[j] * pc.aS[j]; }
            double Lp = (1.0 - pc.coll) * (A / Z);
            double B = 0.0;
            if (pc.has_doublet) {
                for (int j0 = 0; j0 < K; ++j0)
                    for (int j1 = 0; j1 < K; ++j1)
                        B += d[j0] * d[j1] * pc.aaD[j0 * K + j1];
                Lp += pc.coll * (B / (Z * Z));
            }
            for (int t = 0; t < pc.count; ++t) {
                Row& out = calls.origin[pc.begin + t];
                double s = 0.0;
                for (int j = 0; j < K; ++j) {
                    double val = (1.0 - pc.coll) * (d[j] * pc.aS[j]) / Z;
                    if (pc.has_doublet) {
                        val += pc.coll * (d[j] * d[j] * pc.a[j] * pc.a[j] * pc.S[j]) / (Z * Z);
                        double dsum = 0.0;
                        for (int j1 = 0; j1 < K; ++j1) {
                            if (j1 == j) continue;
                            dsum += d[j] * d[j1] * pc.a[j] * pc.a[j1] * pc.M[t * K * K + j * K + j1];
                        }
                        val += 2.0 * pc.coll * dsum / (Z * Z);
                    }
                    out[j] = (Lp > 0.0) ? val / Lp : 1.0 / K;
                    s += out[j];
                }
                if (s > 0.0) for (int j = 0; j < K; ++j) out[j] /= s;
            }
        }
    }
    return calls;
}
} // namespace panel
