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

// Strong Competent Baseline 4c:
// Exact joint U^L Mendelian trio + exact cross-locus capture denominator Z_p,
// BUT ignores doublet collision/HMM (treats partitions as pure singlets if coll < 0.5,
// or as independent fragments except exact switch_prob==0 blocks if coll >= 0.5).
// Still satisfies exact locked-link invariant!
namespace panel {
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

    int U_pow = 1, H_pow = 1;
    for (int l = 0; l < L; ++l) { U_pow *= U; H_pow *= H; }

    // Decompose partitions into locked blocks (pure singlet if coll==0 or coll<0.5, else split on sw > 0)
    struct Block {
        int member;
        std::vector<int> frags;
        std::vector<double> a, S, aS;
    };
    std::vector<Block> blocks;
    std::array<std::vector<int>, 3> mem_blocks;
    for (const auto& p : family.partitions) {
        int mem = family.member[p.begin];
        int cur = 0;
        while (cur < p.count) {
            int nxt = cur + 1;
            if (p.collision == 0.0) {
                nxt = p.count;
            } else {
                // Only merge switch_prob == 0 (or <= 0.01 if treating blocks naively without 2-template memory)
                while (nxt < p.count && p.switch_prob[nxt - 1] == 0.0) ++nxt;
            }
            Block b;
            b.member = mem;
            b.a = p.capture;
            b.S.assign(K, 1.0);
            for (int t = cur; t < nxt; ++t) {
                int fi = p.begin + t;
                b.frags.push_back(fi);
                const Row& row = family.evidence[fi];
                double mx = 0.0;
                for (int j = 0; j < K; ++j) if (row[j] > mx) mx = row[j];
                double inv = (mx > 0.0) ? 1.0 / mx : 1.0;
                for (int j = 0; j < K; ++j) b.S[j] *= (mx > 0.0 ? row[j] * inv : 1.0);
            }
            b.aS.resize(K);
            for (int j = 0; j < K; ++j) b.aS[j] = b.a[j] * b.S[j];
            mem_blocks[mem].push_back(static_cast<int>(blocks.size()));
            blocks.push_back(std::move(b));
            cur = nxt;
        }
    }

    std::vector<int> u_cols(U_pow * 2 * L);
    for (int u_idx = 0; u_idx < U_pow; ++u_idx) {
        int tmp = u_idx;
        for (int l = L - 1; l >= 0; --l) {
            int ul = tmp % U; tmp /= U;
            u_cols[u_idx * 2 * L + 2 * l] = l * H + u_to_pair[ul].first;
            u_cols[u_idx * 2 * L + 2 * l + 1] = l * H + u_to_pair[ul].second;
        }
    }

    std::array<std::vector<double>, 3> LL;
    std::array<double, 3> max_LL{-1e300, -1e300, -1e300};
    for (int m = 0; m < 3; ++m) {
        LL[m].assign(U_pow, 0.0);
        for (int u = 0; u < U_pow; ++u) {
            const int* cols = &u_cols[u * 2 * L];
            double ll = 0.0;
            for (int bid : mem_blocks[m]) {
                const auto& b = blocks[bid];
                double Z = 0.0, A = 0.0;
                for (int r = 0; r < 2 * L; ++r) { Z += b.a[cols[r]]; A += b.aS[cols[r]]; }
                ll += (A > 0.0) ? std::log(A / Z) : -1e300;
            }
            LL[m][u] = ll;
            if (ll > max_LL[m]) max_LL[m] = ll;
        }
    }

    std::array<std::vector<double>, 3> expL;
    for (int m = 0; m < 3; ++m) {
        expL[m].resize(U_pow);
        for (int u = 0; u < U_pow; ++u) {
            double d = LL[m][u] - max_LL[m];
            expL[m][u] = (d < -700.0) ? 0.0 : std::exp(d);
        }
    }

    std::vector<double> h_prior(H_pow, 1.0);
    std::vector<int> h_alleles(H_pow * L);
    for (int h_idx = 0; h_idx < H_pow; ++h_idx) {
        int tmp = h_idx; double pr = 1.0;
        for (int l = L - 1; l >= 0; --l) {
            int hl = tmp % H; tmp /= H;
            h_alleles[h_idx * L + l] = hl;
            pr *= freq[l * H + hl];
        }
        h_prior[h_idx] = pr;
    }

    std::vector<int> combine_u(H_pow * H_pow);
    for (int h1 = 0; h1 < H_pow; ++h1)
        for (int h2 = 0; h2 < H_pow; ++h2) {
            int u = 0;
            for (int l = 0; l < L; ++l)
                u = u * U + pair_to_u[h_alleles[h1*L+l]*H + h_alleles[h2*L+l]];
            combine_u[h1 * H_pow + h2] = u;
        }

    std::vector<double> F0(H_pow, 0.0), F1(H_pow, 0.0);
    for (int t = 0; t < H_pow; ++t) {
        for (int r = 0; r < H_pow; ++r) {
            int u = combine_u[t * H_pow + r];
            F0[t] += h_prior[r] * expL[0][u];
            F1[t] += h_prior[r] * expL[1][u];
        }
    }

    std::vector<double> post_t0(H_pow, 0.0), post_t1(H_pow, 0.0);
    std::array<std::vector<double>, 3> post_u;
    for (int m = 0; m < 3; ++m) post_u[m].assign(U_pow, 0.0);
    double Ztot = 0.0;
    for (int t0 = 0; t0 < H_pow; ++t0) {
        double w0 = h_prior[t0] * F0[t0];
        if (w0 == 0.0) continue;
        for (int t1 = 0; t1 < H_pow; ++t1) {
            int u2 = combine_u[t0 * H_pow + t1];
            double w = w0 * h_prior[t1] * F1[t1] * expL[2][u2];
            post_t0[t0] += w; post_t1[t1] += w; post_u[2][u2] += w; Ztot += w;
        }
    }
    for (int t = 0; t < H_pow; ++t) { post_t0[t] /= Ztot; post_t1[t] /= Ztot; }
    for (int u = 0; u < U_pow; ++u) post_u[2][u] /= Ztot;

    std::vector<double> post_r0(H_pow, 0.0), post_r1(H_pow, 0.0);
    for (int t = 0; t < H_pow; ++t) {
        if (post_t0[t] > 0 && F0[t] > 0) {
            double sc = post_t0[t] / F0[t];
            for (int r = 0; r < H_pow; ++r) {
                int u = combine_u[t * H_pow + r];
                double w = sc * h_prior[r] * expL[0][u];
                post_r0[r] += w; post_u[0][u] += w;
            }
        }
        if (post_t1[t] > 0 && F1[t] > 0) {
            double sc = post_t1[t] / F1[t];
            for (int r = 0; r < H_pow; ++r) {
                int u = combine_u[t * H_pow + r];
                double w = sc * h_prior[r] * expL[1][u];
                post_r1[r] += w; post_u[1][u] += w;
            }
        }
    }

    Calls calls;
    calls.copies.assign(4, Row(K, 0.0));
    std::array<const std::vector<double>*, 4> hp{&post_t0, &post_r0, &post_t1, &post_r1};
    for (int row = 0; row < 4; ++row) {
        for (int h_idx = 0; h_idx < H_pow; ++h_idx)
            for (int l = 0; l < L; ++l)
                calls.copies[row][l*H + h_alleles[h_idx*L+l]] += (*hp[row])[h_idx];
        for (int l = 0; l < L; ++l) {
            double s = 0.0;
            for (int h = 0; h < H; ++h) s += calls.copies[row][l*H+h];
            for (int h = 0; h < H; ++h) calls.copies[row][l*H+h] /= s;
        }
    }

    calls.origin.assign(N, Row(K, 0.0));
    for (int m = 0; m < 3; ++m) {
        for (int bid : mem_blocks[m]) {
            const auto& b = blocks[bid];
            Row prob(K, 0.0);
            for (int u = 0; u < U_pow; ++u) {
                double pu = post_u[m][u];
                if (pu <= 1e-18) continue;
                const int* cols = &u_cols[u * 2 * L];
                double A = 0.0;
                for (int r = 0; r < 2 * L; ++r) A += b.aS[cols[r]];
                if (A <= 0.0) continue;
                double sc = pu / A;
                for (int r = 0; r < 2 * L; ++r) prob[cols[r]] += sc * b.aS[cols[r]];
            }
            double s = 0.0;
            for (double v : prob) s += v;
            for (double& v : prob) v /= s;
            for (int fi : b.frags) calls.origin[fi] = prob;
        }
    }
    return calls;
}
} // namespace panel
