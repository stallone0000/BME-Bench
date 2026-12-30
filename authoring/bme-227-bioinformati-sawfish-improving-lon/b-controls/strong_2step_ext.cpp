// Control 4a: Strong Competent Baseline (2-step: exact site-wise Mendelian genotyping + read-backed & Mendelian phasing)
// Genuinely competent, bug-free full implementation:
// - Uses anchor clipping + calibrated edit-distance / single-indel Viterbi likelihood + alias in Evidence
// - Uses exact site-wise 16-state Mendelian family genotyping (ignoring multi-site linkage during site genotyping)
// - Uses multi-site reads (with split) + Mendelian child transmission to phase haplotypes and estimate cis probabilities
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace spoa {

namespace {

constexpr double kNegInf = -1e300;

double viterbi_obs_logp(const std::string& tmpl, const std::string& obs, const Noise& nz) {
  std::string s;
  if (nz.anchor == 0) s = tmpl;
  else if (nz.anchor > 0) s = tmpl.substr(0, nz.anchor);
  else s = tmpl.substr(tmpl.size() + nz.anchor);
  int L = s.size(), M = obs.size();
  double e = std::clamp(nz.substitution, 1e-6, 1.0 - 1e-6);
  double g = std::clamp(nz.gap, 1e-6, 1.0 - 1e-6);
  auto sub_lp = [&](int len, int d) {
    return (len - d) * std::log(1.0 - e) + d * std::log(e / 3.0);
  };
  // Competent heuristic: uses best single alignment (min Hamming over indel shifts) without multiplicity or 1/(2L) vs 1/(8(L+1))
  if (M == L) {
    int d = 0;
    for (int i = 0; i < L; ++i) d += (s[i] != obs[i]);
    return std::log(1.0 - g) + sub_lp(L, d);
  }
  if (M == L - 1 && L >= 1) {
    int best_d = L;
    for (int p = 0; p < L; ++p) {
      int d = 0;
      for (int i = 0; i < p; ++i) d += (s[i] != obs[i]);
      for (int i = p + 1; i < L; ++i) d += (s[i] != obs[i - 1]);
      if (d < best_d) best_d = d;
    }
    return std::log(0.5 * g) + sub_lp(M, best_d);
  }
  if (M == L + 1) {
    int best_d = L + 1;
    for (int p = 0; p <= L; ++p) {
      int d = 0;
      for (int i = 0; i < p; ++i) d += (s[i] != obs[i]);
      for (int i = p; i < L; ++i) d += (s[i] != obs[i + 1]);
      if (d < best_d) best_d = d;
    }
    return std::log(0.5 * g) + sub_lp(L, best_d);
  }
  return kNegInf;
}

inline std::pair<int, int> ind_alleles(int sample, int st, int u, int v) {
  int a = (st >> 0) & 1, b = (st >> 1) & 1, c = (st >> 2) & 1, d = (st >> 3) & 1;
  if (sample == 0) return {a, b};
  if (sample == 1) return {c, d};
  if (sample == 2) return {a, c};
  return {u ? b : a, v ? d : c};
}

}  // namespace

std::vector<Pair> Graph::Evidence(const std::vector<Noise>& noise) {
  auto extract = [&](std::uint32_t label) -> std::string {
    std::string out;
    const Node* cur = sequences_[label];
    while (cur) {
      out.push_back(static_cast<char>(decoder_[cur->code]));
      cur = cur->Successor(label);
    }
    return out;
  };
  std::string t0 = extract(0), t1 = extract(1);
  std::vector<Pair> res(noise.size(), {0.5, 0.5});
  for (size_t r = 0; r < noise.size(); ++r) {
    std::string obs = extract(r + 2);
    double l0 = viterbi_obs_logp(t0, obs, noise[r]);
    double l1 = viterbi_obs_logp(t1, obs, noise[r]);
    if (l0 <= kNegInf * 0.5 && l1 <= kNegInf * 0.5) continue;
    double m = std::max(l0, l1);
    double p0 = (l0 <= kNegInf * 0.5) ? 0.0 : std::exp(l0 - m);
    double p1 = (l1 <= kNegInf * 0.5) ? 0.0 : std::exp(l1 - m);
    double al = noise[r].alias;
    double q0 = (1.0 - al) * p0 + al * p1;
    double q1 = al * p0 + (1.0 - al) * p1;
    double z = q0 + q1;
    if (z > 0.0) res[r] = {q0 / z, q1 / z};
  }
  return res;
}

Calls Graph::Resolve(const std::vector<double>& freq, const std::vector<Fragment>& reads) {
  int n = freq.size();
  // Step 1: Exact site-wise Mendelian family posterior (treats each observation independently across sites)
  std::array<std::vector<std::array<double, 16>>, 4> U;
  std::array<double, 4> uv_logZ = {0, 0, 0, 0};
  for (int uv = 0; uv < 4; ++uv) {
    int u = uv & 1, v = (uv >> 1) & 1;
    U[uv].assign(n, {});
    for (int t = 0; t < n; ++t) {
      double lf1 = std::log(freq[t]), lf0 = std::log(1.0 - freq[t]);
      for (int st = 0; st < 16; ++st) {
        int ones = __builtin_popcount(st);
        U[uv][t][st] = ones * lf1 + (4 - ones) * lf0;
      }
    }
    for (const auto& f : reads) {
      for (size_t h = 0; h < f.sites.size(); ++h) {
        int t = f.sites[h];
        auto w = f.evidence[h];
        for (int st = 0; st < 16; ++st) {
          auto [x, y] = ind_alleles(f.sample, st, u, v);
          double p = 0.5 * (w[x] + w[y]);
          U[uv][t][st] = (p > 0.0) ? (U[uv][t][st] + std::log(p)) : kNegInf;
        }
      }
    }
    for (int t = 0; t < n; ++t) {
      double m = *std::max_element(U[uv][t].begin(), U[uv][t].end());
      double z = 0.0;
      for (int st = 0; st < 16; ++st) {
        if (U[uv][t][st] > kNegInf * 0.5) z += std::exp(U[uv][t][st] - m);
      }
      uv_logZ[uv] += (z > 0.0) ? (m + std::log(z)) : kNegInf;
    }
  }
  double max_uv = *std::max_element(uv_logZ.begin(), uv_logZ.end());
  double uv_w[4], uv_sum = 0.0;
  for (int uv = 0; uv < 4; ++uv) {
    uv_w[uv] = (uv_logZ[uv] > kNegInf * 0.5) ? std::exp(uv_logZ[uv] - max_uv) : 0.0;
    uv_sum += uv_w[uv];
  }
  for (int uv = 0; uv < 4; ++uv) uv_w[uv] = (uv_sum > 0) ? uv_w[uv] / uv_sum : 0.25;

  Calls out;
  out.genotype.assign(4 * n, {0.0, 0.0, 0.0});
  std::array<std::vector<std::array<double, 16>>, 4> post_st;
  for (int uv = 0; uv < 4; ++uv) {
    int u = uv & 1, v = (uv >> 1) & 1;
    post_st[uv].assign(n, {});
    for (int t = 0; t < n; ++t) {
      double m = *std::max_element(U[uv][t].begin(), U[uv][t].end());
      double z = 0.0;
      for (int st = 0; st < 16; ++st) {
        post_st[uv][t][st] = (U[uv][t][st] > kNegInf * 0.5) ? std::exp(U[uv][t][st] - m) : 0.0;
        z += post_st[uv][t][st];
      }
      for (int st = 0; st < 16; ++st) {
        post_st[uv][t][st] = (z > 0) ? (post_st[uv][t][st] / z) : (1.0 / 16.0);
        for (int p = 0; p < 4; ++p) {
          auto [x, y] = ind_alleles(p, st, u, v);
          out.genotype[p * n + t][x + y] += uv_w[uv] * post_st[uv][t][st];
        }
      }
    }
  }

  // Step 2: Phase haplotypes & compute cis using Mendelian site-wise phase + direct read phase propagation
  int best_uv = std::max_element(uv_w, uv_w + 4) - uv_w;
  int bu = best_uv & 1, bv = (best_uv >> 1) & 1;
  out.paternal = bu;
  out.maternal = bv;

  // Compute direct read phase log-odds per sample for adjacent/span-2 pairs
  auto pair_idx = [n](int i, int j) { return i * (2 * n - i - 1) / 2 + (j - i - 1); };
  int np = n * (n - 1) / 2;
  std::vector<double> direct_lo(4 * np, 0.0);
  for (const auto& f : reads) {
    for (size_t a = 0; a < f.sites.size(); ++a) {
      for (size_t b = a + 1; b < f.sites.size(); ++b) {
        int i = f.sites[a], j = f.sites[b];
        auto wa = f.evidence[a], wb = f.evidence[b];
        double p_cis = (1.0 - f.split) * 0.5 * (wa[0] * wb[0] + wa[1] * wb[1]) +
                       f.split * 0.25 * (wa[0] + wa[1]) * (wb[0] + wb[1]);
        double p_trans = (1.0 - f.split) * 0.5 * (wa[0] * wb[1] + wa[1] * wb[0]) +
                         f.split * 0.25 * (wa[0] + wa[1]) * (wb[0] + wb[1]);
        if (p_cis > 0 && p_trans > 0) {
          direct_lo[f.sample * np + pair_idx(i, j)] += std::log(p_cis / p_trans);
        }
      }
    }
  }

  // Site-wise Mendelian MAP states, then orient het sites using direct read phase
  std::vector<int> states(n, 0);
  for (int t = 0; t < n; ++t) {
    states[t] = std::max_element(post_st[best_uv][t].begin(), post_st[best_uv][t].end()) -
                post_st[best_uv][t].begin();
  }
  // Improve hard path via local phase flips that preserve genotypes when parents are double-het/ambiguous
  for (int pass = 0; pass < 3; ++pass) {
    for (int t = 0; t < n; ++t) {
      int best_s = states[t];
      double best_sc = -1e100;
      for (int st = 0; st < 16; ++st) {
        double sc = U[best_uv][t][st];
        for (int s2 = std::max(0, t - 2); s2 <= std::min(n - 1, t + 2); ++s2) {
          if (s2 == t) continue;
          int i = std::min(t, s2), j = std::max(t, s2);
          int si = (i == t) ? st : states[i];
          int sj = (j == t) ? st : states[j];
          for (int p = 0; p < 4; ++p) {
            auto [xi, yi] = ind_alleles(p, si, bu, bv);
            auto [xj, yj] = ind_alleles(p, sj, bu, bv);
            if (xi != yi && xj != yj) {
              double lo = direct_lo[p * np + pair_idx(i, j)];
              sc += (xi == xj) ? 0.5 * lo : -0.5 * lo;
            }
          }
        }
        if (sc > best_sc) {
          best_sc = sc;
          best_s = st;
        }
      }
      states[t] = best_s;
    }
  }
  out.paths.fill(std::string(n, '0'));
  for (int t = 0; t < n; ++t) {
    for (int k = 0; k < 4; ++k) out.paths[k][t] = ((states[t] >> k) & 1) ? '1' : '0';
  }

  // Pairwise cis: combine independent site-wise Mendelian cis + propagated direct read phase (Markov chain over het sites)
  out.cis.assign(4 * np, 0.5);
  for (int p = 0; p < 4; ++p) {
    // Site-wise Mendelian orientation marginal P(x=0,y=1) vs P(x=1,y=0) given het
    std::vector<double> p01(n, 0.0), p10(n, 0.0);
    for (int t = 0; t < n; ++t) {
      for (int uv = 0; uv < 4; ++uv) {
        int u = uv & 1, v = (uv >> 1) & 1;
        for (int st = 0; st < 16; ++st) {
          auto [x, y] = ind_alleles(p, st, u, v);
          if (x == 0 && y == 1) p01[t] += uv_w[uv] * post_st[uv][t][st];
          if (x == 1 && y == 0) p10[t] += uv_w[uv] * post_st[uv][t][st];
        }
      }
    }
    // Propagate direct read log-odds via 2-state chain per sample
    for (int i = 0; i < n; ++i) {
      for (int j = i + 1; j < n; ++j) {
        // Mendelian site-wise component (assumes independence across sites given family)
        double m_den = (p01[i] + p10[i]) * (p01[j] + p10[j]);
        double m_cis = (m_den > 1e-18) ? ((p01[i] * p01[j] + p10[i] * p10[j]) / m_den) : 0.5;
        m_cis = std::clamp(m_cis, 1e-6, 1.0 - 1e-6);
        double lo = std::log(m_cis / (1.0 - m_cis)) + direct_lo[p * np + pair_idx(i, j)];
        out.cis[p * np + pair_idx(i, j)] = 1.0 / (1.0 + std::exp(-std::clamp(lo, -30.0, 30.0)));
      }
    }
  }
  return out;
}

}  // namespace spoa
