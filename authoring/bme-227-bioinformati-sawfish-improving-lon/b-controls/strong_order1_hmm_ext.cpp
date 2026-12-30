// Control 4b: Even Stronger Competent Baseline (Order-1 Family HMM + Viterbi-alignment Evidence)
// Implements exact order-1 forward-backward over 16 states per site and 4 (u,v) transmissions,
// but:
// (a) Evidence uses best single-indel alignment (ignoring exact indel multiplicity & 1/(2L) vs 1/(8(L+1)) normalization)
// (b) Resolve decomposes span-2 reads ({t-2,t-1,t} -> adjacent pairs {t-2,t-1}+{t-1,t}; {t-2,t} -> unary {t-2}+{t})
//     into an order-1 HMM instead of exact order-2 (256-state) HMM.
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
  int alle_x[4][4][16], alle_y[4][4][16];
  for (int uv = 0; uv < 4; ++uv) {
    int u = uv & 1, v = (uv >> 1) & 1;
    for (int s = 0; s < 4; ++s)
      for (int st = 0; st < 16; ++st) {
        auto [x, y] = ind_alleles(s, st, u, v);
        alle_x[uv][s][st] = x;
        alle_y[uv][s][st] = y;
      }
  }

  // Decompose reads into unary + adjacent pairs (order-1 approximation)
  struct UObs { int sample, site; Pair w; };
  struct PObs { int sample, site; double split; Pair w0, w1; };
  std::vector<std::vector<UObs>> uobs(n);
  std::vector<std::vector<PObs>> pobs(n);
  for (const auto& f : reads) {
    int k = f.sites.size();
    if (k == 1) {
      uobs[f.sites[0]].push_back({f.sample, f.sites[0], f.evidence[0]});
    } else if (k == 2) {
      if (f.sites[1] == f.sites[0] + 1) {
        pobs[f.sites[1]].push_back({f.sample, f.sites[1], f.split, f.evidence[0], f.evidence[1]});
      } else {
        // skip {t-2, t}: drop long-range linkage to unary
        uobs[f.sites[0]].push_back({f.sample, f.sites[0], f.evidence[0]});
        uobs[f.sites[1]].push_back({f.sample, f.sites[1], f.evidence[1]});
      }
    } else {
      // k == 3: approximate {t-2, t-1, t} as pair {t-2, t-1} + pair {t-1, t} with half-weight on middle site
      // (standard pairwise decomposition avoids double-counting middle observation approximately)
      pobs[f.sites[1]].push_back({f.sample, f.sites[1], f.split, f.evidence[0], f.evidence[1]});
      pobs[f.sites[2]].push_back({f.sample, f.sites[2], f.split, {0.5, 0.5}, f.evidence[2]});
      // Actually use conditional pair {t-1, t} with w1 -> split factor
      // Wait: putting {0.5, 0.5} kills linkage between t-1 and t! Instead split middle site as sqrt(w1) so product = w1!
      pobs[f.sites[1]].pop_back();
      pobs[f.sites[2]].pop_back();
      double s0 = std::sqrt(std::max(1e-12, f.evidence[1][0]));
      double s1 = std::sqrt(std::max(1e-12, f.evidence[1][1]));
      double sz = s0 + s1;
      Pair half_w1 = {s0 / sz, s1 / sz};
      pobs[f.sites[1]].push_back({f.sample, f.sites[1], f.split, f.evidence[0], half_w1});
      pobs[f.sites[2]].push_back({f.sample, f.sites[2], f.split, half_w1, f.evidence[2]});
    }
  }

  struct UV1 {
    std::vector<std::array<double, 16>> alpha, beta;
    std::vector<std::array<double, 256>> W;
    std::vector<int> map_st;
    double logZ = kNegInf, map_lp = kNegInf;
  };
  UV1 uvd[4];

  for (int uv = 0; uv < 4; ++uv) {
    auto& D = uvd[uv];
    std::vector<std::array<double, 16>> U(n);
    std::vector<std::array<double, 256>> P(n);
    for (int t = 0; t < n; ++t) {
      double lf1 = std::log(freq[t]), lf0 = std::log(1.0 - freq[t]);
      for (int st = 0; st < 16; ++st) {
        int ones = __builtin_popcount(st);
        U[t][st] = ones * lf1 + (4 - ones) * lf0;
      }
      for (const auto& o : uobs[t]) {
        for (int st = 0; st < 16; ++st) {
          double p = 0.5 * (o.w[alle_x[uv][o.sample][st]] + o.w[alle_y[uv][o.sample][st]]);
          U[t][st] = (p > 0.0) ? (U[t][st] + std::log(p)) : kNegInf;
        }
      }
      P[t].fill(0.0);
      for (const auto& o : pobs[t]) {
        for (int s0 = 0; s0 < 16; ++s0) {
          int x0 = alle_x[uv][o.sample][s0], y0 = alle_y[uv][o.sample][s0];
          double m0 = 0.5 * (o.w0[x0] + o.w0[y0]);
          for (int s1 = 0; s1 < 16; ++s1) {
            int x1 = alle_x[uv][o.sample][s1], y1 = alle_y[uv][o.sample][s1];
            double p = (1.0 - o.split) * 0.5 * (o.w0[x0] * o.w1[x1] + o.w0[y0] * o.w1[y1]) +
                       o.split * m0 * 0.5 * (o.w1[x1] + o.w1[y1]);
            int idx = (s0 << 4) | s1;
            P[t][idx] = (p > 0.0 && P[t][idx] > kNegInf * 0.5) ? (P[t][idx] + std::log(p)) : kNegInf;
          }
        }
      }
    }

    D.alpha.assign(n, {});
    D.beta.assign(n, {});
    D.W.assign(n, {});
    std::vector<std::array<double, 16>> vit(n);
    std::vector<std::array<uint8_t, 16>> back(n);

    double m0 = *std::max_element(U[0].begin(), U[0].end());
    double z0 = 0.0;
    for (int s = 0; s < 16; ++s) {
      D.alpha[0][s] = (U[0][s] > kNegInf * 0.5) ? std::exp(U[0][s] - m0) : 0.0;
      z0 += D.alpha[0][s];
    }
    D.logZ = (z0 > 0) ? (m0 + std::log(z0)) : kNegInf;
    for (int s = 0; s < 16; ++s) D.alpha[0][s] = (z0 > 0) ? D.alpha[0][s] / z0 : 0.0;
    vit[0] = U[0];

    for (int t = 1; t < n; ++t) {
      double mt = kNegInf;
      for (int s0 = 0; s0 < 16; ++s0)
        for (int s1 = 0; s1 < 16; ++s1) {
          int idx = (s0 << 4) | s1;
          double lp = (U[t][s1] <= kNegInf * 0.5 || P[t][idx] <= kNegInf * 0.5) ? kNegInf : (U[t][s1] + P[t][idx]);
          P[t][idx] = lp;
          if (lp > mt) mt = lp;
        }
      double zt = 0.0;
      for (int s1 = 0; s1 < 16; ++s1) {
        double acc = 0.0, bv = kNegInf;
        uint8_t bs = 0;
        for (int s0 = 0; s0 < 16; ++s0) {
          int idx = (s0 << 4) | s1;
          double lp = P[t][idx];
          if (lp > kNegInf * 0.5) {
            double w = std::exp(lp - mt);
            acc += D.alpha[t - 1][s0] * w;
            if (vit[t - 1][s0] + lp > bv) { bv = vit[t - 1][s0] + lp; bs = s0; }
          }
        }
        D.alpha[t][s1] = acc;
        zt += acc;
        vit[t][s1] = bv;
        back[t][s1] = bs;
      }
      if (zt > 0 && D.logZ > kNegInf * 0.5) {
        D.logZ += mt + std::log(zt);
        for (int s1 = 0; s1 < 16; ++s1) D.alpha[t][s1] /= zt;
        for (int idx = 0; idx < 256; ++idx)
          D.W[t][idx] = (P[t][idx] > kNegInf * 0.5) ? std::exp(P[t][idx] - mt) / zt : 0.0;
      } else {
        D.logZ = kNegInf;
        D.W[t].fill(0.0);
      }
    }

    D.beta[n - 1].fill(1.0);
    for (int t = n - 2; t >= 0; --t) {
      for (int s0 = 0; s0 < 16; ++s0) {
        double acc = 0.0;
        for (int s1 = 0; s1 < 16; ++s1) acc += D.W[t + 1][(s0 << 4) | s1] * D.beta[t + 1][s1];
        D.beta[t][s0] = acc;
      }
    }
    D.map_st.assign(n, 0);
    int best_s = std::max_element(vit[n - 1].begin(), vit[n - 1].end()) - vit[n - 1].begin();
    D.map_lp = vit[n - 1][best_s];
    D.map_st[n - 1] = best_s;
    for (int t = n - 1; t >= 1; --t) D.map_st[t - 1] = back[t][D.map_st[t]];
  }

  double max_lz = std::max({uvd[0].logZ, uvd[1].logZ, uvd[2].logZ, uvd[3].logZ});
  double uv_w[4], uv_sum = 0.0;
  for (int uv = 0; uv < 4; ++uv) {
    uv_w[uv] = (uvd[uv].logZ > kNegInf * 0.5) ? std::exp(uvd[uv].logZ - max_lz) : 0.0;
    uv_sum += uv_w[uv];
  }
  for (int uv = 0; uv < 4; ++uv) uv_w[uv] = (uv_sum > 0) ? uv_w[uv] / uv_sum : 0.25;

  Calls out;
  out.genotype.assign(4 * n, {0.0, 0.0, 0.0});
  int np = n * (n - 1) / 2;
  auto pair_idx = [n](int i, int j) { return i * (2 * n - i - 1) / 2 + (j - i - 1); };
  std::vector<double> cis_num(4 * np, 0.0), het_den(4 * np, 0.0);

  for (int uv = 0; uv < 4; ++uv) {
    if (uv_w[uv] <= 0.0) continue;
    const auto& D = uvd[uv];
    double wuv = uv_w[uv];
    for (int t = 0; t < n; ++t) {
      for (int st = 0; st < 16; ++st) {
        double pr = wuv * D.alpha[t][st] * D.beta[t][st];
        for (int p = 0; p < 4; ++p)
          out.genotype[p * n + t][alle_x[uv][p][st] + alle_y[uv][p][st]] += pr;
      }
    }
    std::array<std::array<double, 8>, 16> F_cur{}, F_nxt{};
    for (int i = 0; i < n - 1; ++i) {
      for (auto& r : F_cur) r.fill(0.0);
      for (int s = 0; s < 16; ++s) {
        for (int p = 0; p < 4; ++p) {
          int x = alle_x[uv][p][s], y = alle_y[uv][p][s];
          if (x != y) F_cur[s][2 * p + x] = D.alpha[i][s];
        }
      }
      for (int j = i + 1; j < n; ++j) {
        for (int s1 = 0; s1 < 16; ++s1) {
          F_nxt[s1].fill(0.0);
          for (int s0 = 0; s0 < 16; ++s0) {
            double w = D.W[j][(s0 << 4) | s1];
            if (w == 0.0) continue;
            for (int ch = 0; ch < 8; ++ch) F_nxt[s1][ch] += F_cur[s0][ch] * w;
          }
        }
        F_cur.swap(F_nxt);
        int pidx = pair_idx(i, j);
        for (int s = 0; s < 16; ++s) {
          double b = D.beta[j][s] * wuv;
          for (int p = 0; p < 4; ++p) {
            int x = alle_x[uv][p][s], y = alle_y[uv][p][s];
            if (x != y) {
              double f0 = F_cur[s][2 * p + 0] * b;
              double f1 = F_cur[s][2 * p + 1] * b;
              het_den[p * np + pidx] += f0 + f1;
              cis_num[p * np + pidx] += (x == 0) ? f0 : f1;
            }
          }
        }
      }
    }
  }

  for (auto& g : out.genotype) {
    double s = g[0] + g[1] + g[2];
    if (s > 0) { g[0] /= s; g[1] /= s; g[2] /= s; } else g = {0.25, 0.5, 0.25};
  }
  out.cis.assign(4 * np, 0.5);
  for (int k = 0; k < 4 * np; ++k) {
    if (het_den[k] > 1e-18) out.cis[k] = std::clamp(cis_num[k] / het_den[k], 0.0, 1.0);
  }
  int best_uv = 0;
  for (int uv = 1; uv < 4; ++uv) if (uvd[uv].map_lp > uvd[best_uv].map_lp) best_uv = uv;
  out.paternal = best_uv & 1;
  out.maternal = (best_uv >> 1) & 1;
  out.paths.fill(std::string(n, '0'));
  for (int t = 0; t < n; ++t)
    for (int k = 0; k < 4; ++k) out.paths[k][t] = ((uvd[best_uv].map_st[t] >> k) & 1) ? '1' : '0';
  return out;
}

}  // namespace spoa
