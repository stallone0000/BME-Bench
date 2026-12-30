// Independent Role B exact Bayes-optimal reference extension (purely from CONTRACT.md)
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace spoa {

namespace {

constexpr double kNegInf = -1e300;

inline double log_sub(int len, int mismatches, double e) {
  if (e <= 0.0) return (mismatches == 0) ? 0.0 : kNegInf;
  if (e >= 1.0) return (mismatches == len) ? len * std::log(1.0 / 3.0) : kNegInf;
  return (len - mismatches) * std::log(1.0 - e) + mismatches * std::log(e / 3.0);
}

double log_obs_prob(const std::string& tmpl, const std::string& obs, const Noise& nz) {
  std::string s;
  if (nz.anchor == 0) {
    s = tmpl;
  } else if (nz.anchor > 0) {
    s = tmpl.substr(0, static_cast<size_t>(nz.anchor));
  } else {
    size_t h = static_cast<size_t>(-nz.anchor);
    s = tmpl.substr(tmpl.size() - h, h);
  }
  const int L = static_cast<int>(s.size());
  const int M = static_cast<int>(obs.size());
  const double e = nz.substitution;
  const double g = nz.gap;

  if (M == L) {
    if (g >= 1.0) return kNegInf;
    int d = 0;
    for (int i = 0; i < L; ++i) d += (s[i] != obs[i]);
    double ls = log_sub(L, d, e);
    if (ls <= kNegInf * 0.5) return kNegInf;
    return std::log(1.0 - g) + ls;
  } else if (M == L - 1 && L >= 1) {
    if (g <= 0.0) return kNegInf;
    std::vector<int> pref(L, 0), suff(L, 0);
    for (int i = 0; i < M; ++i) pref[i + 1] = pref[i] + (s[i] != obs[i]);
    for (int i = M - 1; i >= 0; --i) suff[i] = suff[i + 1] + (s[i + 1] != obs[i]);
    double max_lp = kNegInf;
    std::vector<double> lps(L);
    for (int p = 0; p < L; ++p) {
      lps[p] = log_sub(M, pref[p] + suff[p], e);
      if (lps[p] > max_lp) max_lp = lps[p];
    }
    if (max_lp <= kNegInf * 0.5) return kNegInf;
    double acc = 0.0;
    for (int p = 0; p < L; ++p) {
      if (lps[p] > kNegInf * 0.5) acc += std::exp(lps[p] - max_lp);
    }
    return std::log(g / (2.0 * L)) + max_lp + std::log(acc);
  } else if (M == L + 1) {
    if (g <= 0.0) return kNegInf;
    std::vector<int> pref(L + 1, 0), suff(L + 1, 0);
    for (int i = 0; i < L; ++i) pref[i + 1] = pref[i] + (s[i] != obs[i]);
    for (int i = L - 1; i >= 0; --i) suff[i] = suff[i + 1] + (s[i] != obs[i + 1]);
    double max_lp = kNegInf;
    std::vector<double> lps(L + 1);
    for (int p = 0; p <= L; ++p) {
      lps[p] = log_sub(L, pref[p] + suff[p], e);
      if (lps[p] > max_lp) max_lp = lps[p];
    }
    if (max_lp <= kNegInf * 0.5) return kNegInf;
    double acc = 0.0;
    for (int p = 0; p <= L; ++p) {
      if (lps[p] > kNegInf * 0.5) acc += std::exp(lps[p] - max_lp);
    }
    return std::log(g / (8.0 * (L + 1))) + max_lp + std::log(acc);
  }
  return kNegInf;
}

inline std::pair<int, int> ind_alleles(int sample, int state, int u, int v) {
  int a = (state >> 0) & 1;
  int b = (state >> 1) & 1;
  int c = (state >> 2) & 1;
  int d = (state >> 3) & 1;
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
  const std::string t0 = extract(0);
  const std::string t1 = extract(1);
  std::vector<Pair> res(noise.size(), {0.5, 0.5});
  for (size_t r = 0; r < noise.size(); ++r) {
    const std::string obs = extract(static_cast<std::uint32_t>(r + 2));
    double l0 = log_obs_prob(t0, obs, noise[r]);
    double l1 = log_obs_prob(t1, obs, noise[r]);
    if (l0 <= kNegInf * 0.5 && l1 <= kNegInf * 0.5) {
      res[r] = {0.5, 0.5};
      continue;
    }
    double m = std::max(l0, l1);
    double p0_raw = (l0 <= kNegInf * 0.5) ? 0.0 : std::exp(l0 - m);
    double p1_raw = (l1 <= kNegInf * 0.5) ? 0.0 : std::exp(l1 - m);
    double al = noise[r].alias;
    double q0 = (1.0 - al) * p0_raw + al * p1_raw;
    double q1 = al * p0_raw + (1.0 - al) * p1_raw;
    double z = q0 + q1;
    if (z > 0.0 && std::isfinite(z)) {
      res[r] = {q0 / z, q1 / z};
    } else {
      res[r] = {0.5, 0.5};
    }
  }
  return res;
}

Calls Graph::Resolve(const std::vector<double>& freq, const std::vector<Fragment>& reads) {
  const int n = static_cast<int>(freq.size());

  // Partition reads by max site and span
  std::vector<std::vector<int>> reads_u(n), reads_p2(n), reads_p3(n);
  for (int r = 0; r < static_cast<int>(reads.size()); ++r) {
    const auto& f = reads[r];
    int hi = f.sites.back();
    int lo = f.sites.front();
    int span = hi - lo;
    if (span == 0) reads_u[hi].push_back(r);
    else if (span == 1) reads_p2[hi].push_back(r);
    else reads_p3[hi].push_back(r);
  }

  // Precompute allele lookup: alle[uv][sample][state] = {x, y}
  int alle_x[4][4][16], alle_y[4][4][16];
  for (int uv = 0; uv < 4; ++uv) {
    int u = uv & 1, v = (uv >> 1) & 1;
    for (int s = 0; s < 4; ++s) {
      for (int st = 0; st < 16; ++st) {
        auto [x, y] = ind_alleles(s, st, u, v);
        alle_x[uv][s][st] = x;
        alle_y[uv][s][st] = y;
      }
    }
  }

  // Prior log-prob per site and state
  std::vector<std::array<double, 16>> prior_lp(n);
  for (int t = 0; t < n; ++t) {
    double lf1 = std::log(freq[t]);
    double lf0 = std::log(1.0 - freq[t]);
    for (int st = 0; st < 16; ++st) {
      int ones = ((st >> 0) & 1) + ((st >> 1) & 1) + ((st >> 2) & 1) + ((st >> 3) & 1);
      prior_lp[t][st] = ones * lf1 + (4 - ones) * lf0;
    }
  }

  double logZ[4];
  std::array<double, 4> uv_post{};

  // Per-uv storage for genotype, cis, and MAP/MBR
  struct UVData {
    std::vector<std::array<double, 16>> U;
    std::vector<std::array<double, 256>> P2;
    std::vector<std::array<double, 4096>> P3;
    std::vector<bool> has_p3;
    std::vector<std::array<double, 256>> alpha;
    std::vector<std::array<double, 256>> beta;
    std::vector<double> scale_m;
    std::vector<double> scale_z;
    std::vector<int> map_states;
    double map_lp = kNegInf;
  };
  UVData uvd[4];

  for (int uv = 0; uv < 4; ++uv) {
    auto& D = uvd[uv];
    D.U.assign(n, {});
    D.P2.assign(n, {});
    D.P3.assign(n, {});
    D.has_p3.assign(n, false);
    for (int t = 0; t < n; ++t) {
      D.U[t] = prior_lp[t];
      D.P2[t].fill(0.0);
      D.P3[t].fill(0.0);
    }

    // Accumulate unary reads
    for (int t = 0; t < n; ++t) {
      for (int r : reads_u[t]) {
        const auto& f = reads[r];
        const auto& w = f.evidence[0];
        for (int st = 0; st < 16; ++st) {
          int x = alle_x[uv][f.sample][st];
          int y = alle_y[uv][f.sample][st];
          double p = 0.5 * (w[x] + w[y]);
          D.U[t][st] = (p > 0.0) ? (D.U[t][st] + std::log(p)) : kNegInf;
        }
      }
    }

    // Accumulate span-1 reads (sites {t-1, t})
    for (int t = 1; t < n; ++t) {
      for (int r : reads_p2[t]) {
        const auto& f = reads[r];
        const double sp = f.split;
        const auto& w0 = f.evidence[0];
        const auto& w1 = f.evidence[1];
        for (int s0 = 0; s0 < 16; ++s0) {
          int x0 = alle_x[uv][f.sample][s0], y0 = alle_y[uv][f.sample][s0];
          double m0 = 0.5 * (w0[x0] + w0[y0]);
          for (int s1 = 0; s1 < 16; ++s1) {
            int x1 = alle_x[uv][f.sample][s1], y1 = alle_y[uv][f.sample][s1];
            double unsplit = 0.5 * (w0[x0] * w1[x1] + w0[y0] * w1[y1]);
            double split_p = m0 * 0.5 * (w1[x1] + w1[y1]);
            double p = (1.0 - sp) * unsplit + sp * split_p;
            int idx = (s0 << 4) | s1;
            D.P2[t][idx] = (p > 0.0) ? (D.P2[t][idx] + std::log(p)) : kNegInf;
          }
        }
      }
    }

    // Accumulate span-2 reads (sites {t-2, t} or {t-2, t-1, t})
    for (int t = 2; t < n; ++t) {
      if (reads_p3[t].empty()) continue;
      D.has_p3[t] = true;
      for (int r : reads_p3[t]) {
        const auto& f = reads[r];
        const double sp = f.split;
        const int k = static_cast<int>(f.sites.size());
        if (k == 2) {
          // sites are {t-2, t}
          const auto& w0 = f.evidence[0];
          const auto& w2 = f.evidence[1];
          for (int s0 = 0; s0 < 16; ++s0) {
            int x0 = alle_x[uv][f.sample][s0], y0 = alle_y[uv][f.sample][s0];
            double m0 = 0.5 * (w0[x0] + w0[y0]);
            for (int s2 = 0; s2 < 16; ++s2) {
              int x2 = alle_x[uv][f.sample][s2], y2 = alle_y[uv][f.sample][s2];
              double unsplit = 0.5 * (w0[x0] * w2[x2] + w0[y0] * w2[y2]);
              double split_p = m0 * 0.5 * (w2[x2] + w2[y2]);
              double p = (1.0 - sp) * unsplit + sp * split_p;
              double lp = (p > 0.0) ? std::log(p) : kNegInf;
              for (int s1 = 0; s1 < 16; ++s1) {
                int idx = (s0 << 8) | (s1 << 4) | s2;
                D.P3[t][idx] = (lp <= kNegInf * 0.5 || D.P3[t][idx] <= kNegInf * 0.5)
                                   ? kNegInf
                                   : (D.P3[t][idx] + lp);
              }
            }
          }
        } else {
          // k == 3, sites are {t-2, t-1, t}
          const auto& w0 = f.evidence[0];
          const auto& w1 = f.evidence[1];
          const auto& w2 = f.evidence[2];
          for (int s0 = 0; s0 < 16; ++s0) {
            int x0 = alle_x[uv][f.sample][s0], y0 = alle_y[uv][f.sample][s0];
            double m0 = 0.5 * (w0[x0] + w0[y0]);
            for (int s1 = 0; s1 < 16; ++s1) {
              int x1 = alle_x[uv][f.sample][s1], y1 = alle_y[uv][f.sample][s1];
              double m01 = m0 * 0.5 * (w1[x1] + w1[y1]);
              double u01x = w0[x0] * w1[x1];
              double u01y = w0[y0] * w1[y1];
              for (int s2 = 0; s2 < 16; ++s2) {
                int x2 = alle_x[uv][f.sample][s2], y2 = alle_y[uv][f.sample][s2];
                double unsplit = 0.5 * (u01x * w2[x2] + u01y * w2[y2]);
                double split_p = m01 * 0.5 * (w2[x2] + w2[y2]);
                double p = (1.0 - sp) * unsplit + sp * split_p;
                int idx = (s0 << 8) | (s1 << 4) | s2;
                D.P3[t][idx] = (p > 0.0 && D.P3[t][idx] > kNegInf * 0.5)
                                   ? (D.P3[t][idx] + std::log(p))
                                   : kNegInf;
              }
            }
          }
        }
      }
    }

    // Forward pass (order-2 HMM, state at step t >= 1 is (s_{t-1}, s_t))
    D.alpha.assign(n, {});
    D.beta.assign(n, {});
    D.scale_m.assign(n, 0.0);
    D.scale_z.assign(n, 1.0);

    double m1 = kNegInf;
    std::array<double, 256> lp1;
    for (int s0 = 0; s0 < 16; ++s0) {
      for (int s1 = 0; s1 < 16; ++s1) {
        int idx = (s0 << 4) | s1;
        double lp = D.U[0][s0] + D.U[1][s1] + D.P2[1][idx];
        if (D.U[0][s0] <= kNegInf * 0.5 || D.U[1][s1] <= kNegInf * 0.5 ||
            D.P2[1][idx] <= kNegInf * 0.5)
          lp = kNegInf;
        lp1[idx] = lp;
        if (lp > m1) m1 = lp;
      }
    }
    D.scale_m[1] = m1;
    double z1 = 0.0;
    for (int idx = 0; idx < 256; ++idx) {
      double v = (lp1[idx] <= kNegInf * 0.5) ? 0.0 : std::exp(lp1[idx] - m1);
      D.alpha[1][idx] = v;
      z1 += v;
    }
    double total_logZ = (z1 > 0.0) ? (m1 + std::log(z1)) : kNegInf;
    D.scale_z[1] = z1;
    if (z1 > 0.0) {
      for (int idx = 0; idx < 256; ++idx) D.alpha[1][idx] /= z1;
    }

    // Also run Viterbi simultaneously
    std::vector<std::array<double, 256>> vit(n);
    std::vector<std::array<uint8_t, 256>> back(n);
    vit[1] = lp1;

    for (int t = 2; t < n; ++t) {
      double mt = kNegInf;
      if (D.has_p3[t]) {
        for (int s0 = 0; s0 < 16; ++s0) {
          for (int s1 = 0; s1 < 16; ++s1) {
            for (int s2 = 0; s2 < 16; ++s2) {
              int idx2 = (s1 << 4) | s2;
              int idx3 = (s0 << 8) | idx2;
              double lp = D.U[t][s2] + D.P2[t][idx2] + D.P3[t][idx3];
              if (D.U[t][s2] <= kNegInf * 0.5 || D.P2[t][idx2] <= kNegInf * 0.5 ||
                  D.P3[t][idx3] <= kNegInf * 0.5)
                lp = kNegInf;
              D.P3[t][idx3] = lp;
              if (lp > mt) mt = lp;
            }
          }
        }
      } else {
        for (int s1 = 0; s1 < 16; ++s1) {
          for (int s2 = 0; s2 < 16; ++s2) {
            int idx2 = (s1 << 4) | s2;
            double lp = D.U[t][s2] + D.P2[t][idx2];
            if (D.U[t][s2] <= kNegInf * 0.5 || D.P2[t][idx2] <= kNegInf * 0.5) lp = kNegInf;
            D.P2[t][idx2] = lp;
            if (lp > mt) mt = lp;
          }
        }
      }
      D.scale_m[t] = mt;

      double zt = 0.0;
      if (D.has_p3[t]) {
        for (int s1 = 0; s1 < 16; ++s1) {
          for (int s2 = 0; s2 < 16; ++s2) {
            int idx2 = (s1 << 4) | s2;
            double acc = 0.0;
            double best_v = kNegInf;
            uint8_t best_s0 = 0;
            for (int s0 = 0; s0 < 16; ++s0) {
              double lp = D.P3[t][(s0 << 8) | idx2];
              int prev_idx = (s0 << 4) | s1;
              if (lp > kNegInf * 0.5) {
                acc += D.alpha[t - 1][prev_idx] * std::exp(lp - mt);
                double cand = vit[t - 1][prev_idx] + lp;
                if (cand > best_v) {
                  best_v = cand;
                  best_s0 = static_cast<uint8_t>(s0);
                }
              }
            }
            D.alpha[t][idx2] = acc;
            zt += acc;
            vit[t][idx2] = best_v;
            back[t][idx2] = best_s0;
          }
        }
      } else {
        // P2-only transition: factorizes!
        double sum_a[16] = {};
        double best_prev_v[16];
        uint8_t best_prev_s0[16];
        for (int s1 = 0; s1 < 16; ++s1) {
          double sa = 0.0;
          double bv = kNegInf;
          uint8_t bs0 = 0;
          for (int s0 = 0; s0 < 16; ++s0) {
            int prev_idx = (s0 << 4) | s1;
            sa += D.alpha[t - 1][prev_idx];
            if (vit[t - 1][prev_idx] > bv) {
              bv = vit[t - 1][prev_idx];
              bs0 = static_cast<uint8_t>(s0);
            }
          }
          sum_a[s1] = sa;
          best_prev_v[s1] = bv;
          best_prev_s0[s1] = bs0;
        }
        for (int s1 = 0; s1 < 16; ++s1) {
          for (int s2 = 0; s2 < 16; ++s2) {
            int idx2 = (s1 << 4) | s2;
            double lp = D.P2[t][idx2];
            double w = (lp <= kNegInf * 0.5) ? 0.0 : std::exp(lp - mt);
            D.alpha[t][idx2] = sum_a[s1] * w;
            zt += D.alpha[t][idx2];
            vit[t][idx2] = (lp <= kNegInf * 0.5 || best_prev_v[s1] <= kNegInf * 0.5)
                               ? kNegInf
                               : (best_prev_v[s1] + lp);
            back[t][idx2] = best_prev_s0[s1];
          }
        }
      }
      D.scale_z[t] = zt;
      if (zt > 0.0 && total_logZ > kNegInf * 0.5) {
        total_logZ += mt + std::log(zt);
        for (int idx = 0; idx < 256; ++idx) D.alpha[t][idx] /= zt;
      } else {
        total_logZ = kNegInf;
      }
    }

    logZ[uv] = total_logZ;

    // Viterbi traceback
    int best_last = 0;
    double best_score = kNegInf;
    for (int idx = 0; idx < 256; ++idx) {
      if (vit[n - 1][idx] > best_score) {
        best_score = vit[n - 1][idx];
        best_last = idx;
      }
    }
    D.map_lp = best_score;
    D.map_states.assign(n, 0);
    D.map_states[n - 1] = best_last & 15;
    D.map_states[n - 2] = (best_last >> 4) & 15;
    for (int t = n - 1; t >= 2; --t) {
      int idx2 = (D.map_states[t - 1] << 4) | D.map_states[t];
      D.map_states[t - 2] = back[t][idx2];
    }

    // Backward pass
    D.beta[n - 1].fill(1.0);
    for (int t = n - 2; t >= 1; --t) {
      double mt = D.scale_m[t + 1];
      double zt = D.scale_z[t + 1];
      double inv_z = (zt > 0.0) ? (1.0 / zt) : 0.0;
      if (D.has_p3[t + 1]) {
        for (int s0 = 0; s0 < 16; ++s0) {
          for (int s1 = 0; s1 < 16; ++s1) {
            double acc = 0.0;
            int base = (s0 << 8) | (s1 << 4);
            for (int s2 = 0; s2 < 16; ++s2) {
              double lp = D.P3[t + 1][base | s2];
              if (lp > kNegInf * 0.5) {
                acc += std::exp(lp - mt) * D.beta[t + 1][(s1 << 4) | s2];
              }
            }
            D.beta[t][(s0 << 4) | s1] = acc * inv_z;
          }
        }
      } else {
        double b_s1[16] = {};
        for (int s1 = 0; s1 < 16; ++s1) {
          double acc = 0.0;
          for (int s2 = 0; s2 < 16; ++s2) {
            int idx2 = (s1 << 4) | s2;
            double lp = D.P2[t + 1][idx2];
            if (lp > kNegInf * 0.5) {
              acc += std::exp(lp - mt) * D.beta[t + 1][idx2];
            }
          }
          b_s1[s1] = acc * inv_z;
        }
        for (int s0 = 0; s0 < 16; ++s0) {
          for (int s1 = 0; s1 < 16; ++s1) {
            D.beta[t][(s0 << 4) | s1] = b_s1[s1];
          }
        }
      }
    }
  }

  // Posterior over (u, v)
  double max_lz = std::max({logZ[0], logZ[1], logZ[2], logZ[3]});
  double sum_uv = 0.0;
  for (int uv = 0; uv < 4; ++uv) {
    uv_post[uv] = (logZ[uv] <= kNegInf * 0.5) ? 0.0 : std::exp(logZ[uv] - max_lz);
    sum_uv += uv_post[uv];
  }
  if (sum_uv > 0.0) {
    for (int uv = 0; uv < 4; ++uv) uv_post[uv] /= sum_uv;
  } else {
    uv_post.fill(0.25);
  }

  Calls out;
  out.genotype.assign(4 * n, {0.0, 0.0, 0.0});
  const int num_pairs = n * (n - 1) / 2;
  std::vector<double> cis_num(4 * num_pairs, 0.0), het_den(4 * num_pairs, 0.0);

  // Pair index helper
  auto pair_idx = [n](int i, int j) {
    return i * (2 * n - i - 1) / 2 + (j - i - 1);
  };

  // Marginal genotypes & exact pairwise cis probabilities
  for (int uv = 0; uv < 4; ++uv) {
    if (uv_post[uv] <= 0.0) continue;
    const auto& D = uvd[uv];
    const double wuv = uv_post[uv];

    // Site 0 from step 1
    {
      double marg[16] = {};
      for (int s0 = 0; s0 < 16; ++s0) {
        double acc = 0.0;
        for (int s1 = 0; s1 < 16; ++s1) {
          int idx = (s0 << 4) | s1;
          acc += D.alpha[1][idx] * D.beta[1][idx];
        }
        marg[s0] = acc;
      }
      for (int p = 0; p < 4; ++p) {
        for (int st = 0; st < 16; ++st) {
          int g = alle_x[uv][p][st] + alle_y[uv][p][st];
          out.genotype[p * n + 0][g] += wuv * marg[st];
        }
      }
    }
    // Sites t = 1..n-1 from step t
    for (int t = 1; t < n; ++t) {
      double marg[16] = {};
      for (int s1 = 0; s1 < 16; ++s1) {
        double acc = 0.0;
        for (int s0 = 0; s0 < 16; ++s0) {
          int idx = (s0 << 4) | s1;
          acc += D.alpha[t][idx] * D.beta[t][idx];
        }
        marg[s1] = acc;
      }
      for (int p = 0; p < 4; ++p) {
        for (int st = 0; st < 16; ++st) {
          int g = alle_x[uv][p][st] + alle_y[uv][p][st];
          out.genotype[p * n + t][g] += wuv * marg[st];
        }
      }
    }

    // Exact pairwise cis via 8-channel forward propagation from each i
    // Precompute scaled transition weights for t = 2..n-1
    std::vector<std::array<double, 256>> W2(n);
    std::vector<std::array<double, 4096>> W3(n);
    for (int t = 2; t < n; ++t) {
      double mt = D.scale_m[t];
      double inv_z = (D.scale_z[t] > 0.0) ? (1.0 / D.scale_z[t]) : 0.0;
      if (D.has_p3[t]) {
        for (int idx = 0; idx < 4096; ++idx) {
          double lp = D.P3[t][idx];
          W3[t][idx] = (lp <= kNegInf * 0.5) ? 0.0 : std::exp(lp - mt) * inv_z;
        }
      } else {
        for (int idx = 0; idx < 256; ++idx) {
          double lp = D.P2[t][idx];
          W2[t][idx] = (lp <= kNegInf * 0.5) ? 0.0 : std::exp(lp - mt) * inv_z;
        }
      }
    }

    // F[idx][ch], ch = 2*p + orient (0: (0,1), 1: (1,0))
    std::array<std::array<double, 8>, 256> F_cur{}, F_nxt{};
    for (int i = 0; i < n - 1; ++i) {
      for (auto& row : F_cur) row.fill(0.0);
      int start_t = (i == 0) ? 1 : i;
      if (i == 0) {
        for (int s0 = 0; s0 < 16; ++s0) {
          for (int s1 = 0; s1 < 16; ++s1) {
            int idx = (s0 << 4) | s1;
            double a = D.alpha[1][idx];
            if (a == 0.0) continue;
            for (int p = 0; p < 4; ++p) {
              int x = alle_x[uv][p][s0], y = alle_y[uv][p][s0];
              if (x != y) F_cur[idx][2 * p + x] = a;
            }
          }
        }
        // Score j = 1 immediately
        int pidx = pair_idx(0, 1);
        for (int s0 = 0; s0 < 16; ++s0) {
          for (int s1 = 0; s1 < 16; ++s1) {
            int idx = (s0 << 4) | s1;
            double b = D.beta[1][idx] * wuv;
            if (b == 0.0) continue;
            for (int p = 0; p < 4; ++p) {
              int x = alle_x[uv][p][s1], y = alle_y[uv][p][s1];
              if (x != y) {
                double f0 = F_cur[idx][2 * p + 0] * b;
                double f1 = F_cur[idx][2 * p + 1] * b;
                het_den[p * num_pairs + pidx] += f0 + f1;
                cis_num[p * num_pairs + pidx] += (x == 0) ? f0 : f1;
              }
            }
          }
        }
      } else {
        for (int s0 = 0; s0 < 16; ++s0) {
          for (int s1 = 0; s1 < 16; ++s1) {
            int idx = (s0 << 4) | s1;
            double a = D.alpha[i][idx];
            if (a == 0.0) continue;
            for (int p = 0; p < 4; ++p) {
              int x = alle_x[uv][p][s1], y = alle_y[uv][p][s1];
              if (x != y) F_cur[idx][2 * p + x] = a;
            }
          }
        }
      }

      for (int j = start_t + 1; j < n; ++j) {
        if (D.has_p3[j]) {
          for (int s1 = 0; s1 < 16; ++s1) {
            for (int s2 = 0; s2 < 16; ++s2) {
              int idx2 = (s1 << 4) | s2;
              auto& dst = F_nxt[idx2];
              dst.fill(0.0);
              for (int s0 = 0; s0 < 16; ++s0) {
                double w = W3[j][(s0 << 8) | idx2];
                if (w == 0.0) continue;
                const auto& src = F_cur[(s0 << 4) | s1];
                for (int ch = 0; ch < 8; ++ch) dst[ch] += src[ch] * w;
              }
            }
          }
        } else {
          std::array<std::array<double, 8>, 16> sum_f{};
          for (int s1 = 0; s1 < 16; ++s1) {
            sum_f[s1].fill(0.0);
            for (int s0 = 0; s0 < 16; ++s0) {
              const auto& src = F_cur[(s0 << 4) | s1];
              for (int ch = 0; ch < 8; ++ch) sum_f[s1][ch] += src[ch];
            }
          }
          for (int s1 = 0; s1 < 16; ++s1) {
            for (int s2 = 0; s2 < 16; ++s2) {
              int idx2 = (s1 << 4) | s2;
              double w = W2[j][idx2];
              for (int ch = 0; ch < 8; ++ch) F_nxt[idx2][ch] = sum_f[s1][ch] * w;
            }
          }
        }
        F_cur.swap(F_nxt);

        int pidx = pair_idx(i, j);
        for (int s0 = 0; s0 < 16; ++s0) {
          for (int s1 = 0; s1 < 16; ++s1) {
            int idx = (s0 << 4) | s1;
            double b = D.beta[j][idx] * wuv;
            if (b == 0.0) continue;
            for (int p = 0; p < 4; ++p) {
              int x = alle_x[uv][p][s1], y = alle_y[uv][p][s1];
              if (x != y) {
                double f0 = F_cur[idx][2 * p + 0] * b;
                double f1 = F_cur[idx][2 * p + 1] * b;
                het_den[p * num_pairs + pidx] += f0 + f1;
                cis_num[p * num_pairs + pidx] += (x == 0) ? f0 : f1;
              }
            }
          }
        }
      }
    }
  }

  // Normalize genotypes and cis
  for (auto& g : out.genotype) {
    double s = g[0] + g[1] + g[2];
    if (s > 0.0) {
      g[0] /= s;
      g[1] /= s;
      g[2] /= s;
    } else {
      g = {0.25, 0.5, 0.25};
    }
  }
  out.cis.assign(4 * num_pairs, 0.5);
  for (int idx = 0; idx < 4 * num_pairs; ++idx) {
    if (het_den[idx] > 1e-18) {
      double c = cis_num[idx] / het_den[idx];
      out.cis[idx] = std::clamp(c, 0.0, 1.0);
    }
  }

  // Decode hard calls (A, B, C, D, u, v):
  // Draw S=64 deterministic exact posterior samples via exact backward sampling,
  // then pick best among Viterbi paths + coordinate-descent MBR refinement.
  struct Sample {
    int uv;
    std::array<uint8_t, 16> st;
  };
  constexpr int kSamples = 64;
  std::vector<Sample> samples;
  samples.reserve(kSamples);

  uint64_t rng = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(n) * 0xbf58476d1ce4e5b9ULL ^
                 static_cast<uint64_t>(reads.size()) * 0x94d049bb133111ebULL;
  auto next_u01 = [&rng]() -> double {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    uint64_t x = rng * 2685821657736338717ULL;
    return static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
  };

  for (int k = 0; k < kSamples; ++k) {
    double r_uv = (k + 0.5) / kSamples;  // stratified over uv!
    int uv = 3;
    double acc = 0.0;
    for (int i = 0; i < 4; ++i) {
      acc += uv_post[i];
      if (r_uv <= acc) {
        uv = i;
        break;
      }
    }
    const auto& D = uvd[uv];
    Sample smp;
    smp.uv = uv;
    // Sample (s_{n-2}, s_{n-1}) from alpha[n-1]
    double r_end = next_u01();
    double a_acc = 0.0;
    int last_idx = 0;
    for (int idx = 0; idx < 256; ++idx) {
      a_acc += D.alpha[n - 1][idx];
      if (r_end <= a_acc) {
        last_idx = idx;
        break;
      }
    }
    smp.st[n - 1] = static_cast<uint8_t>(last_idx & 15);
    smp.st[n - 2] = static_cast<uint8_t>((last_idx >> 4) & 15);
    for (int t = n - 1; t >= 2; --t) {
      int s1 = smp.st[t - 1];
      int s2 = smp.st[t];
      int idx2 = (s1 << 4) | s2;
      double mt = D.scale_m[t];
      double w[16];
      double ws = 0.0;
      for (int s0 = 0; s0 < 16; ++s0) {
        double lp = D.has_p3[t] ? D.P3[t][(s0 << 8) | idx2] : D.P2[t][idx2];
        double val = (lp <= kNegInf * 0.5) ? 0.0 : D.alpha[t - 1][(s0 << 4) | s1] * std::exp(lp - mt);
        w[s0] = val;
        ws += val;
      }
      double r_s = next_u01() * ws;
      double w_acc = 0.0;
      int chosen = 0;
      for (int s0 = 0; s0 < 16; ++s0) {
        w_acc += w[s0];
        if (r_s <= w_acc) {
          chosen = s0;
          break;
        }
      }
      smp.st[t - 2] = static_cast<uint8_t>(chosen);
    }
    samples.push_back(smp);
  }

  // Objective: combined expected (GErr + 1.5 * Path) over posterior samples
  auto eval_loss = [&](int cand_uv, const std::vector<int>& cand_st) -> double {
    double gerr = 0.0, path = 0.0;
    for (const auto& smp : samples) {
      for (int p = 0; p < 4; ++p) {
        int d_same = 0, d_swap = 0;
        for (int t = 0; t < n; ++t) {
          int cx = alle_x[cand_uv][p][cand_st[t]];
          int cy = alle_y[cand_uv][p][cand_st[t]];
          int tx = alle_x[smp.uv][p][smp.st[t]];
          int ty = alle_y[smp.uv][p][smp.st[t]];
          if (cx + cy != tx + ty) gerr += 1.0;
          d_same += (cx != tx) + (cy != ty);
          d_swap += (cx != ty) + (cy != tx);
        }
        path += std::min(d_same, d_swap);
      }
    }
    return gerr + 0.75 * path;  // equal weight per unit GErr and Path (Path has 2x denom)
  };

  int best_uv = 0;
  std::vector<int> best_st = uvd[0].map_states;
  double best_obj = eval_loss(0, best_st);
  for (int uv = 1; uv < 4; ++uv) {
    double obj = eval_loss(uv, uvd[uv].map_states);
    if (obj < best_obj) {
      best_obj = obj;
      best_uv = uv;
      best_st = uvd[uv].map_states;
    }
  }
  // Coordinate descent over sites + uv
  for (int pass = 0; pass < 2; ++pass) {
    bool improved = false;
    for (int t = 0; t < n; ++t) {
      int orig = best_st[t];
      int chosen = orig;
      for (int st = 0; st < 16; ++st) {
        if (st == orig) continue;
        best_st[t] = st;
        double obj = eval_loss(best_uv, best_st);
        if (obj < best_obj - 1e-12) {
          best_obj = obj;
          chosen = st;
          improved = true;
        }
      }
      best_st[t] = chosen;
    }
    for (int uv = 0; uv < 4; ++uv) {
      if (uv == best_uv) continue;
      double obj = eval_loss(uv, best_st);
      if (obj < best_obj - 1e-12) {
        best_obj = obj;
        best_uv = uv;
        improved = true;
      }
    }
    if (!improved) break;
  }

  out.paths.fill(std::string(n, '0'));
  for (int t = 0; t < n; ++t) {
    out.paths[0][t] = ((best_st[t] >> 0) & 1) ? '1' : '0';
    out.paths[1][t] = ((best_st[t] >> 1) & 1) ? '1' : '0';
    out.paths[2][t] = ((best_st[t] >> 2) & 1) ? '1' : '0';
    out.paths[3][t] = ((best_st[t] >> 3) & 1) ? '1' : '0';
  }
  out.paternal = best_uv & 1;
  out.maternal = (best_uv >> 1) & 1;
  return out;
}

}  // namespace spoa
