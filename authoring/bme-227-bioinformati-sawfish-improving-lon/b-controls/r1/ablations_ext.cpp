// Independent blind exact Bayes reference extension (for Role B calibration only)
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <algorithm>
#include <array>
#include <string>
#include <vector>

namespace spoa {

namespace {

constexpr double NEG_INF = -1e300;

inline double log_add(double a, double b) {
  if (a <= NEG_INF * 0.5) return b;
  if (b <= NEG_INF * 0.5) return a;
  if (a < b) std::swap(a, b);
  return a + std::log1p(std::exp(b - a));
}

inline double log_sub_prob(int matches, int mismatches, double sub) {
  double res = 0.0;
  if (matches > 0) {
    if (sub >= 1.0) return NEG_INF;
    res += matches * std::log(1.0 - sub);
  }
  if (mismatches > 0) {
    if (sub <= 0.0) return NEG_INF;
    res += mismatches * std::log(sub / 3.0);
  }
  return res;
}

double seq_log_lik(const std::string& obs, const std::string& tmpl, const Noise& nz) {
  int tlen = static_cast<int>(tmpl.size());
  int start = 0, L = tlen;
  if (nz.anchor > 0) {
    L = std::min(nz.anchor, tlen);
  } else if (nz.anchor < 0) {
    L = std::min(-nz.anchor, tlen);
    start = tlen - L;
  }
  int M = static_cast<int>(obs.size());
  if (std::abs(M - L) > 1) return NEG_INF;

  if (M == L) {
    if (nz.gap >= 1.0) return NEG_INF;
    int mis = 0;
    for (int i = 0; i < L; ++i) {
      if (obs[i] != tmpl[start + i]) ++mis;
    }
    return std::log(1.0 - nz.gap) + log_sub_prob(L - mis, mis, nz.substitution);
  }
  if (nz.gap <= 0.0) return NEG_INF;

  if (M == L - 1) {
    // Delete one position p in [0, L-1] from retained template
    std::vector<int> pref(L, 0), suff(L, 0);
    for (int i = 0; i < M; ++i) {
      pref[i + 1] = pref[i] + (obs[i] != tmpl[start + i] ? 1 : 0);
    }
    for (int i = M - 1; i >= 0; --i) {
      suff[i] = (i + 1 < M ? suff[i + 1] : 0) + (obs[i] != tmpl[start + i + 1] ? 1 : 0);
    }
    double sum_ll = NEG_INF;
    for (int p = 0; p < L; ++p) {
      int mis = pref[p] + (p < M ? suff[p] : 0);
      double ll = log_sub_prob(M - mis, mis, nz.substitution);
      sum_ll = log_add(sum_ll, ll);
    }
    if (sum_ll <= NEG_INF * 0.5) return NEG_INF;
    return std::log(nz.gap / (2.0 * L)) + sum_ll;
  } else {
    // M == L + 1: insert one uniform base at boundary p in [0, L]
    std::vector<int> pref(L + 1, 0), suff(L + 1, 0);
    for (int i = 0; i < L; ++i) {
      pref[i + 1] = pref[i] + (obs[i] != tmpl[start + i] ? 1 : 0);
    }
    for (int i = L - 1; i >= 0; --i) {
      suff[i] = suff[i + 1] + (obs[i + 1] != tmpl[start + i] ? 1 : 0);
    }
    double sum_ll = NEG_INF;
    for (int p = 0; p <= L; ++p) {
      int mis = pref[p] + suff[p];
      double ll = log_sub_prob(L - mis, mis, nz.substitution);
      sum_ll = log_add(sum_ll, ll);
    }
    if (sum_ll <= NEG_INF * 0.5) return NEG_INF;
    return std::log(nz.gap / (8.0 * (L + 1))) + sum_ll;
  }
}

inline int sample_alleles(int x, int s, int u, int v) {
  // Returns 2-bit: bit 0 = h0, bit 1 = h1
  if (s == 0) return (x & 1) | ((x & 2));
  if (s == 1) return ((x >> 2) & 1) | (((x >> 3) & 1) << 1);
  if (s == 2) return (x & 1) | (((x >> 2) & 1) << 1);
  int h0 = (u == 0) ? (x & 1) : ((x >> 1) & 1);
  int h1 = (v == 0) ? ((x >> 2) & 1) : ((x >> 3) & 1);
  return h0 | (h1 << 1);
}

struct XorShift64 {
  uint64_t s;
  explicit XorShift64(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  inline uint64_t next() {
    uint64_t x = s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return s = x;
  }
  inline double uniform() {
    return (next() >> 11) * (1.0 / 9007199254740992.0);
  }
};

}  // namespace

std::vector<Pair> Graph::Evidence(const std::vector<Noise>& noise) {
  auto extract = [&](std::uint32_t label) -> std::string {
    std::string s;
    if (label >= sequences_.size() || !sequences_[label]) return s;
    Node* cur = sequences_[label];
    while (cur) {
      s.push_back(static_cast<char>(decoder_[cur->code]));
      cur = cur->Successor(label);
    }
    return s;
  };

  std::string t0 = extract(0);
  std::string t1 = extract(1);
  std::vector<Pair> out(noise.size(), {0.5, 0.5});

  auto edit_dist = [](const std::string& a, const std::string& b) -> int {
    int n = a.size(), m = b.size();
    std::vector<int> dp(m + 1);
    for (int j = 0; j <= m; ++j) dp[j] = j;
    for (int i = 1; i <= n; ++i) {
      int prev = dp[0]; dp[0] = i;
      for (int j = 1; j <= m; ++j) {
        int cur = dp[j];
        int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
        dp[j] = std::min({dp[j] + 1, dp[j - 1] + 1, prev + cost});
        prev = cur;
      }
    }
    return dp[m];
  };
  for (size_t r = 0; r < noise.size(); ++r) {
    std::string obs = extract(static_cast<std::uint32_t>(r + 2));
#ifdef ABLATE_NAIVE_EV
    int d0 = edit_dist(obs, t0), d1 = edit_dist(obs, t1);
    double sc0 = -2.0 * d0, sc1 = -2.0 * d1;
    double mx = std::max(sc0, sc1);
    double w0 = std::exp(sc0 - mx), w1 = std::exp(sc1 - mx);
#else
    double ll0 = seq_log_lik(obs, t0, noise[r]);
    double ll1 = seq_log_lik(obs, t1, noise[r]);
    double mx = std::max(ll0, ll1);
    if (mx <= NEG_INF * 0.5) {
      out[r] = {0.5, 0.5};
      continue;
    }
    double p0 = (ll0 <= NEG_INF * 0.5) ? 0.0 : std::exp(ll0 - mx);
    double p1 = (ll1 <= NEG_INF * 0.5) ? 0.0 : std::exp(ll1 - mx);
    double al = noise[r].alias;
    double w0 = (1.0 - al) * p0 + al * p1;
    double w1 = (1.0 - al) * p1 + al * p0;
#endif
    double sm = w0 + w1;
    if (sm <= 0.0 || !std::isfinite(sm)) {
      out[r] = {0.5, 0.5};
    } else {
      out[r] = {w0 / sm, w1 / sm};
    }
  }
  return out;
}

Calls Graph::Resolve(const std::vector<double>& freq, const std::vector<Fragment>& reads) {
  int n = static_cast<int>(freq.size());
  const auto& panel = reads.front().panel;

  // Group reads by last site and sample
  std::vector<std::vector<int>> reads_at(n);
  std::vector<bool> has_span2(n, false);
  for (int r = 0; r < static_cast<int>(reads.size()); ++r) {
    const auto& f = reads[r];
    int last = f.sites.back();
    reads_at[last].push_back(r);
    if (last - f.sites.front() == 2) has_span2[last] = true;
  }

  // Precompute per-site, per-sample emission tables:
  // E[j][s][a2][a1][a0][z] where a2,a1,a0 in 0..3, z in 0..1
  // If !has_span2[j], only a2=0 is used (actually we fill only needed dimensions).
  // Use scaled probabilities per (j, s) to prevent underflow.
  std::vector<std::array<std::vector<double>, 4>> E(n);
  std::vector<std::array<int, 4>> sample_span(n);
  for (int j = 0; j < n; ++j) {
    sample_span[j] = {0, 0, 0, 0};
    for (int r : reads_at[j]) {
      int sp = j - reads[r].sites.front();
      if (sp > sample_span[j][reads[r].sample]) sample_span[j][reads[r].sample] = sp;
    }
    for (int s = 0; s < 4; ++s) {
      int sp = sample_span[j][s];
      int sz = (sp == 2 ? 64 : (sp == 1 ? 16 : 4)) * 2;
      E[j][s].assign(sz, 0.0);
      const auto& d = panel[j].sample[s];
      double exp_s = d.exposure;
      double leak = panel[j].leakage;
      int chg = panel[j].change;
      int c0 = d.count[0], c1 = d.count[1];

      // Precompute depth log-lik for (a0, z)
      double depth_ll[4][2];
      for (int a0 = 0; a0 < 4; ++a0) {
        int C0 = 1 + chg * (a0 & 1);
        int C1 = 1 + chg * ((a0 >> 1) & 1);
        for (int z = 0; z < 2; ++z) {
          int h_b0 = z;       // bin 0 refers to h = 0 XOR z
          int h_b1 = 1 - z;   // bin 1 refers to h = 1 XOR z
          double Ch0 = (h_b0 == 0) ? C0 : C1;
          double Ch1 = (h_b1 == 0) ? C0 : C1;
          double lam0 = 0.15 + exp_s * ((1.0 - leak) * Ch0 + leak * Ch1);
          double lam1 = 0.15 + exp_s * ((1.0 - leak) * Ch1 + leak * Ch0);
          depth_ll[a0][z] = (c0 > 0 ? c0 * std::log(lam0) : 0.0) - lam0
                          + (c1 > 0 ? c1 * std::log(lam1) : 0.0) - lam1;
        }
      }

      // Collect molecules for (j, s)
      std::vector<int> s_reads;
      for (int r : reads_at[j]) {
        if (reads[r].sample == s) s_reads.push_back(r);
      }

      double max_ll = NEG_INF;
      std::vector<double> lls(sz, 0.0);
      int n_a2 = (sp == 2 ? 4 : 1);
      int n_a1 = (sp >= 1 ? 4 : 1);
      for (int a2 = 0; a2 < n_a2; ++a2) {
        for (int a1 = 0; a1 < n_a1; ++a1) {
          for (int a0 = 0; a0 < 4; ++a0) {
            int a_arr[3] = {a0, a1, a2}; // indexed by offset (j - site)
            for (int z = 0; z < 2; ++z) {
              double ll = depth_ll[a0][z];
              bool zero = false;
              for (int r : s_reads) {
                const auto& f = reads[r];
                int k = static_cast<int>(f.sites.size());
                // Non-split
                double W0 = 1.0, W1 = 1.0;
                double prod_e0 = 1.0, prod_e1 = 1.0;
                for (int t = 0; t < k; ++t) {
                  int st = f.sites[t];
                  int off = j - st;
                  int aa = a_arr[off];
                  int x0 = aa & 1;
                  int x1 = (aa >> 1) & 1;
                  #ifdef ABLATE_NO_RET
                  double ret = 1.0;
#else
                  double ret = panel[st].retention;
#endif
                  if (x0) W0 *= ret;
                  if (x1) W1 *= ret;
                  prod_e0 *= f.evidence[t][x0];
                  prod_e1 *= f.evidence[t][x1];
                }
                double ptag0 = ((0 ^ z) == f.tag) ? (1.0 - f.tag_error) : f.tag_error;
                double ptag1 = ((1 ^ z) == f.tag) ? (1.0 - f.tag_error) : f.tag_error;
                double l_ns = (W0 * ptag0 * prod_e0 + W1 * ptag1 * prod_e1) / (W0 + W1);

                double l_mol;
                #ifdef ABLATE_NO_SPLIT
                if (true) {
#else
                if (k == 1 || f.split <= 0.0) {
#endif
                  l_mol = l_ns;
                } else {
                  double l_sp = 1.0;
                  for (int t = 0; t < k; ++t) {
                    int st = f.sites[t];
                    int off = j - st;
                    int aa = a_arr[off];
                    int x0 = aa & 1;
                    int x1 = (aa >> 1) & 1;
                    #ifdef ABLATE_NO_RET
                  double ret = 1.0;
#else
                  double ret = panel[st].retention;
#endif
                    double w0 = x0 ? ret : 1.0;
                    double w1 = x1 ? ret : 1.0;
                    double f0 = w0 * f.evidence[t][x0];
                    double f1 = w1 * f.evidence[t][x1];
                    if (t == k - 1) {
                      f0 *= ptag0;
                      f1 *= ptag1;
                    }
                    l_sp *= (f0 + f1) / (w0 + w1);
                  }
                  l_mol = (1.0 - f.split) * l_ns + f.split * l_sp;
                }
                if (l_mol <= 0.0) {
                  zero = true;
                  break;
                }
                ll += std::log(l_mol);
              }
              int idx = (((a2 * n_a1 + a1) * 4 + a0) * 2) + z;
              if (zero) {
                lls[idx] = NEG_INF;
              } else {
                lls[idx] = ll;
                if (ll > max_ll) max_ll = ll;
              }
            }
          }
        }
      }
      for (int idx = 0; idx < sz; ++idx) {
        E[j][s][idx] = (lls[idx] <= NEG_INF * 0.5) ? 0.0 : std::exp(lls[idx] - max_ll);
      }
    }
  }

  // Site priors P(x_j) for x_j in 0..15
  std::vector<std::array<double, 16>> prior(n);
  for (int j = 0; j < n; ++j) {
    double f = freq[j], q = 1.0 - f;
    for (int x = 0; x < 16; ++x) {
      double p = 1.0;
      for (int b = 0; b < 4; ++b) p *= ((x >> b) & 1) ? f : q;
      prior[j][x] = p;
    }
  }

  // keep_prev[j]: whether alpha[j] stores (x_{j-1}, x_j, z_j) vs (x_j, z_j)
  std::vector<bool> keep_prev(n, false);
  for (int j = 1; j < n - 1; ++j) {
    if (has_span2[j + 1]) keep_prev[j] = true;
  }

  // Helper to apply Z flip transition in-place to a vector of length 16 * N
  auto apply_z_flip = [&](double* arr, int num_blocks, int j) {
    double fl[4];
    #ifdef ABLATE_NO_Z
    for (int s = 0; s < 4; ++s) fl[s] = 0.5;
#else
    for (int s = 0; s < 4; ++s) fl[s] = panel[j].sample[s].flip;
#endif
    for (int blk = 0; blk < num_blocks; ++blk) {
      double* v = arr + blk * 16;
      for (int s = 0; s < 4; ++s) {
        double p = fl[s], q = 1.0 - p;
        int bit = 1 << s;
        for (int z = 0; z < 16; ++z) {
          if ((z & bit) == 0) {
            double a = v[z], b = v[z | bit];
            v[z] = q * a + p * b;
            v[z | bit] = p * a + q * b;
          }
        }
      }
    }
  };

  struct UVData {
    double logZ = NEG_INF;
    std::vector<std::vector<double>> alpha; // [j]
    std::vector<std::vector<double>> pre;   // [j] after Z flip from j-1 to j
    std::vector<std::vector<double>> beta;  // [j]
    std::vector<double> scale;
    std::vector<std::array<double, 16>> x_marg;
  };
  UVData uvd[4];

  // Precompute sample_alleles table for each uv
  int sa_tbl[4][4][16];
  for (int uv = 0; uv < 4; ++uv) {
    int u = uv & 1, v = (uv >> 1) & 1;
    for (int s = 0; s < 4; ++s)
      for (int x = 0; x < 16; ++x)
        sa_tbl[uv][s][x] = sample_alleles(x, s, u, v);
  }

  for (int uv = 0; uv < 4; ++uv) {
    auto& D = uvd[uv];
    D.alpha.resize(n);
    D.pre.resize(n);
    D.beta.resize(n);
    D.scale.assign(n, 1.0);
    D.x_marg.resize(n);

    // Build joint emission helper for site j
    auto get_E_joint_no2 = [&](int j, int x1, int x0, double out16[16]) {
      double e[4][2];
      for (int s = 0; s < 4; ++s) {
        int sp = sample_span[j][s];
        int a0 = sa_tbl[uv][s][x0];
        int a1 = (sp >= 1) ? sa_tbl[uv][s][x1] : 0;
        int base = (a1 * 4 + a0) * 2;
        e[s][0] = E[j][s][base];
        e[s][1] = E[j][s][base + 1];
      }
      for (int z = 0; z < 16; ++z) {
        out16[z] = e[0][z & 1] * e[1][(z >> 1) & 1] * e[2][(z >> 2) & 1] * e[3][(z >> 3) & 1];
      }
    };

    auto get_E_joint_2 = [&](int j, int x2, int x1, int x0, double out16[16]) {
      double e[4][2];
      for (int s = 0; s < 4; ++s) {
        int sp = sample_span[j][s];
        int a0 = sa_tbl[uv][s][x0];
        int a1 = (sp >= 1) ? sa_tbl[uv][s][x1] : 0;
        int a2 = (sp == 2) ? sa_tbl[uv][s][x2] : 0;
        int n_a1 = (sp >= 1 ? 4 : 1);
        int base = ((a2 * n_a1 + a1) * 4 + a0) * 2;
        e[s][0] = E[j][s][base];
        e[s][1] = E[j][s][base + 1];
      }
      for (int z = 0; z < 16; ++z) {
        out16[z] = e[0][z & 1] * e[1][(z >> 1) & 1] * e[2][(z >> 2) & 1] * e[3][(z >> 3) & 1];
      }
    };

    // Forward pass
    D.alpha[0].assign(256, 0.0);
    double sum0 = 0.0;
    for (int x0 = 0; x0 < 16; ++x0) {
      double ej[16];
      get_E_joint_no2(0, 0, x0, ej);
      double pr = prior[0][x0] * (1.0 / 16.0);
      for (int z = 0; z < 16; ++z) {
        double val = pr * ej[z];
        D.alpha[0][x0 * 16 + z] = val;
        sum0 += val;
      }
    }
    if (sum0 <= 0.0) { D.logZ = NEG_INF; continue; }
    D.scale[0] = sum0;
    D.logZ = std::log(sum0);
    for (double& v : D.alpha[0]) v /= sum0;

    bool ok = true;
    for (int j = 1; j < n; ++j) {
      D.pre[j] = D.alpha[j - 1];
      int prev_blocks = keep_prev[j - 1] ? 256 : 16;
      apply_z_flip(D.pre[j].data(), prev_blocks, j);

      int cur_sz = keep_prev[j] ? 4096 : 256;
      D.alpha[j].assign(cur_sz, 0.0);

      if (!keep_prev[j - 1]) {
        // has_span2[j] is false
        for (int x1 = 0; x1 < 16; ++x1) {
          const double* pvec = D.pre[j].data() + x1 * 16;
          for (int x0 = 0; x0 < 16; ++x0) {
            double ej[16];
            get_E_joint_no2(j, x1, x0, ej);
            double pr = prior[j][x0];
            double* dst = keep_prev[j]
                              ? (D.alpha[j].data() + (x1 * 16 + x0) * 16)
                              : (D.alpha[j].data() + x0 * 16);
            for (int z = 0; z < 16; ++z) {
              dst[z] += pvec[z] * pr * ej[z];
            }
          }
        }
      } else {
        // has_span2[j] is true
        for (int x1 = 0; x1 < 16; ++x1) {
          for (int x0 = 0; x0 < 16; ++x0) {
            double pr = prior[j][x0];
            double* dst = keep_prev[j]
                              ? (D.alpha[j].data() + (x1 * 16 + x0) * 16)
                              : (D.alpha[j].data() + x0 * 16);
            double acc[16] = {0};
            for (int x2 = 0; x2 < 16; ++x2) {
              const double* pvec = D.pre[j].data() + (x2 * 16 + x1) * 16;
              double ej[16];
              get_E_joint_2(j, x2, x1, x0, ej);
              for (int z = 0; z < 16; ++z) acc[z] += pvec[z] * ej[z];
            }
            for (int z = 0; z < 16; ++z) dst[z] += acc[z] * pr;
          }
        }
      }
      double sm = 0.0;
      for (double v : D.alpha[j]) sm += v;
      if (sm <= 0.0) { D.logZ = NEG_INF; ok = false; break; }
      D.scale[j] = sm;
      D.logZ += std::log(sm);
      double inv = 1.0 / sm;
      for (double& v : D.alpha[j]) v *= inv;
    }
    if (!ok) continue;

    // Backward pass
    D.beta[n - 1].assign(D.alpha[n - 1].size(), 1.0);
    for (int j = n - 1; j >= 1; --j) {
      int prev_sz = keep_prev[j - 1] ? 4096 : 256;
      std::vector<double> post(prev_sz, 0.0);
      double inv_sc = 1.0 / D.scale[j];
      if (!keep_prev[j - 1]) {
        for (int x1 = 0; x1 < 16; ++x1) {
          double* dst = post.data() + x1 * 16;
          for (int x0 = 0; x0 < 16; ++x0) {
            double ej[16];
            get_E_joint_no2(j, x1, x0, ej);
            double pr = prior[j][x0] * inv_sc;
            const double* bvec = keep_prev[j]
                                     ? (D.beta[j].data() + (x1 * 16 + x0) * 16)
                                     : (D.beta[j].data() + x0 * 16);
            for (int z = 0; z < 16; ++z) dst[z] += bvec[z] * pr * ej[z];
          }
        }
      } else {
        for (int x2 = 0; x2 < 16; ++x2) {
          for (int x1 = 0; x1 < 16; ++x1) {
            double* dst = post.data() + (x2 * 16 + x1) * 16;
            for (int x0 = 0; x0 < 16; ++x0) {
              double ej[16];
              get_E_joint_2(j, x2, x1, x0, ej);
              double pr = prior[j][x0] * inv_sc;
              const double* bvec = keep_prev[j]
                                       ? (D.beta[j].data() + (x1 * 16 + x0) * 16)
                                       : (D.beta[j].data() + x0 * 16);
              for (int z = 0; z < 16; ++z) dst[z] += bvec[z] * pr * ej[z];
            }
          }
        }
      }
      int prev_blocks = keep_prev[j - 1] ? 256 : 16;
      apply_z_flip(post.data(), prev_blocks, j);
      D.beta[j - 1] = std::move(post);
    }

    // Marginalize x_j
    for (int j = 0; j < n; ++j) {
      D.x_marg[j].fill(0.0);
      if (!keep_prev[j]) {
        for (int x0 = 0; x0 < 16; ++x0) {
          double sm = 0.0;
          for (int z = 0; z < 16; ++z) sm += D.alpha[j][x0 * 16 + z] * D.beta[j][x0 * 16 + z];
          D.x_marg[j][x0] = sm;
        }
      } else {
        for (int x1 = 0; x1 < 16; ++x1) {
          for (int x0 = 0; x0 < 16; ++x0) {
            double sm = 0.0;
            int base = (x1 * 16 + x0) * 16;
            for (int z = 0; z < 16; ++z) sm += D.alpha[j][base + z] * D.beta[j][base + z];
            D.x_marg[j][x0] += sm;
          }
        }
      }
      double tot = 0.0;
      for (double v : D.x_marg[j]) tot += v;
      if (tot > 0.0) for (double& v : D.x_marg[j]) v /= tot;
    }
  }

  // Posterior over uv
  double max_logZ = NEG_INF;
  for (int uv = 0; uv < 4; ++uv) max_logZ = std::max(max_logZ, uvd[uv].logZ);
  double p_uv[4] = {0.25, 0.25, 0.25, 0.25};
  if (max_logZ > NEG_INF * 0.5) {
    double sm = 0.0;
    for (int uv = 0; uv < 4; ++uv) {
      p_uv[uv] = (uvd[uv].logZ <= NEG_INF * 0.5) ? 0.0 : std::exp(uvd[uv].logZ - max_logZ);
      sm += p_uv[uv];
    }
    for (int uv = 0; uv < 4; ++uv) p_uv[uv] /= sm;
  }

  Calls calls;
  calls.genotype.assign(4 * n, {0.0, 0.0, 0.0});
  for (int s = 0; s < 4; ++s) {
    for (int j = 0; j < n; ++j) {
      std::array<double, 3> g = {0.0, 0.0, 0.0};
      for (int uv = 0; uv < 4; ++uv) {
        if (p_uv[uv] <= 0.0) continue;
        for (int x = 0; x < 16; ++x) {
          int aa = sa_tbl[uv][s][x];
          int d = (aa & 1) + ((aa >> 1) & 1);
          g[d] += p_uv[uv] * uvd[uv].x_marg[j][x];
        }
      }
      double sm = g[0] + g[1] + g[2];
      if (sm > 0.0) {
        g[0] /= sm; g[1] /= sm; g[2] /= sm;
      } else {
        g = {0.25, 0.5, 0.25};
      }
      calls.genotype[s * n + j] = g;
    }
  }

  // Exact pairwise cis via forward propagation of active states (and FFBS for path decoding)
  // Actually, let's compute exact cis by propagating two vectors (H and D) per (s, i)
  // ONLY for uv with p_uv[uv] > 1e-9, using sparse active states where gamma > 1e-9!
  int n_pairs = n * (n - 1) / 2;
  std::vector<double> cis_het(4 * n_pairs, 0.0);
  std::vector<double> cis_same(4 * n_pairs, 0.0);

  // Pair index helper
  auto pair_idx = [&](int i, int j) -> int {
    return i * n - (i * (i + 1)) / 2 + (j - i - 1);
  };

  for (int uv = 0; uv < 4; ++uv) {
    if (p_uv[uv] < 1e-9) continue;
    const auto& D = uvd[uv];

    auto get_E_joint_no2 = [&](int j, int x1, int x0, double out16[16]) {
      double e[4][2];
      for (int s = 0; s < 4; ++s) {
        int sp = sample_span[j][s];
        int a0 = sa_tbl[uv][s][x0];
        int a1 = (sp >= 1) ? sa_tbl[uv][s][x1] : 0;
        int base = (a1 * 4 + a0) * 2;
        e[s][0] = E[j][s][base];
        e[s][1] = E[j][s][base + 1];
      }
      for (int z = 0; z < 16; ++z) {
        out16[z] = e[0][z & 1] * e[1][(z >> 1) & 1] * e[2][(z >> 2) & 1] * e[3][(z >> 3) & 1];
      }
    };
    auto get_E_joint_2 = [&](int j, int x2, int x1, int x0, double out16[16]) {
      double e[4][2];
      for (int s = 0; s < 4; ++s) {
        int sp = sample_span[j][s];
        int a0 = sa_tbl[uv][s][x0];
        int a1 = (sp >= 1) ? sa_tbl[uv][s][x1] : 0;
        int a2 = (sp == 2) ? sa_tbl[uv][s][x2] : 0;
        int n_a1 = (sp >= 1 ? 4 : 1);
        int base = ((a2 * n_a1 + a1) * 4 + a0) * 2;
        e[s][0] = E[j][s][base];
        e[s][1] = E[j][s][base + 1];
      }
      for (int z = 0; z < 16; ++z) {
        out16[z] = e[0][z & 1] * e[1][(z >> 1) & 1] * e[2][(z >> 2) & 1] * e[3][(z >> 3) & 1];
      }
    };

    // Wait: we can propagate ALL 8 vectors (H and D for 4 samples) for a starting site i
    // simultaneously in a single sweep i+1..n-1, OR even better: propagate ALL (s, i)
    // using a single matrix! Even simpler: for each i = 0..n-2, we have 8 vectors (H_s, D_s).
    // Let's optimize inner loop over K=8 channels!
    for (int i = 0; i < n - 1; ++i) {
      int sz_i = keep_prev[i] ? 4096 : 256;
      // 8 channels: 2*s = H_s, 2*s+1 = D_s
      std::vector<std::array<double, 8>> cur(sz_i);
      for (int idx = 0; idx < sz_i; ++idx) {
        cur[idx].fill(0.0);
        int x0 = keep_prev[i] ? ((idx >> 4) & 15) : (idx >> 4);
        double a_val = D.alpha[i][idx];
        if (a_val == 0.0) continue;
        for (int s = 0; s < 4; ++s) {
          int aa = sa_tbl[uv][s][x0];
          if (aa == 1) {
            cur[idx][2 * s] = a_val;
            cur[idx][2 * s + 1] = a_val;
          } else if (aa == 2) {
            cur[idx][2 * s] = a_val;
            cur[idx][2 * s + 1] = -a_val;
          }
        }
      }

      for (int j = i + 1; j < n; ++j) {
        // Apply Z flip to cur across all 8 channels
        int prev_blocks = keep_prev[j - 1] ? 256 : 16;
        double fl[4];
        #ifdef ABLATE_NO_Z
    for (int s = 0; s < 4; ++s) fl[s] = 0.5;
#else
    for (int s = 0; s < 4; ++s) fl[s] = panel[j].sample[s].flip;
#endif
        for (int blk = 0; blk < prev_blocks; ++blk) {
          auto* v = cur.data() + blk * 16;
          for (int s = 0; s < 4; ++s) {
            double p = fl[s], q = 1.0 - p;
            int bit = 1 << s;
            for (int z = 0; z < 16; ++z) {
              if ((z & bit) == 0) {
                auto a = v[z], b = v[z | bit];
                for (int c = 0; c < 8; ++c) {
                  v[z][c] = q * a[c] + p * b[c];
                  v[z | bit][c] = p * a[c] + q * b[c];
                }
              }
            }
          }
        }

        int cur_sz = keep_prev[j] ? 4096 : 256;
        std::vector<std::array<double, 8>> nxt(cur_sz);
        for (auto& arr : nxt) arr.fill(0.0);
        double inv_sc = 1.0 / D.scale[j];

        if (!keep_prev[j - 1]) {
          for (int x1 = 0; x1 < 16; ++x1) {
            const auto* pvec = cur.data() + x1 * 16;
            for (int x0 = 0; x0 < 16; ++x0) {
              double ej[16];
              get_E_joint_no2(j, x1, x0, ej);
              double pr = prior[j][x0] * inv_sc;
              auto* dst = keep_prev[j]
                              ? (nxt.data() + (x1 * 16 + x0) * 16)
                              : (nxt.data() + x0 * 16);
              for (int z = 0; z < 16; ++z) {
                double w = pr * ej[z];
                if (w == 0.0) continue;
                for (int c = 0; c < 8; ++c) dst[z][c] += pvec[z][c] * w;
              }
            }
          }
        } else {
          for (int x1 = 0; x1 < 16; ++x1) {
            for (int x0 = 0; x0 < 16; ++x0) {
              double pr = prior[j][x0] * inv_sc;
              auto* dst = keep_prev[j]
                              ? (nxt.data() + (x1 * 16 + x0) * 16)
                              : (nxt.data() + x0 * 16);
              for (int x2 = 0; x2 < 16; ++x2) {
                const auto* pvec = cur.data() + (x2 * 16 + x1) * 16;
                // Quick skip if pvec is all zero
                bool any = false;
                for (int z = 0; z < 16 && !any; ++z)
                  for (int c = 0; c < 8; ++c)
                    if (std::abs(pvec[z][c]) > 1e-18) { any = true; break; }
                if (!any) continue;
                double ej[16];
                get_E_joint_2(j, x2, x1, x0, ej);
                for (int z = 0; z < 16; ++z) {
                  double w = pr * ej[z];
                  if (w == 0.0) continue;
                  for (int c = 0; c < 8; ++c) dst[z][c] += pvec[z][c] * w;
                }
              }
            }
          }
        }

        // Contract with beta[j] to accumulate (i, j) statistics
        double sum_H[4] = {0, 0, 0, 0};
        double sum_D[4] = {0, 0, 0, 0};
        for (int idx = 0; idx < cur_sz; ++idx) {
          double bv = D.beta[j][idx];
          if (bv == 0.0) continue;
          int x0 = keep_prev[j] ? ((idx >> 4) & 15) : (idx >> 4);
          for (int s = 0; s < 4; ++s) {
            int aa = sa_tbl[uv][s][x0];
            if (aa == 1) {
              sum_H[s] += nxt[idx][2 * s] * bv;
              sum_D[s] += nxt[idx][2 * s + 1] * bv;
            } else if (aa == 2) {
              sum_H[s] += nxt[idx][2 * s] * bv;
              sum_D[s] -= nxt[idx][2 * s + 1] * bv;
            }
          }
        }
        int pi = pair_idx(i, j);
        for (int s = 0; s < 4; ++s) {
          cis_het[s * n_pairs + pi] += p_uv[uv] * sum_H[s];
          cis_same[s * n_pairs + pi] += p_uv[uv] * 0.5 * (sum_H[s] + sum_D[s]);
        }
        cur = std::move(nxt);
      }
    }
  }

  calls.cis.assign(4 * n_pairs, 0.5);
  for (int idx = 0; idx < 4 * n_pairs; ++idx) {
    if (cis_het[idx] > 1e-15) {
      double p = cis_same[idx] / cis_het[idx];
      if (p < 0.0) p = 0.0;
      if (p > 1.0) p = 1.0;
      calls.cis[idx] = p;
    } else {
      calls.cis[idx] = 0.5;
    }
  }

  // Decode paths and (u, v) via deterministic FFBS samples + coordinate ascent on expected (GErr + Path)
  constexpr int NSAMP = 256;
  struct SamplePath {
    int uv;
    std::array<uint16_t, 4> chr; // bit j = allele at site j
  };
  std::vector<SamplePath> samples;
  samples.reserve(NSAMP);

  uint64_t seed = 0x123456789abcdef0ULL ^ static_cast<uint64_t>(n * 10007 + reads.size());
  XorShift64 rng(seed);

  for (int sm_i = 0; sm_i < NSAMP; ++sm_i) {
    double r = rng.uniform();
    int uv = 0;
    double cum = 0.0;
    for (int k = 0; k < 4; ++k) {
      cum += p_uv[k];
      if (r <= cum || k == 3) { uv = k; break; }
    }
    const auto& D = uvd[uv];
    if (D.logZ <= NEG_INF * 0.5) continue;

    // Sample final state at n-1 from alpha[n-1]
    int sz_last = static_cast<int>(D.alpha[n - 1].size());
    double u0 = rng.uniform();
    int st = sz_last - 1;
    double acc = 0.0;
    for (int k = 0; k < sz_last; ++k) {
      acc += D.alpha[n - 1][k];
      if (u0 <= acc) { st = k; break; }
    }
    int z_cur = st & 15;
    int x_cur = (st >> 4) & 15;
    int x_prev_known = keep_prev[n - 1] ? ((st >> 8) & 15) : -1;

    std::array<int, 16> xs{};
    xs[n - 1] = x_cur;

    for (int j = n - 1; j >= 1; --j) {
      double e_arr[4][2];
      // Sample x_{j-1} (and x_{j-2} if keep_prev[j-1]) from pre[j] * E_joint
      int x1_chosen = x_prev_known;
      int x2_chosen = -1;
      if (!keep_prev[j - 1]) {
        if (x1_chosen == -1) {
          double w[16];
          double tot = 0.0;
          for (int x1 = 0; x1 < 16; ++x1) {
            double ej = 1.0;
            for (int s = 0; s < 4; ++s) {
              int sp = sample_span[j][s];
              int a0 = sa_tbl[uv][s][xs[j]];
              int a1 = (sp >= 1) ? sa_tbl[uv][s][x1] : 0;
              int zs = (z_cur >> s) & 1;
              ej *= E[j][s][(a1 * 4 + a0) * 2 + zs];
            }
            w[x1] = D.pre[j][x1 * 16 + z_cur] * ej;
            tot += w[x1];
          }
          double u1 = rng.uniform() * tot;
          double c1 = 0.0;
          x1_chosen = 15;
          for (int x1 = 0; x1 < 16; ++x1) {
            c1 += w[x1];
            if (u1 <= c1) { x1_chosen = x1; break; }
          }
        }
        // Sample z_{j-1} given x1_chosen, z_cur
        double wz[16], totz = 0.0;
        for (int zp = 0; zp < 16; ++zp) {
          double tz = 1.0;
          for (int s = 0; s < 4; ++s) {
            #ifdef ABLATE_NO_Z
            double fl = 0.5;
#else
            double fl = panel[j].sample[s].flip;
#endif
            tz *= (((zp ^ z_cur) >> s) & 1) ? fl : (1.0 - fl);
          }
          wz[zp] = D.alpha[j - 1][x1_chosen * 16 + zp] * tz;
          totz += wz[zp];
        }
        double u2 = rng.uniform() * totz;
        double c2 = 0.0;
        int z_prev = 15;
        for (int zp = 0; zp < 16; ++zp) {
          c2 += wz[zp];
          if (u2 <= c2) { z_prev = zp; break; }
        }
        xs[j - 1] = x1_chosen;
        z_cur = z_prev;
        x_prev_known = -1;
      } else {
        // keep_prev[j-1] is true: pre[j] has (x2, x1, z_cur)
        if (x1_chosen != -1) {
          double w[16], tot = 0.0;
          for (int x2 = 0; x2 < 16; ++x2) {
            double ej = 1.0;
            for (int s = 0; s < 4; ++s) {
              int sp = sample_span[j][s];
              int a0 = sa_tbl[uv][s][xs[j]];
              int a1 = (sp >= 1) ? sa_tbl[uv][s][x1_chosen] : 0;
              int a2 = (sp == 2) ? sa_tbl[uv][s][x2] : 0;
              int n_a1 = (sp >= 1 ? 4 : 1);
              int zs = (z_cur >> s) & 1;
              ej *= E[j][s][((a2 * n_a1 + a1) * 4 + a0) * 2 + zs];
            }
            w[x2] = D.pre[j][(x2 * 16 + x1_chosen) * 16 + z_cur] * ej;
            tot += w[x2];
          }
          double u1 = rng.uniform() * tot;
          double c1 = 0.0;
          x2_chosen = 15;
          for (int x2 = 0; x2 < 16; ++x2) {
            c1 += w[x2];
            if (u1 <= c1) { x2_chosen = x2; break; }
          }
        } else {
          double w[256], tot = 0.0;
          for (int x2 = 0; x2 < 16; ++x2) {
            for (int x1 = 0; x1 < 16; ++x1) {
              double ej = 1.0;
              for (int s = 0; s < 4; ++s) {
                int sp = sample_span[j][s];
                int a0 = sa_tbl[uv][s][xs[j]];
                int a1 = (sp >= 1) ? sa_tbl[uv][s][x1] : 0;
                int a2 = (sp == 2) ? sa_tbl[uv][s][x2] : 0;
                int n_a1 = (sp >= 1 ? 4 : 1);
                int zs = (z_cur >> s) & 1;
                ej *= E[j][s][((a2 * n_a1 + a1) * 4 + a0) * 2 + zs];
              }
              w[x2 * 16 + x1] = D.pre[j][(x2 * 16 + x1) * 16 + z_cur] * ej;
              tot += w[x2 * 16 + x1];
            }
          }
          double u1 = rng.uniform() * tot;
          double c1 = 0.0;
          int pick = 255;
          for (int k = 0; k < 256; ++k) {
            c1 += w[k];
            if (u1 <= c1) { pick = k; break; }
          }
          x2_chosen = pick >> 4;
          x1_chosen = pick & 15;
        }
        // Sample z_{j-1}
        double wz[16], totz = 0.0;
        for (int zp = 0; zp < 16; ++zp) {
          double tz = 1.0;
          for (int s = 0; s < 4; ++s) {
            #ifdef ABLATE_NO_Z
            double fl = 0.5;
#else
            double fl = panel[j].sample[s].flip;
#endif
            tz *= (((zp ^ z_cur) >> s) & 1) ? fl : (1.0 - fl);
          }
          wz[zp] = D.alpha[j - 1][(x2_chosen * 16 + x1_chosen) * 16 + zp] * tz;
          totz += wz[zp];
        }
        double u2 = rng.uniform() * totz;
        double c2 = 0.0;
        int z_prev = 15;
        for (int zp = 0; zp < 16; ++zp) {
          c2 += wz[zp];
          if (u2 <= c2) { z_prev = zp; break; }
        }
        xs[j - 1] = x1_chosen;
        z_cur = z_prev;
        x_prev_known = x2_chosen;
      }
    }

    SamplePath sp;
    sp.uv = uv;
    sp.chr = {0, 0, 0, 0};
    for (int j = 0; j < n; ++j) {
      for (int b = 0; b < 4; ++b) {
        if ((xs[j] >> b) & 1) sp.chr[b] |= static_cast<uint16_t>(1U << j);
      }
    }
    samples.push_back(sp);
  }

  // Evaluate candidate (chr[4], uv) against posterior samples minimizing GErr + 2*Path
  auto eval_cand = [&](const std::array<uint16_t, 4>& c, int uv) -> double {
    int u = uv & 1, v = (uv >> 1) & 1;
    uint16_t p0[4] = {c[0], c[2], c[0], c[u ? 1 : 0]};
    uint16_t p1[4] = {c[1], c[3], c[2], c[v ? 3 : 2]};
    double loss = 0.0;
    for (const auto& sp : samples) {
      int su = sp.uv & 1, sv = (sp.uv >> 1) & 1;
      uint16_t t0[4] = {sp.chr[0], sp.chr[2], sp.chr[0], sp.chr[su ? 1 : 0]};
      uint16_t t1[4] = {sp.chr[1], sp.chr[3], sp.chr[2], sp.chr[sv ? 3 : 2]};
      for (int s = 0; s < 4; ++s) {
        int h_dir = __builtin_popcount(p0[s] ^ t0[s]) + __builtin_popcount(p1[s] ^ t1[s]);
        int h_swp = __builtin_popcount(p0[s] ^ t1[s]) + __builtin_popcount(p1[s] ^ t0[s]);
        int path_e = std::min(h_dir, h_swp);
        // GErr: sites where (p0+p1) != (t0+t1)
        uint16_t pg_xor = p0[s] ^ p1[s];
        uint16_t tg_xor = t0[s] ^ t1[s];
        uint16_t pg_and = p0[s] & p1[s];
        uint16_t tg_and = t0[s] & t1[s];
        uint16_t gdiff = (pg_xor ^ tg_xor) | (pg_and ^ tg_and);
        int gerr = __builtin_popcount(gdiff);
        loss += gerr + 1.0 * path_e; // equal weight on GErr and 2*Path (normalized)
      }
    }
    return loss;
  };

  // Start from best sample among first 32 + best per uv, then coordinate ascent on bits
  std::array<uint16_t, 4> best_c = {0, 0, 0, 0};
  int best_uv = 0;
  double best_loss = 1e300;
  if (!samples.empty()) {
    int check_n = std::min<int>(32, samples.size());
    for (int k = 0; k < check_n; ++k) {
      double l = eval_cand(samples[k].chr, samples[k].uv);
      if (l < best_loss) {
        best_loss = l;
        best_c = samples[k].chr;
        best_uv = samples[k].uv;
      }
    }
    // Coordinate ascent over single-site founder flips and uv
    for (int iter = 0; iter < 3; ++iter) {
      bool improved = false;
      for (int uv = 0; uv < 4; ++uv) {
        if (uv == best_uv) continue;
        double l = eval_cand(best_c, uv);
        if (l + 1e-9 < best_loss) {
          best_loss = l; best_uv = uv; improved = true;
        }
      }
      for (int j = 0; j < n; ++j) {
        uint16_t mask = static_cast<uint16_t>(1U << j);
        // Try all 16 combinations of founder bits at site j
        std::array<uint16_t, 4> base = best_c;
        for (int b = 0; b < 4; ++b) base[b] &= ~mask;
        int cur_bits = 0;
        for (int b = 0; b < 4; ++b) if (best_c[b] & mask) cur_bits |= (1 << b);
        for (int nb = 0; nb < 16; ++nb) {
          if (nb == cur_bits) continue;
          auto cand = base;
          for (int b = 0; b < 4; ++b) if ((nb >> b) & 1) cand[b] |= mask;
          double l = eval_cand(cand, best_uv);
          if (l + 1e-9 < best_loss) {
            best_loss = l; best_c = cand; cur_bits = nb; improved = true;
          }
        }
      }
      if (!improved) break;
    }
  }

  calls.paternal = best_uv & 1;
  calls.maternal = (best_uv >> 1) & 1;
  for (int b = 0; b < 4; ++b) {
    calls.paths[b].assign(n, '0');
    for (int j = 0; j < n; ++j) {
      if ((best_c[b] >> j) & 1) calls.paths[b][j] = '1';
    }
  }
  return calls;
}

}  // namespace spoa
