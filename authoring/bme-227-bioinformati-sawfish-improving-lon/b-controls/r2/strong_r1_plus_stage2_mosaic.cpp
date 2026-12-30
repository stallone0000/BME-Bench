#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace spoa {

namespace {

constexpr double kRho[2][3] = {{0.68, 0.88, 0.97}, {0.03, 0.29, 0.92}};

inline double logsumexp2(double a, double b) {
  if (a == -std::numeric_limits<double>::infinity()) return b;
  if (b == -std::numeric_limits<double>::infinity()) return a;
  double m = std::max(a, b);
  return m + std::log(std::exp(a - m) + std::exp(b - m));
}

double log_obs_given_template(const std::string& obs, const std::string& tpl,
                              const Noise& noise) {
  std::string u;
  if (noise.anchor == 0) u = tpl;
  else if (noise.anchor > 0) u = tpl.substr(0, static_cast<size_t>(noise.anchor));
  else u = tpl.substr(tpl.size() - static_cast<size_t>(-noise.anchor), static_cast<size_t>(-noise.anchor));
  const int L = static_cast<int>(u.size()), M = static_cast<int>(obs.size());
  const double sub = noise.substitution, gap = noise.gap;
  const double pm = 1.0 - sub, px = sub / 3.0;
  const double ninf = -std::numeric_limits<double>::infinity();
  auto lsp = [&](int m, int mm) -> double {
    if ((mm > 0 && px <= 0.0) || (m > 0 && pm <= 0.0)) return ninf;
    return (m > 0 ? m * std::log(pm) : 0.0) + (mm > 0 ? mm * std::log(px) : 0.0);
  };
  if (M == L) {
    if (1.0 - gap <= 0.0) return ninf;
    int mm = 0;
    for (int i = 0; i < L; ++i) mm += (u[i] != obs[i]);
    double ls = lsp(L - mm, mm);
    return ls == ninf ? ninf : std::log(1.0 - gap) + ls;
  } else if (M == L - 1 && gap > 0.0 && L > 0) {
    std::vector<int> pref(L, 0), suff(L + 1, 0);
    for (int i = 0; i < L - 1; ++i) pref[i + 1] = pref[i] + (u[i] != obs[i]);
    for (int i = L - 1; i >= 1; --i) suff[i] = suff[i + 1] + (u[i] != obs[i - 1]);
    double acc = ninf;
    for (int d = 0; d < L; ++d) acc = logsumexp2(acc, lsp(L - 1 - (pref[d] + suff[d + 1]), pref[d] + suff[d + 1]));
    return acc == ninf ? ninf : std::log(gap * 0.5 / L) + acc;
  } else if (M == L + 1 && gap > 0.0) {
    std::vector<int> pref(L + 1, 0), suff(L + 1, 0);
    for (int i = 0; i < L; ++i) pref[i + 1] = pref[i] + (u[i] != obs[i]);
    for (int i = L - 1; i >= 0; --i) suff[i] = suff[i + 1] + (u[i] != obs[i + 1]);
    double acc = ninf;
    for (int b = 0; b <= L; ++b) acc = logsumexp2(acc, lsp(L - (pref[b] + suff[b]), pref[b] + suff[b]));
    return acc == ninf ? ninf : std::log(gap * 0.5 * 0.25 / (L + 1)) + acc;
  }
  return ninf;
}

inline double log_pois(int k, double lam) { return k * std::log(lam) - lam; }

struct Mol {
  double split;
  int tag;
  double tag_error;
  int k;
  int pos[3];
  double ev[3][2];
};

double mol_prob_germline(const Mol& m, int g6, int z, const double ret3[3]) {
  auto get_x = [&](int h, int off) -> int { return (g6 >> (2 * off + h)) & 1; };
  auto tag_p = [&](int h) -> double { return (m.tag == (h ^ z)) ? (1.0 - m.tag_error) : m.tag_error; };
  double p_int = 0.0;
  if (m.split < 1.0) {
    double w[2] = {1.0, 1.0};
    for (int a = 0; a < 2; ++a)
      for (int idx = 0; idx < m.k; ++idx)
        if (get_x(a, m.pos[idx])) w[a] *= ret3[m.pos[idx]];
    double ws = w[0] + w[1];
    for (int a = 0; a < 2; ++a) {
      double pr = w[a] / ws;
      for (int idx = 0; idx < m.k; ++idx) pr *= m.ev[idx][get_x(a, m.pos[idx])];
      pr *= tag_p(a);
      p_int += pr;
    }
  }
  double p_sp = 0.0;
  if (m.split > 0.0) {
    p_sp = 1.0;
    for (int idx = 0; idx < m.k; ++idx) {
      int off = m.pos[idx];
      double w0 = get_x(0, off) ? ret3[off] : 1.0;
      double w1 = get_x(1, off) ? ret3[off] : 1.0;
      double ws = w0 + w1;
      double t0 = (idx == m.k - 1) ? tag_p(0) : 1.0;
      double t1 = (idx == m.k - 1) ? tag_p(1) : 1.0;
      p_sp *= (w0 / ws) * m.ev[idx][get_x(0, off)] * t0 + (w1 / ws) * m.ev[idx][get_x(1, off)] * t1;
    }
  }
  return (1.0 - m.split) * p_int + m.split * p_sp;
}

inline int ext_g6(int gm2, int gm1, int g0, int s, int u, int v) {
  auto p2 = [&](int g) -> int {
    int a = g & 1, b = (g >> 1) & 1, c = (g >> 2) & 1, d = (g >> 3) & 1;
    if (s == 0) return a | (b << 1);
    if (s == 1) return c | (d << 1);
    if (s == 2) return a | (c << 1);
    return (u ? b : a) | ((v ? d : c) << 1);
  };
  return p2(gm2) | (p2(gm1) << 2) | (p2(g0) << 4);
}

struct Rng64 {
  uint64_t s;
  explicit Rng64(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  double uniform() {
    uint64_t x = s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; s = x;
    return (x >> 11) * (1.0 / 9007199254740992.0);
  }
};

}  // namespace

// Round-1 winning strategy control:
// Exact joint germline family + depth + spanning reads + shared phase-switch Z HMM
// (achieving exact Round-1 Bayes optimum), ignoring serial mosaic cnLOH (visits 0/1 & K,R,T).
std::vector<Pair> Graph::Evidence(const std::vector<Noise>& noise) {
  if (noise.empty()) return {};
  auto ext = [&](std::uint32_t label) {
    std::string s;
    const Node* it = sequences_[label];
    while (it) { s.push_back(static_cast<char>(decoder_[it->code])); it = it->Successor(label); }
    return s;
  };
  std::string t0 = ext(0), t1 = ext(1);
  std::vector<Pair> out(noise.size());
  for (size_t r = 0; r < noise.size(); ++r) {
    std::string obs = ext(static_cast<std::uint32_t>(r + 2));
    double lp0 = log_obs_given_template(obs, t0, noise[r]);
    double lp1 = log_obs_given_template(obs, t1, noise[r]);
    double al = noise[r].alias, ninf = -std::numeric_limits<double>::infinity();
    double lk = (1.0 - al > 0.0) ? std::log(1.0 - al) : ninf;
    double lf = (al > 0.0) ? std::log(al) : ninf;
    double lw0 = logsumexp2(lp0 == ninf || lk == ninf ? ninf : lp0 + lk,
                            lp1 == ninf || lf == ninf ? ninf : lp1 + lf);
    double lw1 = logsumexp2(lp0 == ninf || lf == ninf ? ninf : lp0 + lf,
                            lp1 == ninf || lk == ninf ? ninf : lp1 + lk);
    if (lw0 == ninf && lw1 == ninf) out[r] = {0.5, 0.5};
    else {
      double mx = std::max(lw0, lw1);
      double e0 = std::exp(lw0 - mx), e1 = std::exp(lw1 - mx);
      out[r] = {e0 / (e0 + e1), e1 / (e0 + e1)};
    }
  }
  return out;
}

Calls Graph::Resolve(const std::vector<double>& freq,
                     const std::vector<Fragment>& reads) {
  const int n = static_cast<int>(freq.size());
  const auto& panel = reads.front().panel;

  std::vector<std::array<std::vector<Mol>, 4>> mols(n);
  std::vector<bool> has_span2(n, false);
  for (const auto& f : reads) {
    int k = static_cast<int>(f.sites.size());
    int last = f.sites[k - 1];
    Mol sm{};
    sm.split = f.split; sm.tag = f.tag; sm.tag_error = f.tag_error; sm.k = k;
    for (int j = 0; j < k; ++j) {
      sm.pos[j] = 2 - (last - f.sites[j]);
      sm.ev[j][0] = f.evidence[j][0]; sm.ev[j][1] = f.evidence[j][1];
    }
    if (last - f.sites[0] == 2) has_span2[last] = true;
    mols[last][f.sample].push_back(sm);
  }

  std::vector<std::array<double, 16>> gp(n);
  for (int i = 0; i < n; ++i) {
    for (int g = 0; g < 16; ++g) {
      double p = 1.0;
      for (int b = 0; b < 4; ++b) p *= ((g >> b) & 1) ? freq[i] : (1.0 - freq[i]);
      gp[i][g] = p;
    }
  }

  std::vector<std::array<std::array<double, 128>, 4>> E(n);
  for (int i = 0; i < n; ++i) {
    double ret3[3] = {i >= 2 ? panel[i - 2].retention : 1.0,
                      i >= 1 ? panel[i - 1].retention : 1.0, panel[i].retention};
    const auto& iv = panel[i];
    for (int s = 0; s < 4; ++s) {
      const auto& d = iv.sample[s];
      double mx = -1e300, lt[128];
      for (int z = 0; z < 2; ++z) {
        for (int g6 = 0; g6 < 64; ++g6) {
          int x0 = (g6 >> 4) & 1, x1 = (g6 >> 5) & 1;
          double lp = 0.0;
          if (d.exposure > 0.0) {
            double c0 = 1.0 + iv.change * x0, c1 = 1.0 + iv.change * x1;
            double h0 = (z == 0) ? c0 : c1, h1 = (z == 0) ? c1 : c0;
            double l0 = 0.15 + d.exposure * ((1.0 - iv.leakage) * h0 + iv.leakage * h1);
            double l1 = 0.15 + d.exposure * ((1.0 - iv.leakage) * h1 + iv.leakage * h0);
            lp += log_pois(d.count[0], l0) + log_pois(d.count[1], l1);
          }
          for (const auto& ml : mols[i][s]) {
            double pr = mol_prob_germline(ml, g6, z, ret3);
            lp += (pr > 0.0) ? std::log(pr) : -1e30;
          }
          lt[z * 64 + g6] = lp;
          if (lp > mx) mx = lp;
        }
      }
      for (int k = 0; k < 128; ++k) E[i][s][k] = std::exp(lt[k] - mx);
    }
  }

  constexpr int SZ = 16 * 16 * 16;  // (gm1, g0, z) - no mosaic state!
  auto idx = [](int gm1, int g0, int z) { return ((gm1 << 4) | g0) << 4 | z; };
  auto z_bf = [&](std::vector<double>& a, int i) {
    for (int s = 0; s < 4; ++s) {
      double fl = panel[i].sample[s].flip, kp = 1.0 - fl;
      int bit = 1 << s;
      for (int o = 0; o < 256; ++o) {
        double* base = a.data() + o * 16;
        for (int z = 0; z < 16; ++z) {
          if (z & bit) continue;
          double v0 = base[z], v1 = base[z | bit];
          base[z] = kp * v0 + fl * v1;
          base[z | bit] = fl * v0 + kp * v1;
        }
      }
    }
  };

  std::array<std::vector<std::vector<double>>, 4> alpha;
  std::array<double, 4> uv_logZ{};
  std::array<std::vector<std::array<double, 3>>, 4> uv_geno;

  for (int uv = 0; uv < 4; ++uv) {
    int u = (uv >> 1) & 1, v = uv & 1;
    alpha[uv].assign(n, std::vector<double>(SZ, 0.0));
    uv_geno[uv].assign(4 * n, {0.0, 0.0, 0.0});
    double lnorm = 0.0;
    {
      double s0 = 0.0;
      for (int g0 = 0; g0 < 16; ++g0) {
        int e0 = ext_g6(0, 0, g0, 0, u, v), e1 = ext_g6(0, 0, g0, 1, u, v);
        int e2 = ext_g6(0, 0, g0, 2, u, v), e3 = ext_g6(0, 0, g0, 3, u, v);
        for (int z = 0; z < 16; ++z) {
          double w = (gp[0][g0] / 16.0)
                     * E[0][0][((z >> 0) & 1) * 64 + e0] * E[0][1][((z >> 1) & 1) * 64 + e1]
                     * E[0][2][((z >> 2) & 1) * 64 + e2] * E[0][3][((z >> 3) & 1) * 64 + e3];
          alpha[uv][0][idx(0, g0, z)] = w;
          s0 += w;
        }
      }
      if (s0 > 0) for (double& x : alpha[uv][0]) x /= s0;
      lnorm += std::log(s0 > 0 ? s0 : 1e-300);
    }
    std::vector<double> tz(SZ);
    for (int i = 1; i < n; ++i) {
      tz = alpha[uv][i - 1];
      z_bf(tz, i);
      auto& ai = alpha[uv][i];
      if (!has_span2[i]) {
        double red[256] = {};
        for (int gm2 = 0; gm2 < 16; ++gm2)
          for (int k = 0; k < 256; ++k) red[k] += tz[gm2 * 256 + k];
        for (int gm1 = 0; gm1 < 16; ++gm1)
          for (int g0 = 0; g0 < 16; ++g0) {
            int e0 = ext_g6(0, gm1, g0, 0, u, v), e1 = ext_g6(0, gm1, g0, 1, u, v);
            int e2 = ext_g6(0, gm1, g0, 2, u, v), e3 = ext_g6(0, gm1, g0, 3, u, v);
            for (int z = 0; z < 16; ++z) {
              ai[idx(gm1, g0, z)] = red[gm1 * 16 + z] * gp[i][g0]
                  * E[i][0][((z >> 0) & 1) * 64 + e0] * E[i][1][((z >> 1) & 1) * 64 + e1]
                  * E[i][2][((z >> 2) & 1) * 64 + e2] * E[i][3][((z >> 3) & 1) * 64 + e3];
            }
          }
      } else {
        for (int gm1 = 0; gm1 < 16; ++gm1)
          for (int g0 = 0; g0 < 16; ++g0)
            for (int z = 0; z < 16; ++z) {
              int z0 = (z >> 0) & 1, z1 = (z >> 1) & 1, z2 = (z >> 2) & 1, z3 = (z >> 3) & 1;
              double acc = 0.0;
              for (int gm2 = 0; gm2 < 16; ++gm2) {
                double prev = tz[idx(gm2, gm1, z)];
                if (prev == 0.0) continue;
                acc += prev
                    * E[i][0][z0 * 64 + ext_g6(gm2, gm1, g0, 0, u, v)]
                    * E[i][1][z1 * 64 + ext_g6(gm2, gm1, g0, 1, u, v)]
                    * E[i][2][z2 * 64 + ext_g6(gm2, gm1, g0, 2, u, v)]
                    * E[i][3][z3 * 64 + ext_g6(gm2, gm1, g0, 3, u, v)];
              }
              ai[idx(gm1, g0, z)] = acc * gp[i][g0];
            }
      }
      double si = 0.0;
      for (double x : ai) si += x;
      if (si > 0) for (double& x : ai) x /= si;
      lnorm += std::log(si > 0 ? si : 1e-300);
    }
    uv_logZ[uv] = lnorm;

    // Backward pass for exact germline genotypes
    std::vector<double> beta(SZ, 1.0), bprev(SZ);
    auto acc_g = [&](int i, const std::vector<double>& av, const std::vector<double>& bv) {
      double gm[16] = {}, tot = 0.0;
      for (int gm1 = 0; gm1 < 16; ++gm1)
        for (int g0 = 0; g0 < 16; ++g0)
          for (int z = 0; z < 16; ++z) {
            double w = av[idx(gm1, g0, z)] * bv[idx(gm1, g0, z)];
            gm[g0] += w; tot += w;
          }
      if (tot <= 0.0) return;
      for (int g0 = 0; g0 < 16; ++g0) {
        double p = gm[g0] / tot;
        int a = g0 & 1, b = (g0 >> 1) & 1, c = (g0 >> 2) & 1, d = (g0 >> 3) & 1;
        uv_geno[uv][0 * n + i][a + b] += p;
        uv_geno[uv][1 * n + i][c + d] += p;
        uv_geno[uv][2 * n + i][a + c] += p;
        uv_geno[uv][3 * n + i][(u ? b : a) + (v ? d : c)] += p;
      }
    };
    acc_g(n - 1, alpha[uv][n - 1], beta);
    for (int i = n - 1; i >= 1; --i) {
      std::fill(bprev.begin(), bprev.end(), 0.0);
      if (!has_span2[i]) {
        double red[256] = {};
        for (int gm1 = 0; gm1 < 16; ++gm1)
          for (int g0 = 0; g0 < 16; ++g0) {
            int e0 = ext_g6(0, gm1, g0, 0, u, v), e1 = ext_g6(0, gm1, g0, 1, u, v);
            int e2 = ext_g6(0, gm1, g0, 2, u, v), e3 = ext_g6(0, gm1, g0, 3, u, v);
            for (int z = 0; z < 16; ++z) {
              red[gm1 * 16 + z] += beta[idx(gm1, g0, z)] * gp[i][g0]
                  * E[i][0][((z >> 0) & 1) * 64 + e0] * E[i][1][((z >> 1) & 1) * 64 + e1]
                  * E[i][2][((z >> 2) & 1) * 64 + e2] * E[i][3][((z >> 3) & 1) * 64 + e3];
            }
          }
        for (int gm2 = 0; gm2 < 16; ++gm2)
          for (int k = 0; k < 256; ++k) bprev[gm2 * 256 + k] = red[k];
      } else {
        for (int gm2 = 0; gm2 < 16; ++gm2)
          for (int gm1 = 0; gm1 < 16; ++gm1)
            for (int z = 0; z < 16; ++z) {
              int z0 = (z >> 0) & 1, z1 = (z >> 1) & 1, z2 = (z >> 2) & 1, z3 = (z >> 3) & 1;
              double acc = 0.0;
              for (int g0 = 0; g0 < 16; ++g0) {
                acc += beta[idx(gm1, g0, z)] * gp[i][g0]
                    * E[i][0][z0 * 64 + ext_g6(gm2, gm1, g0, 0, u, v)]
                    * E[i][1][z1 * 64 + ext_g6(gm2, gm1, g0, 1, u, v)]
                    * E[i][2][z2 * 64 + ext_g6(gm2, gm1, g0, 2, u, v)]
                    * E[i][3][z3 * 64 + ext_g6(gm2, gm1, g0, 3, u, v)];
              }
              bprev[idx(gm2, gm1, z)] = acc;
            }
      }
      z_bf(bprev, i);
      double mx = *std::max_element(bprev.begin(), bprev.end());
      if (mx > 0) for (double& x : bprev) x /= mx;
      beta.swap(bprev);
      acc_g(i - 1, alpha[uv][i - 1], beta);
    }
  }

  double mx_uv = *std::max_element(uv_logZ.begin(), uv_logZ.end());
  double uv_p[4], uvs = 0.0;
  for (int uv = 0; uv < 4; ++uv) { uv_p[uv] = std::exp(uv_logZ[uv] - mx_uv); uvs += uv_p[uv]; }
  for (int uv = 0; uv < 4; ++uv) uv_p[uv] /= uvs;

  Calls calls;
  calls.genotype.assign(4 * n, {0.0, 0.0, 0.0});
  for (int uv = 0; uv < 4; ++uv)
    for (int k = 0; k < 4 * n; ++k)
      for (int d = 0; d < 3; ++d)
        calls.genotype[k][d] += uv_p[uv] * uv_geno[uv][k][d];
  // Round-1 winner ignores serial mosaic cnLOH -> mosaic stays 0!

  // Backward sampling for cis & paths
  Rng64 rng(0x1111222233334444ULL ^ static_cast<uint64_t>(n) * 99991ULL ^ reads.size());
  constexpr int kS = 256;
  std::array<std::vector<double>, 4> tcdf;
  for (int uv = 0; uv < 4; ++uv) {
    tcdf[uv].resize(SZ);
    double acc = 0.0;
    for (int k = 0; k < SZ; ++k) { acc += alpha[uv][n - 1][k]; tcdf[uv][k] = acc; }
  }
  struct SP { int uv; std::array<uint8_t, 16> g; };
  std::vector<SP> sps;
  sps.reserve(kS);
  for (int sp = 0; sp < kS; ++sp) {
    double r = rng.uniform();
    int uv = 0; double c = uv_p[0];
    while (uv < 3 && r > c) { ++uv; c += uv_p[uv]; }
    int u = (uv >> 1) & 1, v = uv & 1;
    int k = static_cast<int>(std::lower_bound(tcdf[uv].begin(), tcdf[uv].end(), rng.uniform() * tcdf[uv].back()) - tcdf[uv].begin());
    if (k >= SZ) k = SZ - 1;
    int zc = k & 15, gc = (k >> 4) & 15, gp1 = (k >> 8) & 15;
    SP s{}; s.uv = uv; s.g[n - 1] = gc; if (n >= 2) s.g[n - 2] = gp1;
    for (int i = n - 1; i >= 1; --i) {
      double pz[16];
      for (int zp = 0; zp < 16; ++zp) {
        int df = zp ^ zc; double p = 1.0;
        for (int s0 = 0; s0 < 4; ++s0) p *= ((df >> s0) & 1) ? panel[i].sample[s0].flip : (1.0 - panel[i].sample[s0].flip);
        pz[zp] = p;
      }
      double wg[16], wt = 0.0;
      for (int gm2 = 0; gm2 < 16; ++gm2) {
        double az = 0.0;
        for (int zp = 0; zp < 16; ++zp) az += alpha[uv][i - 1][idx(gm2, gp1, zp)] * pz[zp];
        double em = E[i][0][((zc >> 0) & 1) * 64 + ext_g6(gm2, gp1, gc, 0, u, v)]
                  * E[i][1][((zc >> 1) & 1) * 64 + ext_g6(gm2, gp1, gc, 1, u, v)]
                  * E[i][2][((zc >> 2) & 1) * 64 + ext_g6(gm2, gp1, gc, 2, u, v)]
                  * E[i][3][((zc >> 3) & 1) * 64 + ext_g6(gm2, gp1, gc, 3, u, v)];
        wg[gm2] = az * em; wt += wg[gm2];
      }
      double rg = rng.uniform() * wt, ag = wg[0]; int gm2 = 0;
      while (gm2 < 15 && rg > ag) { ++gm2; ag += wg[gm2]; }
      double wz[16], wzt = 0.0;
      for (int zp = 0; zp < 16; ++zp) { wz[zp] = alpha[uv][i - 1][idx(gm2, gp1, zp)] * pz[zp]; wzt += wz[zp]; }
      double rz = rng.uniform() * wzt, az2 = wz[0]; int zp = 0;
      while (zp < 15 && rz > az2) { ++zp; az2 += wz[zp]; }
      if (i >= 2) s.g[i - 2] = gm2;
      zc = zp; gc = gp1; gp1 = gm2;
    }
    sps.push_back(s);
  }

  int np = n * (n - 1) / 2;
  calls.cis.assign(4 * np, 0.5);
  for (int s = 0; s < 4; ++s) {
    int pidx = 0;
    for (int i = 0; i < n; ++i)
      for (int j = i + 1; j < n; ++j, ++pidx) {
        int bh = 0, cc = 0;
        for (const auto& sp : sps) {
          int u = (sp.uv >> 1) & 1, v = sp.uv & 1;
          auto al = [&](int pos) -> std::pair<int, int> {
            int g = sp.g[pos];
            int a = g & 1, b = (g >> 1) & 1, c = (g >> 2) & 1, d = (g >> 3) & 1;
            if (s == 0) return {a, b};
            if (s == 1) return {c, d};
            if (s == 2) return {a, c};
            return {u ? b : a, v ? d : c};
          };
          auto [x0, y0] = al(i); auto [x1, y1] = al(j);
          if (x0 != y0 && x1 != y1) { ++bh; if (x0 == x1) ++cc; }
        }
        calls.cis[s * np + pidx] = bh > 0 ? static_cast<double>(cc) / bh : 0.5;
      }
  }

  // Pick MAP sample
  int buv = static_cast<int>(std::max_element(uv_p, uv_p + 4) - uv_p);
  calls.paternal = (buv >> 1) & 1; calls.maternal = buv & 1;
  for (int h = 0; h < 4; ++h) calls.paths[h].resize(n);
  for (int i = 0; i < n; ++i) {
    int cnt[16] = {};
    for (const auto& sp : sps) if (sp.uv == buv) cnt[sp.g[i]]++;
    int bg = static_cast<int>(std::max_element(cnt, cnt + 16) - cnt);
    for (int h = 0; h < 4; ++h) calls.paths[h][i] = ((bg >> h) & 1) ? '1' : '0';
  }

  // Stage 2: Exact 3-visit serial mosaic cnLOH HMM on child 2 using Stage 1 germline posteriors
  // (decoupled from germline calling & parents/child3 joint feedback!)
  struct Obs2 { double e0, e1; int has_tag; int tag; double tag_err; int visit; };
  std::vector<std::vector<Obs2>> c2_obs(n);
  for (const auto& f : reads) {
    if (f.sample != 2) continue;
    int k = static_cast<int>(f.sites.size());
    for (int j = 0; j < k; ++j) {
      c2_obs[f.sites[j]].push_back({f.evidence[j][0], f.evidence[j][1], (j == k - 1) ? 1 : 0, f.tag, f.tag_error, f.visit});
    }
  }
  // Extract ordered child-2 germline posteriors from Stage 1 backward samples
  std::vector<std::array<double, 4>> c2_gpost(n, {0.0, 0.0, 0.0, 0.0});
  for (int i = 0; i < n; ++i) {
    double g0 = calls.genotype[2 * n + i][0];
    double g1 = calls.genotype[2 * n + i][1];
    double g2 = calls.genotype[2 * n + i][2];
    c2_gpost[i] = {g0, 0.5 * g1, 0.5 * g1, g2};
  }
  int n_models = 1 + 4 * n;
  std::vector<double> model_ll(n_models, 0.0);
  std::vector<std::vector<std::array<double, 4>>> model_site_c2(n_models, std::vector<std::array<double, 4>>(n));
  for (int mid = 0; mid < n_models; ++mid) {
    bool has_c = (mid > 0);
    int K = has_c ? ((mid - 1) / 4) : n;
    int RT = has_c ? ((mid - 1) % 4) : 0;
    int R = RT & 1, T = RT >> 1;
    double ll_sum = has_c ? std::log(0.20 / n) : std::log(0.20);
    std::vector<std::array<double, 2>> em(n);
    std::vector<std::array<std::array<double, 4>, 2>> em_xx(n);
    for (int i = 0; i < n; ++i) {
      const auto& iv = panel[i];
      const auto& d = iv.sample[2];
      bool act = has_c && (i >= K);
      double mx = -1e300, log_e[2][4];
      for (int z = 0; z < 2; ++z) {
        for (int xx = 0; xx < 4; ++xx) {
          int x0 = xx & 1, x1 = (xx >> 1) & 1;
          double c0 = 1.0 + iv.change * x0, c1 = 1.0 + iv.change * x1;
          double lp = (c2_gpost[i][xx] > 0.0) ? std::log(c2_gpost[i][xx]) : -1e30;
          if (d.exposure > 0.0) {
            auto one_v = [&](int v, int cnt0, int cnt1) -> double {
              double m0 = 1.0, m1 = 1.0;
              if (act) {
                double rho = kRho[T][v];
                if (R == 0) { m0 = 1.0 + rho; m1 = 1.0 - rho; }
                else        { m0 = 1.0 - rho; m1 = 1.0 + rho; }
              }
              double D0 = m0 * c0, D1 = m1 * c1;
              double h0 = (z == 0) ? D0 : D1, h1 = (z == 0) ? D1 : D0;
              double lam0 = 0.15 + d.exposure * ((1.0 - iv.leakage) * h0 + iv.leakage * h1);
              double lam1 = 0.15 + d.exposure * ((1.0 - iv.leakage) * h1 + iv.leakage * h0);
              return log_pois(cnt0, lam0) + log_pois(cnt1, lam1);
            };
            lp += one_v(2, d.count[0], d.count[1]) + one_v(0, iv.earlier[0][0], iv.earlier[0][1]) + one_v(1, iv.earlier[1][0], iv.earlier[1][1]);
          }
          for (const auto& ob : c2_obs[i]) {
            double pi0 = act ? (1.0 - kRho[T][ob.visit]) : 1.0;
            double pi1 = act ? kRho[T][ob.visit] : 0.0;
            double w[4], ws = 0.0;
            int hh[4] = {0, 1, R, R};
            int xs[4] = {x0, x1, R ? x1 : x0, R ? x1 : x0};
            double pp[4] = {pi0, pi0, pi1, pi1};
            for (int sc = 0; sc < 4; ++sc) { w[sc] = pp[sc] * (xs[sc] ? iv.retention : 1.0); ws += w[sc]; }
            double pr = 0.0;
            for (int sc = 0; sc < 4; ++sc) {
              if (w[sc] == 0.0) continue;
              double t = ob.has_tag ? ((ob.tag == (hh[sc] ^ z)) ? (1.0 - ob.tag_err) : ob.tag_err) : 1.0;
              pr += (w[sc] / ws) * (xs[sc] ? ob.e1 : ob.e0) * t;
            }
            lp += (pr > 0.0) ? std::log(pr) : -1e30;
          }
          log_e[z][xx] = lp;
          if (lp > mx) mx = lp;
        }
      }
      ll_sum += mx;
      for (int z = 0; z < 2; ++z) {
        em[i][z] = 0.0;
        for (int xx = 0; xx < 4; ++xx) { em_xx[i][z][xx] = std::exp(log_e[z][xx] - mx); em[i][z] += em_xx[i][z][xx]; }
      }
    }
    std::vector<std::array<double, 2>> fa(n), fb(n);
    fa[0] = {0.5 * em[0][0], 0.5 * em[0][1]};
    double s0 = fa[0][0] + fa[0][1];
    if (s0 > 0) { fa[0][0] /= s0; fa[0][1] /= s0; ll_sum += std::log(s0); }
    for (int i = 1; i < n; ++i) {
      double fl = panel[i].sample[2].flip;
      fa[i][0] = ((1.0 - fl) * fa[i - 1][0] + fl * fa[i - 1][1]) * em[i][0];
      fa[i][1] = (fl * fa[i - 1][0] + (1.0 - fl) * fa[i - 1][1]) * em[i][1];
      double si = fa[i][0] + fa[i][1];
      if (si > 0) { fa[i][0] /= si; fa[i][1] /= si; ll_sum += std::log(si); }
    }
    model_ll[mid] = ll_sum;
    fb[n - 1] = {1.0, 1.0};
    for (int i = n - 2; i >= 0; --i) {
      double fl = panel[i + 1].sample[2].flip;
      double t0 = fb[i + 1][0] * em[i + 1][0], t1 = fb[i + 1][1] * em[i + 1][1];
      fb[i][0] = (1.0 - fl) * t0 + fl * t1;
      fb[i][1] = fl * t0 + (1.0 - fl) * t1;
      double si = fb[i][0] + fb[i][1];
      if (si > 0) { fb[i][0] /= si; fb[i][1] /= si; }
    }
    for (int i = 0; i < n; ++i) {
      double norm = 0.0;
      for (int xx = 0; xx < 4; ++xx) {
        double val = 0.0;
        for (int z = 0; z < 2; ++z) if (em[i][z] > 0.0) val += (fa[i][z] * fb[i][z] / em[i][z]) * em_xx[i][z][xx];
        model_site_c2[mid][i][xx] = val; norm += val;
      }
      if (norm > 0.0) for (int xx = 0; xx < 4; ++xx) model_site_c2[mid][i][xx] /= norm;
    }
  }
  double mx_m = *std::max_element(model_ll.begin(), model_ll.end());
  std::vector<double> mp(n_models);
  double msum = 0.0;
  for (int mid = 0; mid < n_models; ++mid) { mp[mid] = std::exp(model_ll[mid] - mx_m); msum += mp[mid]; }
  for (int mid = 0; mid < n_models; ++mid) mp[mid] /= msum;
  for (int i = 0; i < n; ++i) {
    calls.mosaic[i].fill(0.0);
    for (int mid = 1; mid < n_models; ++mid) {
      int K = (mid - 1) / 4, j = (mid - 1) % 4, R = j & 1;
      if (i >= K) {
        calls.mosaic[i][j] += mp[mid];
        double diff = (R == 0) ? (model_site_c2[mid][i][1] - model_site_c2[mid][i][2])
                               : (model_site_c2[mid][i][2] - model_site_c2[mid][i][1]);
        calls.mosaic[i][4 + j] += mp[mid] * diff;
      }
    }
    double sq = 0.0;
    for (int j = 0; j < 4; ++j) {
      if (std::abs(calls.mosaic[i][4 + j]) > calls.mosaic[i][j])
        calls.mosaic[i][4 + j] = std::copysign(calls.mosaic[i][j], calls.mosaic[i][4 + j]);
      sq += std::abs(calls.mosaic[i][4 + j]);
    }
    double gh = calls.genotype[2 * n + i][1];
    if (sq > gh && sq > 0.0) for (int j = 0; j < 4; ++j) calls.mosaic[i][4 + j] *= (gh / sq);
  }

  return calls;
}

}  // namespace spoa
