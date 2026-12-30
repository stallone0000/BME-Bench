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

constexpr double kRho[2][3] = {
    {0.68, 0.88, 0.97},
    {0.03, 0.29, 0.92},
};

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

  const int L = static_cast<int>(u.size());
  const int M = static_cast<int>(obs.size());
  const double sub = noise.substitution;
  const double gap = noise.gap;
  const double p_match = 1.0 - sub;
  const double p_mis = sub / 3.0;
  const double neg_inf = -std::numeric_limits<double>::infinity();

  auto log_sub_prob = [&](int matches, int mismatches) -> double {
    if (mismatches > 0 && p_mis <= 0.0) return neg_inf;
    if (matches > 0 && p_match <= 0.0) return neg_inf;
    double v = 0.0;
    if (matches > 0) v += matches * std::log(p_match);
    if (mismatches > 0) v += mismatches * std::log(p_mis);
    return v;
  };

  if (M == L) {
    if (1.0 - gap <= 0.0) return neg_inf;
    int mm = 0;
    for (int i = 0; i < L; ++i) mm += (u[i] != obs[i]);
    double ls = log_sub_prob(L - mm, mm);
    return (ls == neg_inf) ? neg_inf : (std::log(1.0 - gap) + ls);
  } else if (M == L - 1) {
    if (gap <= 0.0 || L <= 0) return neg_inf;
    std::vector<int> pref(L, 0), suff(L + 1, 0);
    for (int i = 0; i < L - 1; ++i) pref[i + 1] = pref[i] + (u[i] != obs[i]);
    for (int i = L - 1; i >= 1; --i) suff[i] = suff[i + 1] + (u[i] != obs[i - 1]);
    double acc = neg_inf;
    for (int d = 0; d < L; ++d) {
      int mm = pref[d] + suff[d + 1];
      acc = logsumexp2(acc, log_sub_prob((L - 1) - mm, mm));
    }
    return (acc == neg_inf) ? neg_inf : (std::log(gap * 0.5 / L) + acc);
  } else if (M == L + 1) {
    if (gap <= 0.0) return neg_inf;
    std::vector<int> pref(L + 1, 0), suff(L + 1, 0);
    for (int i = 0; i < L; ++i) pref[i + 1] = pref[i] + (u[i] != obs[i]);
    for (int i = L - 1; i >= 0; --i) suff[i] = suff[i + 1] + (u[i] != obs[i + 1]);
    double acc = neg_inf;
    for (int b = 0; b <= L; ++b) {
      int mm = pref[b] + suff[b];
      acc = logsumexp2(acc, log_sub_prob(L - mm, mm));
    }
    return (acc == neg_inf) ? neg_inf : (std::log(gap * 0.5 * 0.25 / (L + 1)) + acc);
  }
  return neg_inf;
}

inline double log_pois(int k, double lam) {
  return k * std::log(lam) - lam;
}

}  // namespace

// Strong competent 2-stage decoupled baseline:
// - Uses exact sequence likelihood in Evidence (zero sequence handicap)
// - Stage 1: Per-site Mendelian pedigree calling (exact depth + single-site molecules
//            + local tag/depth Z marginalization, WITHOUT cross-site spanning/mosaic coupling)
// - Stage 1b: Standard read-backed pairwise cis phasing (intact spanning reads)
// - Stage 2: Serial 3-visit mosaic cnLOH tract HMM conditioned on Stage 1 germline posteriors
//            (ignoring joint feedback of mosaic clone on germline calling & cross-site Z phase)
std::vector<Pair> Graph::Evidence(const std::vector<Noise>& noise) {
  if (noise.empty()) return {};
  auto extract_seq = [&](std::uint32_t label) -> std::string {
    std::string s;
    const Node* it = sequences_[label];
    while (it) {
      s.push_back(static_cast<char>(decoder_[it->code]));
      it = it->Successor(label);
    }
    return s;
  };
  std::string tpl0 = extract_seq(0);
  std::string tpl1 = extract_seq(1);
  std::vector<Pair> out(noise.size());
  for (size_t r = 0; r < noise.size(); ++r) {
    std::string obs = extract_seq(static_cast<std::uint32_t>(r + 2));
    double lp0 = log_obs_given_template(obs, tpl0, noise[r]);
    double lp1 = log_obs_given_template(obs, tpl1, noise[r]);
    double al = noise[r].alias;
    const double neg_inf = -std::numeric_limits<double>::infinity();
    double l_keep = (1.0 - al > 0.0) ? std::log(1.0 - al) : neg_inf;
    double l_flip = (al > 0.0) ? std::log(al) : neg_inf;
    double lw0 = logsumexp2(lp0 == neg_inf || l_keep == neg_inf ? neg_inf : lp0 + l_keep,
                            lp1 == neg_inf || l_flip == neg_inf ? neg_inf : lp1 + l_flip);
    double lw1 = logsumexp2(lp0 == neg_inf || l_flip == neg_inf ? neg_inf : lp0 + l_flip,
                            lp1 == neg_inf || l_keep == neg_inf ? neg_inf : lp1 + l_keep);
    if (lw0 == neg_inf && lw1 == neg_inf) out[r] = {0.5, 0.5};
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

  // Stage 1: Per-site Mendelian likelihoods per sample & ordered genotype (x0, x1)
  // Marginalize Z(s, i) per site independently using visit-2 depth + all read observations at site i
  struct Obs1 { double e0, e1; int has_tag; int tag; double tag_err; int visit; };
  std::vector<std::array<std::vector<Obs1>, 4>> site_obs(n);
  for (const auto& f : reads) {
    int k = static_cast<int>(f.sites.size());
    for (int j = 0; j < k; ++j) {
      int si = f.sites[j];
      site_obs[si][f.sample].push_back({
          f.evidence[j][0], f.evidence[j][1],
          (j == k - 1) ? 1 : 0, f.tag, f.tag_error, f.visit});
    }
  }

  // Per-site per-sample logL(s, x0, x1) marginalizing Z in {0,1}, assuming normal (no mosaic)
  std::vector<std::array<std::array<double, 4>, 4>> site_ll(n);
  for (int i = 0; i < n; ++i) {
    const auto& iv = panel[i];
    for (int s = 0; s < 4; ++s) {
      const auto& d = iv.sample[s];
      for (int xx = 0; xx < 4; ++xx) {
        int x0 = xx & 1, x1 = (xx >> 1) & 1;
        double c0 = 1.0 + iv.change * x0;
        double c1 = 1.0 + iv.change * x1;
        double lp_z[2] = {0.0, 0.0};
        for (int z = 0; z < 2; ++z) {
          double lp = 0.0;
          if (d.exposure > 0.0) {
            double h0 = (z == 0) ? c0 : c1;
            double h1 = (z == 0) ? c1 : c0;
            double lam0 = 0.15 + d.exposure * ((1.0 - iv.leakage) * h0 + iv.leakage * h1);
            double lam1 = 0.15 + d.exposure * ((1.0 - iv.leakage) * h1 + iv.leakage * h0);
            lp += log_pois(d.count[0], lam0) + log_pois(d.count[1], lam1);
          }
          double w0 = x0 ? iv.retention : 1.0;
          double w1 = x1 ? iv.retention : 1.0;
          double p0 = w0 / (w0 + w1), p1 = w1 / (w0 + w1);
          for (const auto& ob : site_obs[i][s]) {
            double t0 = ob.has_tag ? ((ob.tag == (0 ^ z)) ? (1.0 - ob.tag_err) : ob.tag_err) : 1.0;
            double t1 = ob.has_tag ? ((ob.tag == (1 ^ z)) ? (1.0 - ob.tag_err) : ob.tag_err) : 1.0;
            double pr = p0 * (x0 ? ob.e1 : ob.e0) * t0 + p1 * (x1 ? ob.e1 : ob.e0) * t1;
            lp += (pr > 0.0) ? std::log(pr) : -1e30;
          }
          lp_z[z] = lp;
        }
        site_ll[i][s][xx] = logsumexp2(lp_z[0], lp_z[1]) - std::log(2.0);
      }
    }
  }

  // Combine per-site across family for each (u, v)
  std::array<double, 4> uv_ll = {0, 0, 0, 0};
  std::array<std::vector<std::array<double, 16>>, 4> uv_gpost;
  for (int uv = 0; uv < 4; ++uv) {
    int u = (uv >> 1) & 1, v = uv & 1;
    uv_gpost[uv].resize(n);
    for (int i = 0; i < n; ++i) {
      double f = freq[i];
      double lg[16];
      double mx = -1e300;
      for (int g = 0; g < 16; ++g) {
        int a = (g >> 0) & 1, b = (g >> 1) & 1, c = (g >> 2) & 1, d = (g >> 3) & 1;
        double lp = 0.0;
        for (int bit : {a, b, c, d}) lp += std::log(bit ? f : (1.0 - f));
        lp += site_ll[i][0][a | (b << 1)];
        lp += site_ll[i][1][c | (d << 1)];
        lp += site_ll[i][2][a | (c << 1)];
        int p3 = u ? b : a, m3 = v ? d : c;
        lp += site_ll[i][3][p3 | (m3 << 1)];
        lg[g] = lp;
        if (lp > mx) mx = lp;
      }
      double sum = 0.0;
      for (int g = 0; g < 16; ++g) {
        uv_gpost[uv][i][g] = std::exp(lg[g] - mx);
        sum += uv_gpost[uv][i][g];
      }
      for (int g = 0; g < 16; ++g) uv_gpost[uv][i][g] /= sum;
      uv_ll[uv] += mx + std::log(sum);
    }
  }

  double mx_uv = *std::max_element(uv_ll.begin(), uv_ll.end());
  std::array<double, 4> uv_prob{};
  double uv_sum = 0.0;
  for (int uv = 0; uv < 4; ++uv) {
    uv_prob[uv] = std::exp(uv_ll[uv] - mx_uv);
    uv_sum += uv_prob[uv];
  }
  for (int uv = 0; uv < 4; ++uv) uv_prob[uv] /= uv_sum;
  int best_uv = static_cast<int>(std::max_element(uv_prob.begin(), uv_prob.end()) - uv_prob.begin());
  int bu = (best_uv >> 1) & 1, bv = best_uv & 1;

  Calls calls;
  calls.paternal = bu;
  calls.maternal = bv;
  calls.genotype.assign(4 * n, {0.0, 0.0, 0.0});
  for (int uv = 0; uv < 4; ++uv) {
    int u = (uv >> 1) & 1, v = uv & 1;
    double pw = uv_prob[uv];
    for (int i = 0; i < n; ++i) {
      for (int g = 0; g < 16; ++g) {
        double p = pw * uv_gpost[uv][i][g];
        int a = (g >> 0) & 1, b = (g >> 1) & 1, c = (g >> 2) & 1, d = (g >> 3) & 1;
        calls.genotype[0 * n + i][a + b] += p;
        calls.genotype[1 * n + i][c + d] += p;
        calls.genotype[2 * n + i][a + c] += p;
        calls.genotype[3 * n + i][(u ? b : a) + (v ? d : c)] += p;
      }
    }
  }

  // Stage 1b: Pairwise read-backed phasing for cis (per individual using spanning reads only)
  // Compute log-odds of cis vs trans for every adjacent/distance-2 pair from spanning reads
  const int n_pairs = n * (n - 1) / 2;
  calls.cis.assign(4 * n_pairs, 0.5);
  std::array<std::vector<std::vector<double>>, 4> pair_ll_diff;
  for (int s = 0; s < 4; ++s) pair_ll_diff[s].assign(n, std::vector<double>(n, 0.0));
  for (const auto& f : reads) {
    int k = static_cast<int>(f.sites.size());
    if (k < 2) continue;
    int s = f.sample;
    for (int a = 0; a < k; ++a) {
      for (int b = a + 1; b < k; ++b) {
        int i = f.sites[a], j = f.sites[b];
        double r_i = panel[i].retention, r_j = panel[j].retention;
        // Cis (00, 11) vs Trans (01, 10)
        double wc0 = 1.0, wc1 = r_i * r_j;
        double p_cis_intact = (wc0 * f.evidence[a][0] * f.evidence[b][0] +
                               wc1 * f.evidence[a][1] * f.evidence[b][1]) / (wc0 + wc1);
        double wt0 = r_j, wt1 = r_i;
        double p_trans_intact = (wt0 * f.evidence[a][0] * f.evidence[b][1] +
                                 wt1 * f.evidence[a][1] * f.evidence[b][0]) / (wt0 + wt1);
        double p_sp = ((f.evidence[a][0] + r_i * f.evidence[a][1]) / (1.0 + r_i)) *
                      ((f.evidence[b][0] + r_j * f.evidence[b][1]) / (1.0 + r_j));
        double p_cis = (1.0 - f.split) * p_cis_intact + f.split * p_sp;
        double p_trans = (1.0 - f.split) * p_trans_intact + f.split * p_sp;
        if (p_cis > 0 && p_trans > 0)
          pair_ll_diff[s][i][j] += std::log(p_cis / p_trans);
      }
    }
  }
  // Propagate pairwise cis log-odds across the chain using a 2-state phase chain per individual
  for (int s = 0; s < 4; ++s) {
    // Simple DP over phase bit phi_i in {0, 1} (for i=0..n-1, fix phi_0=0)
    // Edge (i, j) with j-i <= 2 has potential exp(0.5 * L[i][j] * (phi_i == phi_j ? +1 : -1))
    // Use exact sum over 2^(n-1) if n <= 12 else greedy chain
    std::vector<double> cis_mat(n * n, 0.5);
    if (n <= 12) {
      int n_mask = 1 << n;
      std::vector<double> lw(n_mask, 0.0);
      double mx = -1e300;
      for (int mask = 0; mask < n_mask; ++mask) {
        double sc = 0.0;
        for (int i = 0; i < n; ++i) {
          for (int j = i + 1; j < std::min(n, i + 3); ++j) {
            if (pair_ll_diff[s][i][j] == 0.0) continue;
            bool same = (((mask >> i) & 1) == ((mask >> j) & 1));
            sc += same ? 0.5 * pair_ll_diff[s][i][j] : -0.5 * pair_ll_diff[s][i][j];
          }
        }
        lw[mask] = sc;
        if (sc > mx) mx = sc;
      }
      double zsum = 0.0;
      for (int mask = 0; mask < n_mask; ++mask) { lw[mask] = std::exp(lw[mask] - mx); zsum += lw[mask]; }
      int pidx = 0;
      for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j, ++pidx) {
          double psame = 0.0;
          for (int mask = 0; mask < n_mask; ++mask) {
            if (((mask >> i) & 1) == ((mask >> j) & 1)) psame += lw[mask];
          }
          calls.cis[s * n_pairs + pidx] = psame / zsum;
        }
      }
    } else {
      int pidx = 0;
      for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j, ++pidx) {
          double d = pair_ll_diff[s][i][j];
          calls.cis[s * n_pairs + pidx] = 1.0 / (1.0 + std::exp(-d));
        }
      }
    }
  }

  // Hard calls: MAP per-site founder genotype under best_uv, phased greedily using cis[2] & cis[0]
  for (int h = 0; h < 4; ++h) calls.paths[h].assign(n, '0');
  for (int i = 0; i < n; ++i) {
    int bg = static_cast<int>(
        std::max_element(uv_gpost[best_uv][i].begin(), uv_gpost[best_uv][i].end()) -
        uv_gpost[best_uv][i].begin());
    for (int h = 0; h < 4; ++h) calls.paths[h][i] = ((bg >> h) & 1) ? '1' : '0';
  }

  // Stage 2: Serial 3-visit mosaic cnLOH calling given Stage 1 child-2 germline posteriors
  // Evaluate all 1 + 4n clone states across child 2's 3-visit depth + molecules,
  // using a 2-state Z(2, i) HMM across sites!
  std::vector<std::array<double, 4>> c2_gpost(n, {0, 0, 0, 0});
  for (int uv = 0; uv < 4; ++uv) {
    double pw = uv_prob[uv];
    for (int i = 0; i < n; ++i) {
      for (int g = 0; g < 16; ++g) {
        int a = (g >> 0) & 1, c = (g >> 2) & 1;
        c2_gpost[i][a | (c << 1)] += pw * uv_gpost[uv][i][g];
      }
    }
  }

  int n_models = 1 + 4 * n;
  std::vector<double> model_ll(n_models, 0.0);
  // Pre-store posterior child-2 allele distribution conditioned on each model at each site
  std::vector<std::vector<std::array<double, 4>>> model_site_c2(n_models, std::vector<std::array<double, 4>>(n));

  for (int mid = 0; mid < n_models; ++mid) {
    bool has_c = (mid > 0);
    int K = has_c ? ((mid - 1) / 4) : n;
    int RT = has_c ? ((mid - 1) % 4) : 0;
    int R = RT & 1, T = RT >> 1;
    double log_prior = has_c ? std::log(0.20 / n) : std::log(0.20);

    // 2-state forward-backward over Z(2, i)
    std::vector<std::array<double, 2>> em(n);
    std::vector<std::array<std::array<double, 4>, 2>> em_xx(n);
    double ll_sum = log_prior;

    for (int i = 0; i < n; ++i) {
      const auto& iv = panel[i];
      const auto& d = iv.sample[2];
      bool act = has_c && (i >= K);
      double mx = -1e300;
      double log_e[2][4];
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
            lp += one_v(2, d.count[0], d.count[1]);
            lp += one_v(0, iv.earlier[0][0], iv.earlier[0][1]);
            lp += one_v(1, iv.earlier[1][0], iv.earlier[1][1]);
          }
          for (const auto& ob : site_obs[i][2]) {
            double pi0 = act ? (1.0 - kRho[T][ob.visit]) : 1.0;
            double pi1 = act ? kRho[T][ob.visit] : 0.0;
            double w[4], ws = 0.0;
            int hh[4] = {0, 1, R, R};
            int xx_src[4] = {x0, x1, R ? x1 : x0, R ? x1 : x0};
            double pp[4] = {pi0, pi0, pi1, pi1};
            for (int sc = 0; sc < 4; ++sc) {
              w[sc] = pp[sc] * (xx_src[sc] ? iv.retention : 1.0);
              ws += w[sc];
            }
            double pr = 0.0;
            for (int sc = 0; sc < 4; ++sc) {
              if (w[sc] == 0.0) continue;
              double t = ob.has_tag ? ((ob.tag == (hh[sc] ^ z)) ? (1.0 - ob.tag_err) : ob.tag_err) : 1.0;
              pr += (w[sc] / ws) * (xx_src[sc] ? ob.e1 : ob.e0) * t;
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
        for (int xx = 0; xx < 4; ++xx) {
          em_xx[i][z][xx] = std::exp(log_e[z][xx] - mx);
          em[i][z] += em_xx[i][z][xx];
        }
      }
    }

    // Forward-backward on Z
    std::vector<std::array<double, 2>> fa(n), fb(n);
    fa[0][0] = 0.5 * em[0][0];
    fa[0][1] = 0.5 * em[0][1];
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
        for (int z = 0; z < 2; ++z) {
          if (em[i][z] > 0.0) val += (fa[i][z] * fb[i][z] / em[i][z]) * em_xx[i][z][xx];
        }
        model_site_c2[mid][i][xx] = val;
        norm += val;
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
      int K = (mid - 1) / 4;
      int j = (mid - 1) % 4;
      int R = j & 1;
      if (i >= K) {
        calls.mosaic[i][j] += mp[mid];
        double p10 = model_site_c2[mid][i][1];  // x0=1, x1=0
        double p01 = model_site_c2[mid][i][2];  // x0=0, x1=1
        double diff = (R == 0) ? (p10 - p01) : (p01 - p10);
        calls.mosaic[i][4 + j] += mp[mid] * diff;
      }
    }
    // Enforce hard conservation invariant sum(|Q|) <= genotype[2*n+i][1] cleanly
    double sum_abs_q = 0.0;
    for (int j = 0; j < 4; ++j) {
      if (std::abs(calls.mosaic[i][4 + j]) > calls.mosaic[i][j]) {
        calls.mosaic[i][4 + j] = std::copysign(calls.mosaic[i][j], calls.mosaic[i][4 + j]);
      }
      sum_abs_q += std::abs(calls.mosaic[i][4 + j]);
    }
    double ghet = calls.genotype[2 * n + i][1];
    if (sum_abs_q > ghet && sum_abs_q > 0.0) {
      double scale = ghet / sum_abs_q;
      for (int j = 0; j < 4; ++j) calls.mosaic[i][4 + j] *= scale;
    }
  }

  return calls;
}

}  // namespace spoa
