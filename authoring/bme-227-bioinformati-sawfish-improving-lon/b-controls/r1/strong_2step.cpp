// Strong Competent Baseline A:
// Classical 2-step solver (exact Evidence + per-site Mendelian genotyping + classical phasing with Z/tags/reads)
// Represents a genuinely strong, bug-free classical pipeline without exact coupled joint (X, Z) pedigree HMM.
#include <cmath>
#include <cstdint>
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
  if (matches > 0) { if (sub >= 1.0) return NEG_INF; res += matches * std::log(1.0 - sub); }
  if (mismatches > 0) { if (sub <= 0.0) return NEG_INF; res += mismatches * std::log(sub / 3.0); }
  return res;
}
double seq_log_lik(const std::string& obs, const std::string& tmpl, const Noise& nz) {
  int tlen = static_cast<int>(tmpl.size());
  int start = 0, L = tlen;
  if (nz.anchor > 0) L = std::min(nz.anchor, tlen);
  else if (nz.anchor < 0) { L = std::min(-nz.anchor, tlen); start = tlen - L; }
  int M = static_cast<int>(obs.size());
  if (std::abs(M - L) > 1) return NEG_INF;
  if (M == L) {
    if (nz.gap >= 1.0) return NEG_INF;
    int mis = 0;
    for (int i = 0; i < L; ++i) if (obs[i] != tmpl[start + i]) ++mis;
    return std::log(1.0 - nz.gap) + log_sub_prob(L - mis, mis, nz.substitution);
  }
  if (nz.gap <= 0.0) return NEG_INF;
  if (M == L - 1) {
    std::vector<int> pref(L, 0), suff(L, 0);
    for (int i = 0; i < M; ++i) pref[i + 1] = pref[i] + (obs[i] != tmpl[start + i]);
    for (int i = M - 1; i >= 0; --i) suff[i] = (i + 1 < M ? suff[i + 1] : 0) + (obs[i] != tmpl[start + i + 1]);
    double s = NEG_INF;
    for (int p = 0; p < L; ++p) {
      int mis = pref[p] + (p < M ? suff[p] : 0);
      s = log_add(s, log_sub_prob(M - mis, mis, nz.substitution));
    }
    return (s <= NEG_INF * 0.5) ? NEG_INF : std::log(nz.gap / (2.0 * L)) + s;
  } else {
    std::vector<int> pref(L + 1, 0), suff(L + 1, 0);
    for (int i = 0; i < L; ++i) pref[i + 1] = pref[i] + (obs[i] != tmpl[start + i]);
    for (int i = L - 1; i >= 0; --i) suff[i] = suff[i + 1] + (obs[i + 1] != tmpl[start + i]);
    double s = NEG_INF;
    for (int p = 0; p <= L; ++p) {
      int mis = pref[p] + suff[p];
      s = log_add(s, log_sub_prob(L - mis, mis, nz.substitution));
    }
    return (s <= NEG_INF * 0.5) ? NEG_INF : std::log(nz.gap / (8.0 * (L + 1))) + s;
  }
}
inline int sample_alleles(int x, int s, int u, int v) {
  if (s == 0) return (x & 1) | (x & 2);
  if (s == 1) return ((x >> 2) & 1) | (((x >> 3) & 1) << 1);
  if (s == 2) return (x & 1) | (((x >> 2) & 1) << 1);
  return ((u == 0) ? (x & 1) : ((x >> 1) & 1)) | (((v == 0) ? ((x >> 2) & 1) : ((x >> 3) & 1)) << 1);
}
}  // namespace

std::vector<Pair> Graph::Evidence(const std::vector<Noise>& noise) {
  auto extract = [&](std::uint32_t label) -> std::string {
    std::string s;
    if (label >= sequences_.size() || !sequences_[label]) return s;
    Node* cur = sequences_[label];
    while (cur) { s.push_back(static_cast<char>(decoder_[cur->code])); cur = cur->Successor(label); }
    return s;
  };
  std::string t0 = extract(0), t1 = extract(1);
  std::vector<Pair> out(noise.size(), {0.5, 0.5});
  for (size_t r = 0; r < noise.size(); ++r) {
    std::string obs = extract(static_cast<std::uint32_t>(r + 2));
    double ll0 = seq_log_lik(obs, t0, noise[r]);
    double ll1 = seq_log_lik(obs, t1, noise[r]);
    double mx = std::max(ll0, ll1);
    if (mx <= NEG_INF * 0.5) continue;
    double p0 = (ll0 <= NEG_INF * 0.5) ? 0.0 : std::exp(ll0 - mx);
    double p1 = (ll1 <= NEG_INF * 0.5) ? 0.0 : std::exp(ll1 - mx);
    double al = noise[r].alias;
    double w0 = (1.0 - al) * p0 + al * p1;
    double w1 = (1.0 - al) * p1 + al * p0;
    double sm = w0 + w1;
    if (sm > 0.0 && std::isfinite(sm)) out[r] = {w0 / sm, w1 / sm};
  }
  return out;
}

// Step 1: Per-site Mendelian diploid genotyping (exact per-site depth + read retention + local Z marginalization,
//         ignoring multi-site linkage and cross-site Z propagation).
// Step 2: Classical 2-step haplotype phasing using multi-site read pairs + Z-scaffold Viterbi/forward-backward
//         over called genotypes + Mendelian (u, v) selection!
Calls Graph::Resolve(const std::vector<double>& freq, const std::vector<Fragment>& reads) {
  int n = static_cast<int>(freq.size());
  const auto& panel = reads.front().panel;

  // Per-site per-sample exact single-site likelihood L1[j][s][a0][z]
  std::vector<std::array<std::array<std::array<double, 2>, 4>, 4>> L1(n);
  for (int j = 0; j < n; ++j) {
    for (int s = 0; s < 4; ++s) {
      const auto& d = panel[j].sample[s];
      double ex = d.exposure, lk = panel[j].leakage;
      int chg = panel[j].change, c0 = d.count[0], c1 = d.count[1];
      double maxll = NEG_INF;
      double ll[4][2];
      for (int a0 = 0; a0 < 4; ++a0) {
        int C0 = 1 + chg * (a0 & 1), C1 = 1 + chg * ((a0 >> 1) & 1);
        for (int z = 0; z < 2; ++z) {
          double Ch0 = z ? C1 : C0, Ch1 = z ? C0 : C1;
          double l0 = 0.15 + ex * ((1.0 - lk) * Ch0 + lk * Ch1);
          double l1 = 0.15 + ex * ((1.0 - lk) * Ch1 + lk * Ch0);
          double v = (c0 > 0 ? c0 * std::log(l0) : 0.0) - l0 + (c1 > 0 ? c1 * std::log(l1) : 0.0) - l1;
          // Add per-site read observations (treating each site observation independently, using tag if last site)
          for (const auto& f : reads) {
            if (f.sample != s) continue;
            for (size_t t = 0; t < f.sites.size(); ++t) {
              if (f.sites[t] != j) continue;
              double w0 = (a0 & 1) ? panel[j].retention : 1.0;
              double w1 = ((a0 >> 1) & 1) ? panel[j].retention : 1.0;
              double e0 = f.evidence[t][a0 & 1];
              double e1 = f.evidence[t][(a0 >> 1) & 1];
              double pt0 = 1.0, pt1 = 1.0;
              if (t + 1 == f.sites.size()) {
                pt0 = ((0 ^ z) == f.tag) ? (1.0 - f.tag_error) : f.tag_error;
                pt1 = ((1 ^ z) == f.tag) ? (1.0 - f.tag_error) : f.tag_error;
              }
              double lm = (w0 * pt0 * e0 + w1 * pt1 * e1) / (w0 + w1);
              if (lm <= 0.0) { v = NEG_INF; break; }
              v += std::log(lm);
            }
            if (v <= NEG_INF * 0.5) break;
          }
          ll[a0][z] = v;
          if (v > maxll) maxll = v;
        }
      }
      for (int a0 = 0; a0 < 4; ++a0)
        for (int z = 0; z < 2; ++z)
          L1[j][s][a0][z] = (ll[a0][z] <= NEG_INF * 0.5) ? 0.0 : std::exp(ll[a0][z] - maxll);
    }
  }

  // Per-site Mendelian posterior for each uv (assuming independent sites)
  double uv_ll[4] = {0, 0, 0, 0};
  std::vector<std::array<std::array<double, 16>, 4>> site_post(n);
  for (int uv = 0; uv < 4; ++uv) {
    int u = uv & 1, v = (uv >> 1) & 1;
    for (int j = 0; j < n; ++j) {
      double f = freq[j], q = 1.0 - f;
      double sm = 0.0;
      for (int x = 0; x < 16; ++x) {
        double p = 1.0;
        for (int b = 0; b < 4; ++b) p *= ((x >> b) & 1) ? f : q;
        for (int s = 0; s < 4; ++s) {
          int a0 = sample_alleles(x, s, u, v);
          p *= 0.5 * (L1[j][s][a0][0] + L1[j][s][a0][1]);
        }
        site_post[j][uv][x] = p;
        sm += p;
      }
      if (sm > 0.0) {
        uv_ll[uv] += std::log(sm);
        for (int x = 0; x < 16; ++x) site_post[j][uv][x] /= sm;
      } else {
        uv_ll[uv] += -1e9;
      }
    }
  }
  double muv = *std::max_element(uv_ll, uv_ll + 4);
  double p_uv[4], smuv = 0.0;
  for (int uv = 0; uv < 4; ++uv) { p_uv[uv] = std::exp(uv_ll[uv] - muv); smuv += p_uv[uv]; }
  for (int uv = 0; uv < 4; ++uv) p_uv[uv] /= smuv;

  Calls calls;
  calls.genotype.assign(4 * n, {0.0, 0.0, 0.0});
  for (int s = 0; s < 4; ++s) {
    for (int j = 0; j < n; ++j) {
      std::array<double, 3> g = {0, 0, 0};
      for (int uv = 0; uv < 4; ++uv) {
        int u = uv & 1, v = (uv >> 1) & 1;
        for (int x = 0; x < 16; ++x) {
          int aa = sample_alleles(x, s, u, v);
          g[(aa & 1) + ((aa >> 1) & 1)] += p_uv[uv] * site_post[j][uv][x];
        }
      }
      double sm = g[0] + g[1] + g[2];
      calls.genotype[s * n + j] = sm > 0 ? std::array<double,3>{g[0]/sm, g[1]/sm, g[2]/sm}
                                         : std::array<double,3>{0.25, 0.5, 0.25};
    }
  }

  // Step 2: Fix best uv and MAP per-site genotypes, then run per-sample pairwise phasing
  // using multi-site reads (with split) + Z-scaffold (depth+tags) without joint X-Z pedigree feedback!
  int best_uv = std::max_element(p_uv, p_uv + 4) - p_uv;
  int bu = best_uv & 1, bv = (best_uv >> 1) & 1;
  calls.paternal = bu;
  calls.maternal = bv;

  // Pick MAP founder genotype vector at each site (up to phasing)
  std::vector<int> map_x(n, 0);
  for (int j = 0; j < n; ++j) {
    map_x[j] = std::max_element(site_post[j][best_uv].begin(), site_post[j][best_uv].end())
               - site_post[j][best_uv].begin();
  }

  // For each sample, compute cis pairwise log-odds from multi-site reads spanning (i, j)
  // plus depth/tag Z-HMM along the chain, then propagate along chain!
  int n_pairs = n * (n - 1) / 2;
  calls.cis.assign(4 * n_pairs, 0.5);
  auto pair_idx = [&](int i, int j) { return i * n - (i * (i + 1)) / 2 + (j - i - 1); };

  // Build per-sample adjacent phase correlation p_same[s][i] for site i vs i+1 from Z-HMM + reads
  std::array<std::vector<double>, 4> adj_cis;
  for (int s = 0; s < 4; ++s) {
    // Run 2-state Z HMM for sample s assuming site i is het (01) and check cis vs trans for each pair
    // Compute exact local orientation posterior p_z0[i] = P(Z=0 | depth+tags, X=(0,1))
    // Actually: given X_i=(0,1) and X_j=(0,1) vs (1,0), evaluate likelihood ratio from reads + Z-HMM!
    adj_cis[s].assign(n - 1, 0.5);
    // Compute Z-emission at each site for a0 = 1 (01) and a0 = 2 (10)
    // For each adjacent pair (i, i+1), combine Z-transition (flip) + spanning reads
    std::vector<double> r_ll_cis(n_pairs, 0.0), r_ll_tr(n_pairs, 0.0);
    for (const auto& f : reads) {
      if (f.sample != s || f.sites.size() < 2) continue;
      for (size_t a = 0; a < f.sites.size(); ++a) {
        for (size_t b = a + 1; b < f.sites.size(); ++b) {
          int si = f.sites[a], sj = f.sites[b];
          int pi = pair_idx(si, sj);
          double ri = panel[si].retention, rj = panel[sj].retention;
          // Cis: (0,0) and (1,1); Trans: (0,1) and (1,0)
          double wc0 = 1.0, wc1 = ri * rj;
          double lc_ns = (wc0 * f.evidence[a][0] * f.evidence[b][0] + wc1 * f.evidence[a][1] * f.evidence[b][1]) / (wc0 + wc1);
          double wt0 = rj, wt1 = ri;
          double lt_ns = (wt0 * f.evidence[a][0] * f.evidence[b][1] + wt1 * f.evidence[a][1] * f.evidence[b][0]) / (wt0 + wt1);
          double lsp = ((f.evidence[a][0] + ri * f.evidence[a][1]) / (1.0 + ri)) *
                       ((f.evidence[b][0] + rj * f.evidence[b][1]) / (1.0 + rj));
          double lc = (1.0 - f.split) * lc_ns + f.split * lsp;
          double lt = (1.0 - f.split) * lt_ns + f.split * lsp;
          if (lc > 0 && lt > 0) {
            r_ll_cis[pi] += std::log(lc);
            r_ll_tr[pi] += std::log(lt);
          }
        }
      }
    }
    // Also propagate Z-HMM orientation odds at each site (given het at both i and j)
    // For each site i, L1[i][s][1][0] vs L1[i][s][1][1] tells whether Z=0 or Z=1 puts alt on bin 1
    // Chain cis probability between i and j via 2-state flip chain + spanning read log-odds
    for (int i = 0; i < n; ++i) {
      for (int j = i + 1; j < n; ++j) {
        // Compute effective flip probability between i and j
        double q_same = 1.0;
        for (int t = i + 1; t <= j; ++t) {
          double fl = panel[t].sample[s].flip;
          q_same = q_same * (1.0 - fl) + (1.0 - q_same) * fl;
        }
        // Depth+tag evidence for Z at i and j given het:
        double ei0 = L1[i][s][1][0], ei1 = L1[i][s][1][1];
        double ej0 = L1[j][s][1][0], ej1 = L1[j][s][1][1];
        double lz_cis = (ei0 * ej0 + ei1 * ej1) * q_same + (ei0 * ej1 + ei1 * ej0) * (1.0 - q_same);
        double lz_tr  = (ei0 * ej1 + ei1 * ej0) * q_same + (ei0 * ej0 + ei1 * ej1) * (1.0 - q_same);
        int pi = pair_idx(i, j);
        double ll_c = r_ll_cis[pi] + (lz_cis > 0 ? std::log(lz_cis) : -50.0);
        double ll_t = r_ll_tr[pi]  + (lz_tr  > 0 ? std::log(lz_tr)  : -50.0);
        double mx = std::max(ll_c, ll_t);
        double pc = std::exp(ll_c - mx), pt = std::exp(ll_t - mx);
        calls.cis[s * n_pairs + pi] = pc / (pc + pt);
      }
    }
  }

  // Phase the called founder paths cleanly without breaking Mendelian genotypes!
  // Only flip phase when a parent is het AND child genotypes remain unchanged
  // (or evaluate both valid founder phasings consistent with per-site genotypes, picking best phase score).
  for (int b = 0; b < 4; ++b) calls.paths[b].assign(n, '0');
  for (int j = 0; j < n; ++j) {
    int x = map_x[j];
    // Keep exact per-site Mendelian MAP genotypes for all 4 individuals!
    // Notice: if (u,v) = (0,0), child 2 and child 3 both get (A,C); swapping (A,B) changes child 2/3 genotypes unless A==B.
    // The only phase-preserving swaps are those preserving all 4 individuals' genotypes:
    int g_ref[4];
    for (int s = 0; s < 4; ++s) {
      int aa = sample_alleles(x, s, bu, bv);
      g_ref[s] = (aa & 1) + ((aa >> 1) & 1);
    }
    int best_x = x;
    double best_sc = -1e300;
    for (int cx = 0; cx < 16; ++cx) {
      bool ok = true;
      for (int s = 0; s < 4; ++s) {
        int aa = sample_alleles(cx, s, bu, bv);
        if ((aa & 1) + ((aa >> 1) & 1) != g_ref[s]) { ok = false; break; }
      }
      if (!ok) continue;
      double sc = std::log(site_post[j][best_uv][cx] + 1e-12);
      if (j > 0) {
        for (int s = 0; s < 4; ++s) {
          int aa = sample_alleles(cx, s, bu, bv);
          if (aa != 1 && aa != 2) continue;
          int h0 = aa & 1;
          for (int i = 0; i < j; ++i) {
            int p_prev = sample_alleles(
                ((calls.paths[0][i] - '0') | ((calls.paths[1][i] - '0') << 1) |
                 ((calls.paths[2][i] - '0') << 2) | ((calls.paths[3][i] - '0') << 3)),
                s, bu, bv);
            if (p_prev != 1 && p_prev != 2) continue;
            double pc = calls.cis[s * n_pairs + pair_idx(i, j)];
            double lo = std::log((pc + 1e-4) / (1.0 - pc + 1e-4));
            sc += ((p_prev & 1) == h0 ? 1.0 : -1.0) * lo;
          }
        }
      }
      if (sc > best_sc) { best_sc = sc; best_x = cx; }
    }
    calls.paths[0][j] = '0' + (best_x & 1);
    calls.paths[1][j] = '0' + ((best_x >> 1) & 1);
    calls.paths[2][j] = '0' + ((best_x >> 2) & 1);
    calls.paths[3][j] = '0' + ((best_x >> 3) & 1);
  }
  return calls;
}

}  // namespace spoa
