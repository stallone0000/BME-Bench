#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace spoa {

namespace {

inline double lse2(double a, double b) {
  if (a == -std::numeric_limits<double>::infinity()) return b;
  if (b == -std::numeric_limits<double>::infinity()) return a;
  double m = std::max(a, b);
  return m + std::log(std::exp(a - m) + std::exp(b - m));
}

double log_obs_tpl(const std::string& obs, const std::string& tpl, const Noise& noise) {
  std::string u;
  if (noise.anchor == 0) u = tpl;
  else if (noise.anchor > 0) u = tpl.substr(0, static_cast<size_t>(noise.anchor));
  else u = tpl.substr(tpl.size() - static_cast<size_t>(-noise.anchor), static_cast<size_t>(-noise.anchor));
  int L = static_cast<int>(u.size()), M = static_cast<int>(obs.size());
  double sub = noise.substitution, gap = noise.gap;
  double pm = 1.0 - sub, px = sub / 3.0;
  double ninf = -std::numeric_limits<double>::infinity();
  auto lsp = [&](int m, int mm) -> double {
    if ((mm > 0 && px <= 0) || (m > 0 && pm <= 0)) return ninf;
    return (m > 0 ? m * std::log(pm) : 0.0) + (mm > 0 ? mm * std::log(px) : 0.0);
  };
  if (M == L) {
    if (1.0 - gap <= 0) return ninf;
    int mm = 0;
    for (int i = 0; i < L; ++i) mm += (u[i] != obs[i]);
    double s = lsp(L - mm, mm);
    return s == ninf ? ninf : std::log(1.0 - gap) + s;
  } else if (M == L - 1 && gap > 0 && L > 0) {
    double acc = ninf;
    for (int d = 0; d < L; ++d) {
      int mm = 0;
      for (int i = 0; i < d; ++i) mm += (u[i] != obs[i]);
      for (int i = d + 1; i < L; ++i) mm += (u[i] != obs[i - 1]);
      acc = lse2(acc, lsp(L - 1 - mm, mm));
    }
    return acc == ninf ? ninf : std::log(gap * 0.5 / L) + acc;
  } else if (M == L + 1 && gap > 0) {
    double acc = ninf;
    for (int b = 0; b <= L; ++b) {
      int mm = 0;
      for (int i = 0; i < b; ++i) mm += (u[i] != obs[i]);
      for (int i = b; i < L; ++i) mm += (u[i] != obs[i + 1]);
      acc = lse2(acc, lsp(L - mm, mm));
    }
    return acc == ninf ? ninf : std::log(gap * 0.5 * 0.25 / (L + 1)) + acc;
  }
  return ninf;
}

}  // namespace

// Decoupled / static control: exact sequence Evidence, but per-site independent read-only
// calling ignoring Mendelian coupling, depth counts, phase scaffold Z, spanning reads, and mosaic cnLOH.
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
    double lp0 = log_obs_tpl(obs, t0, noise[r]);
    double lp1 = log_obs_tpl(obs, t1, noise[r]);
    double al = noise[r].alias, ninf = -std::numeric_limits<double>::infinity();
    double lk = (1.0 - al > 0) ? std::log(1.0 - al) : ninf;
    double lf = (al > 0) ? std::log(al) : ninf;
    double lw0 = lse2(lp0 == ninf || lk == ninf ? ninf : lp0 + lk,
                      lp1 == ninf || lf == ninf ? ninf : lp1 + lf);
    double lw1 = lse2(lp0 == ninf || lf == ninf ? ninf : lp0 + lf,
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
  int n = static_cast<int>(freq.size());
  const auto& panel = reads.front().panel;
  Calls c;
  c.paths.fill(std::string(n, '0'));
  c.genotype.assign(4 * n, {0.0, 0.0, 0.0});
  c.cis.assign(2 * n * (n - 1), 0.5);

  std::vector<std::array<std::vector<Pair>, 4>> obs(n);
  for (const auto& f : reads) {
    for (size_t j = 0; j < f.sites.size(); ++j)
      obs[f.sites[j]][f.sample].push_back(f.evidence[j]);
  }
  for (int i = 0; i < n; ++i) {
    double f = freq[i];
    double ret = panel[i].retention;
    double prior[3] = {(1 - f) * (1 - f), 2 * f * (1 - f), f * f};
    for (int s = 0; s < 4; ++s) {
      double lp[3] = {std::log(prior[0]), std::log(prior[1]), std::log(prior[2])};
      for (const auto& w : obs[i][s]) {
        lp[0] += std::log(std::max(1e-300, w[0]));
        lp[1] += std::log(std::max(1e-300, (w[0] + ret * w[1]) / (1.0 + ret)));
        lp[2] += std::log(std::max(1e-300, w[1]));
      }
      double mx = std::max({lp[0], lp[1], lp[2]});
      double e0 = std::exp(lp[0] - mx), e1 = std::exp(lp[1] - mx), e2 = std::exp(lp[2] - mx);
      double sum = e0 + e1 + e2;
      c.genotype[s * n + i] = {e0 / sum, e1 / sum, e2 / sum};
    }
    int g0 = static_cast<int>(std::max_element(c.genotype[i].begin(), c.genotype[i].end()) - c.genotype[i].begin());
    int g1 = static_cast<int>(std::max_element(c.genotype[n + i].begin(), c.genotype[n + i].end()) - c.genotype[n + i].begin());
    c.paths[0][i] = (g0 >= 1) ? '1' : '0';
    c.paths[1][i] = (g0 == 2) ? '1' : '0';
    c.paths[2][i] = (g1 >= 1) ? '1' : '0';
    c.paths[3][i] = (g1 == 2) ? '1' : '0';
  }
  return c;
}

}  // namespace spoa
