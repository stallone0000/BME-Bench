// Wrong Control 3: Decoupled / static / naive per-site per-sample caller
// Uses simple sequence matching + per-site total depth, ignoring retention, split, Z-HMM flips, and pedigree coupling.
#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace spoa {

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
    auto clip = [&](const std::string& t) {
      int a = noise[r].anchor;
      if (a == 0) return t;
      if (a > 0) return t.substr(0, std::min<int>(a, t.size()));
      int k = std::min<int>(-a, t.size());
      return t.substr(t.size() - k);
    };
    std::string r0 = clip(t0), r1 = clip(t1);
    auto ham = [&](const std::string& a, const std::string& b) {
      int d = std::abs(static_cast<int>(a.size()) - static_cast<int>(b.size()));
      int m = std::min(a.size(), b.size());
      for (int i = 0; i < m; ++i) if (a[i] != b[i]) ++d;
      return d;
    };
    double s0 = -2.5 * ham(obs, r0), s1 = -2.5 * ham(obs, r1);
    double mx = std::max(s0, s1);
    double p0 = std::exp(s0 - mx), p1 = std::exp(s1 - mx);
    double al = noise[r].alias;
    double w0 = (1.0 - al) * p0 + al * p1;
    double w1 = (1.0 - al) * p1 + al * p0;
    double sm = w0 + w1;
    if (sm > 0.0) out[r] = {w0 / sm, w1 / sm};
  }
  return out;
}

Calls Graph::Resolve(const std::vector<double>& freq, const std::vector<Fragment>& reads) {
  int n = static_cast<int>(freq.size());
  const auto& panel = reads.front().panel;
  Calls c;
  c.paths.fill(std::string(n, '0'));
  c.paternal = 0;
  c.maternal = 0;
  c.genotype.assign(4 * n, {0.25, 0.5, 0.25});
  c.cis.assign(2 * n * (n - 1), 0.5);

  // Per-sample, per-site decoupled genotyping (no retention, no Z coupling, no pedigree sharing)
  for (int s = 0; s < 4; ++s) {
    for (int i = 0; i < n; ++i) {
      double f = freq[i], q = 1.0 - f;
      double logp[3] = {std::log(q * q), std::log(2.0 * f * q), std::log(f * f)};
      const auto& d = panel[i].sample[s];
      int tot_cnt = d.count[0] + d.count[1];
      for (int g = 0; g < 3; ++g) {
        double mean_tot = 0.30 + d.exposure * (2.0 + panel[i].change * g);
        logp[g] += (tot_cnt > 0 ? tot_cnt * std::log(mean_tot) : 0.0) - mean_tot;
      }
      for (const auto& rd : reads) {
        if (rd.sample != s) continue;
        for (size_t t = 0; t < rd.sites.size(); ++t) {
          if (rd.sites[t] != i) continue;
          double e0 = rd.evidence[t][0], e1 = rd.evidence[t][1];
          logp[0] += std::log(e0 + 1e-12);
          logp[1] += std::log(0.5 * (e0 + e1) + 1e-12);
          logp[2] += std::log(e1 + 1e-12);
        }
      }
      double mx = std::max({logp[0], logp[1], logp[2]});
      double p0 = std::exp(logp[0] - mx), p1 = std::exp(logp[1] - mx), p2 = std::exp(logp[2] - mx);
      double sm = p0 + p1 + p2;
      c.genotype[s * n + i] = {p0 / sm, p1 / sm, p2 / sm};
    }
  }
  // Fill parental paths from parent 0 and parent 1 MAP genotypes (static unphased)
  for (int i = 0; i < n; ++i) {
    int g0 = std::max_element(c.genotype[i].begin(), c.genotype[i].end()) - c.genotype[i].begin();
    int g1 = std::max_element(c.genotype[n + i].begin(), c.genotype[n + i].end()) - c.genotype[n + i].begin();
    c.paths[0][i] = (g0 >= 1) ? '1' : '0';
    c.paths[1][i] = (g0 == 2) ? '1' : '0';
    c.paths[2][i] = (g1 >= 1) ? '1' : '0';
    c.paths[3][i] = (g1 == 2) ? '1' : '0';
  }
  return c;
}

}  // namespace spoa
