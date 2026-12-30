// Control 3: Decoupled per-individual genotyping + greedy phasing (ignores Mendelian coupling)
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace spoa {

namespace {

int edit_dist(const std::string& a, const std::string& b) {
  int n = a.size(), m = b.size();
  std::vector<int> prev(m + 1), cur(m + 1);
  for (int j = 0; j <= m; ++j) prev[j] = j;
  for (int i = 1; i <= n; ++i) {
    cur[0] = i;
    for (int j = 1; j <= m; ++j) {
      int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
      cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost});
    }
    prev.swap(cur);
  }
  return prev[m];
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
    auto clip = [&](const std::string& t) {
      if (noise[r].anchor == 0) return t;
      if (noise[r].anchor > 0) return t.substr(0, noise[r].anchor);
      return t.substr(t.size() + noise[r].anchor);
    };
    int d0 = edit_dist(clip(t0), obs);
    int d1 = edit_dist(clip(t1), obs);
    double p0 = std::exp(-2.0 * d0);
    double p1 = std::exp(-2.0 * d1);
    double s = p0 + p1;
    res[r] = {p0 / s, p1 / s};
  }
  return res;
}

Calls Graph::Resolve(const std::vector<double>& freq, const std::vector<Fragment>& reads) {
  int n = freq.size();
  Calls out;
  out.genotype.assign(4 * n, {0.25, 0.5, 0.25});
  int np = n * (n - 1) / 2;
  out.cis.assign(4 * np, 0.5);

  // Per-individual independent site posteriors (completely ignores Mendelian family constraints)
  std::vector<std::array<double, 3>> gpost(4 * n);
  for (int s = 0; s < 4; ++s) {
    for (int i = 0; i < n; ++i) {
      double f = freq[i];
      gpost[s * n + i] = {std::log((1 - f) * (1 - f)), std::log(2 * f * (1 - f)), std::log(f * f)};
    }
  }
  for (const auto& r : reads) {
    for (size_t h = 0; h < r.sites.size(); ++h) {
      int i = r.sites[h];
      auto w = r.evidence[h];
      auto& gp = gpost[r.sample * n + i];
      gp[0] += std::log(std::max(1e-12, w[0]));
      gp[1] += std::log(std::max(1e-12, 0.5 * (w[0] + w[1])));
      gp[2] += std::log(std::max(1e-12, w[1]));
    }
  }
  for (int idx = 0; idx < 4 * n; ++idx) {
    double m = std::max({gpost[idx][0], gpost[idx][1], gpost[idx][2]});
    double a = std::exp(gpost[idx][0] - m), b = std::exp(gpost[idx][1] - m),
           c = std::exp(gpost[idx][2] - m);
    double z = a + b + c;
    out.genotype[idx] = {a / z, b / z, c / z};
  }

  // Independent pairwise phase log-odds from direct molecules only
  auto pair_idx = [n](int i, int j) { return i * (2 * n - i - 1) / 2 + (j - i - 1); };
  std::vector<double> cis_lo(4 * np, 0.0);
  for (const auto& r : reads) {
    for (size_t a = 0; a < r.sites.size(); ++a) {
      for (size_t b = a + 1; b < r.sites.size(); ++b) {
        int i = r.sites[a], j = r.sites[b];
        auto wa = r.evidence[a], wb = r.evidence[b];
        double p_cis = (1 - r.split) * 0.5 * (wa[0] * wb[0] + wa[1] * wb[1]) +
                       r.split * 0.25 * (wa[0] + wa[1]) * (wb[0] + wb[1]);
        double p_trans = (1 - r.split) * 0.5 * (wa[0] * wb[1] + wa[1] * wb[0]) +
                         r.split * 0.25 * (wa[0] + wa[1]) * (wb[0] + wb[1]);
        cis_lo[r.sample * np + pair_idx(i, j)] +=
            std::log(std::max(1e-12, p_cis) / std::max(1e-12, p_trans));
      }
    }
  }
  for (int k = 0; k < 4 * np; ++k) {
    out.cis[k] = 1.0 / (1.0 + std::exp(-std::clamp(cis_lo[k], -30.0, 30.0)));
  }

  // Greedy parental calls from parents 0 and 1 alone
  out.paths.fill(std::string(n, '0'));
  for (int p = 0; p < 2; ++p) {
    int prev_het = -1;
    int prev_bit = 0;
    for (int i = 0; i < n; ++i) {
      const auto& gp = out.genotype[p * n + i];
      int g = 0;
      if (gp[1] > gp[g]) g = 1;
      if (gp[2] > gp[g]) g = 2;
      if (g == 0) {
        out.paths[2 * p][i] = '0';
        out.paths[2 * p + 1][i] = '0';
      } else if (g == 2) {
        out.paths[2 * p][i] = '1';
        out.paths[2 * p + 1][i] = '1';
      } else {
        int bit = prev_bit;
        if (prev_het >= 0 && cis_lo[p * np + pair_idx(prev_het, i)] < 0) bit = 1 - prev_bit;
        out.paths[2 * p][i] = bit ? '1' : '0';
        out.paths[2 * p + 1][i] = bit ? '0' : '1';
        prev_het = i;
        prev_bit = bit;
      }
    }
  }
  out.paternal = 0;
  out.maternal = 0;
  return out;
}

}  // namespace spoa
