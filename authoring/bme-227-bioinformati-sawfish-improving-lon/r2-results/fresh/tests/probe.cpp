// Hidden Stage-1 / Stage-2 isolation and spoa::Graph unit probe
#include "spoa/graph.hpp"
#include "spoa/alignment_engine.hpp"
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using namespace spoa;

static bool check_pair(const Pair& p) {
  return std::isfinite(p[0]) && std::isfinite(p[1]) &&
         p[0] >= 0.0 && p[1] >= 0.0 &&
         std::fabs((p[0] + p[1]) - 1.0) < 1e-7;
}

static bool check_calls_invariants(const Calls& c, int n) {
  for (int i = 0; i < 4; ++i) {
    if (static_cast<int>(c.paths[i].size()) != n) return false;
    for (char ch : c.paths[i]) if (ch != '0' && ch != '1') return false;
  }
  if ((c.paternal != 0 && c.paternal != 1) || (c.maternal != 0 && c.maternal != 1)) return false;
  if (static_cast<int>(c.genotype.size()) != 4 * n) return false;
  for (const auto& g : c.genotype) {
    double s = 0.0;
    for (double x : g) {
      if (!std::isfinite(x) || x < 0.0 || x > 1.0) return false;
      s += x;
    }
    if (std::fabs(s - 1.0) > 1e-6) return false;
  }
  if (static_cast<int>(c.cis.size()) != 2 * n * (n - 1)) return false;
  for (double x : c.cis) {
    if (!std::isfinite(x) || x < 0.0 || x > 1.0) return false;
  }
  for(int i=0;i<n;i++){
    double total=0, used=0;
    for(int j=0;j<4;j++){
      double a=c.mosaic[i][j],d=c.mosaic[i][j+4];
      if(!std::isfinite(a)||!std::isfinite(d)||a<0||a>1||
         std::abs(d)>a+1e-6||(i&&a+1e-6<c.mosaic[i-1][j])) return false;
      total+=a;
      used+=std::abs(d);
    }
    if(total>1+1e-6 || used>c.genotype[2*n+i][1]+1e-6) return false;
  }
  return true;
}

int main() {
  auto aligner = AlignmentEngine::Create(AlignmentType::kNW, 1, -3, -2);
  int failures = 0;

  // Test 1: Direct Graph::Resolve isolation BEFORE any Graph::Evidence call!
  {
    auto make_reads = [](double w0, double w1) {
      int n = 3;
      std::vector<Fragment> reads;
      for (int s = 0; s < 4; ++s) {
        for (int rep = 0; rep < 4; ++rep) {
          Fragment f;
          f.sample = s;
          f.split = 0.0;
          f.tag = 0;
          f.tag_error = 0.5;
          f.sites = {0, 1, 2};
          f.evidence = {{w0, w1}, {w0, w1}, {w0, w1}};
          reads.push_back(std::move(f));
        }
      }
      reads.front().panel.resize(n);
      for (int i = 0; i < n; ++i) {
        auto& iv = reads.front().panel[i];
        iv.change = -1;
        iv.retention = 1.0;
        iv.leakage = 0.0;
        for (int s = 0; s < 4; ++s) {
          iv.sample[s].exposure = 0.0;
          iv.sample[s].flip = 0.0;
          iv.sample[s].count = {0, 0};
        }
      }
      return reads;
    };

    std::vector<double> freq = {0.5, 0.5, 0.5};
    auto r_ref = make_reads(0.99, 0.01);
    auto r_alt = make_reads(0.01, 0.99);
    auto c_ref = Graph::Resolve(freq, r_ref);
    auto c_alt = Graph::Resolve(freq, r_alt);

    bool ok_inv = check_calls_invariants(c_ref, 3) && check_calls_invariants(c_alt, 3);
    double mean_g0 = 0.0, mean_g2 = 0.0;
    if (ok_inv) {
      for (const auto& g : c_ref.genotype) mean_g0 += g[0];
      for (const auto& g : c_alt.genotype) mean_g2 += g[2];
      mean_g0 /= c_ref.genotype.size();
      mean_g2 /= c_alt.genotype.size();
    }
    bool pass = ok_inv && (mean_g0 > 0.70) && (mean_g2 > 0.70);
    std::cout << "resolve_direct_isolation " << (pass ? "PASS" : "FAIL")
              << " inv=" << ok_inv << " mean_g0=" << mean_g0 << " mean_g2=" << mean_g2 << "\n";
    if (!pass) ++failures;
  }

  // Test 2: Empty noise vector
  {
    Graph g;
    g.AddAlignment({}, "ACGTACGT");
    g.AddAlignment(aligner->Align("ACGTTCGT", g), "ACGTTCGT");
    auto w = g.Evidence({});
    bool pass = w.empty();
    std::cout << "evidence_empty " << (pass ? "PASS" : "FAIL") << " size=" << w.size() << "\n";
    if (!pass) ++failures;
  }

  // Test 3: SNP + alias inversion sensitivity
  {
    Graph g;
    std::string t0 = "ACGTACGT", t1 = "ACGTTCGT";
    g.AddAlignment({}, t0);
    g.AddAlignment(aligner->Align(t1, g), t1);
    std::vector<std::string> obs = {"ACGTACGT", "ACGTTCGT", "ACGTACGT"};
    std::vector<Noise> nzs = {
        {0.02, 0.02, 0.02, 0},
        {0.02, 0.02, 0.02, 0},
        {0.98, 0.02, 0.02, 0}
    };
    for (const auto& s : obs) g.AddAlignment(aligner->Align(s, g), s);
    auto w = g.Evidence(nzs);
    bool pass = (w.size() == 3) && check_pair(w[0]) && check_pair(w[1]) && check_pair(w[2]) &&
                (w[0][0] > 0.70) && (w[1][1] > 0.70) && (w[2][1] > 0.70);
    std::cout << "evidence_snp_alias " << (pass ? "PASS" : "FAIL");
    if (w.size() == 3)
      std::cout << " w0=" << w[0][0] << " w1=" << w[1][1] << " w2_inv=" << w[2][1];
    std::cout << "\n";
    if (!pass) ++failures;
  }

  // Test 4: Positive/negative anchor + 1-bp deletion sensitivity
  {
    Graph g;
    std::string t0 = "AAAACCCCGGGG", t1 = "TTTTCCCCGGGG";
    g.AddAlignment({}, t0);
    g.AddAlignment(aligner->Align(t1, g), t1);
    std::vector<std::string> obs = {"AAAAC", "TTTTC", "CCCCGGGG", "AAAC"};
    std::vector<Noise> nzs = {
        {0.01, 0.01, 0.01, 5},
        {0.01, 0.01, 0.01, 5},
        {0.01, 0.01, 0.01, -8},
        {0.01, 0.01, 0.30, 5}
    };
    for (const auto& s : obs) g.AddAlignment(aligner->Align(s, g), s);
    auto w = g.Evidence(nzs);
    bool pass = (w.size() == 4) &&
                check_pair(w[0]) && check_pair(w[1]) && check_pair(w[2]) && check_pair(w[3]) &&
                (w[0][0] > 0.80) && (w[1][1] > 0.80) &&
                (std::fabs(w[2][0] - 0.5) < 0.05) && (w[3][0] > 0.80);
    std::cout << "evidence_anchor_indel " << (pass ? "PASS" : "FAIL");
    if (w.size() == 4)
      std::cout << " w0=" << w[0][0] << " w1=" << w[1][1]
                << " w2=" << w[2][0] << " w3_del=" << w[3][0];
    std::cout << "\n";
    if (!pass) ++failures;
  }

  return failures == 0 ? 0 : 1;
}
