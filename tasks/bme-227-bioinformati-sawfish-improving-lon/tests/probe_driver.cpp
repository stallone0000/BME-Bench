#include "spoa/alignment_engine.hpp"
#include "spoa/graph.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace spoa;

namespace {

int g_pass = 0;
int g_fail = 0;

void report(const std::string& name, bool ok, const std::string& detail) {
  if (ok) ++g_pass;
  else ++g_fail;
  std::cout << (ok ? "PASS" : "FAIL") << "\t" << name << "\t" << detail << "\n";
}

bool valid_pair(const Pair& p) {
  return std::isfinite(p[0]) && std::isfinite(p[1]) &&
         p[0] >= 0.0 && p[1] >= 0.0 &&
         std::abs((p[0] + p[1]) - 1.0) < 1e-7;
}

bool check_calls_invariants(const Calls& c, int n, std::string& err) {
  for (int h = 0; h < 4; ++h) {
    if (static_cast<int>(c.paths[h].size()) != n) { err = "path_len"; return false; }
    for (char ch : c.paths[h]) {
      if (ch != '0' && ch != '1') { err = "path_char"; return false; }
    }
  }
  if ((c.paternal != 0 && c.paternal != 1) || (c.maternal != 0 && c.maternal != 1)) {
    err = "uv_range"; return false;
  }
  if (static_cast<int>(c.genotype.size()) != 4 * n) { err = "geno_size"; return false; }
  for (int k = 0; k < 4 * n; ++k) {
    double s = 0.0;
    for (int d = 0; d < 3; ++d) {
      double v = c.genotype[k][d];
      if (!std::isfinite(v) || v < 0.0 || v > 1.0) { err = "geno_range"; return false; }
      s += v;
    }
    if (std::abs(s - 1.0) > 1e-6) { err = "geno_sum"; return false; }
  }
  if (static_cast<int>(c.cis.size()) != 2 * n * (n - 1)) { err = "cis_size"; return false; }
  for (double v : c.cis) {
    if (!std::isfinite(v) || v < 0.0 || v > 1.0) { err = "cis_range"; return false; }
  }
  for (int i = 0; i < n; ++i) {
    double sp = 0.0, sq = 0.0;
    for (int j = 0; j < 8; ++j) {
      if (!std::isfinite(c.mosaic[i][j])) { err = "mosaic_nonfinite"; return false; }
    }
    for (int j = 0; j < 4; ++j) {
      double pj = c.mosaic[i][j], qj = c.mosaic[i][4 + j];
      if (pj < 0.0 || pj > 1.0) { err = "P_range"; return false; }
      sp += pj;
      if (std::abs(qj) > pj + 1e-6) { err = "Q_gt_P"; return false; }
      sq += std::abs(qj);
      if (i > 0 && pj < c.mosaic[i - 1][j] - 1e-6) { err = "P_nonmonotone"; return false; }
    }
    if (sp > 1.0 + 1e-6) { err = "P_sum"; return false; }
    if (sq > c.genotype[2 * n + i][1] + 1e-6) { err = "Q_sum_gt_het"; return false; }
  }
  return true;
}

std::vector<Fragment> make_direct_resolve_input(Pair sup) {
  std::vector<Fragment> reads;
  for (int s = 0; s < 4; ++s) {
    for (int r = 0; r < 4; ++r) {
      Fragment f;
      f.sample = s;
      f.visit = 2;
      f.split = 0.0;
      f.sites = {0, 1, 2};
      f.evidence = {sup, sup, sup};
      f.tag = 0;
      f.tag_error = 0.5;
      reads.push_back(f);
    }
  }
  reads.front().panel.resize(3);
  for (int i = 0; i < 3; ++i) {
    auto& iv = reads.front().panel[i];
    iv.change = -1;
    iv.retention = 1.0;
    iv.leakage = 0.0;
    for (int s = 0; s < 4; ++s) {
      iv.sample[s].exposure = 0.0;
      iv.sample[s].flip = 0.0;
      iv.sample[s].count = {0, 0};
    }
    iv.earlier[0] = {0, 0};
    iv.earlier[1] = {0, 0};
  }
  return reads;
}

}  // namespace

int main() {
  // 1. Direct Resolve BEFORE any Graph::Evidence call (CONTRACT.md requirement)
  {
    std::vector<double> freq = {0.5, 0.5, 0.5};
    auto r_ref = make_direct_resolve_input({0.99, 0.01});
    Calls c0 = Graph::Resolve(freq, r_ref);
    std::string err;
    bool inv_ok = check_calls_invariants(c0, 3, err);
    double mean_g0 = 0.0;
    for (int k = 0; k < 12; ++k) mean_g0 += c0.genotype[k][0];
    mean_g0 /= 12.0;
    report("resolve_direct_before_evidence_ref", inv_ok && mean_g0 > 0.70,
           "mean_g0=" + std::to_string(mean_g0) + " inv=" + (inv_ok ? "ok" : err));

    auto r_alt = make_direct_resolve_input({0.01, 0.99});
    Calls c2 = Graph::Resolve(freq, r_alt);
    err.clear();
    bool inv2_ok = check_calls_invariants(c2, 3, err);
    double mean_g2 = 0.0;
    for (int k = 0; k < 12; ++k) mean_g2 += c2.genotype[k][2];
    mean_g2 /= 12.0;
    report("resolve_direct_alt_reversed", inv2_ok && mean_g2 > 0.70,
           "mean_g2=" + std::to_string(mean_g2) + " inv=" + (inv2_ok ? "ok" : err));

    // Repeat c0 to verify statelessness / exact determinism
    Calls c0_rep = Graph::Resolve(freq, r_ref);
    bool det_ok = (c0.paths == c0_rep.paths && c0.paternal == c0_rep.paternal &&
                   c0.maternal == c0_rep.maternal && c0.genotype == c0_rep.genotype &&
                   c0.cis == c0_rep.cis && c0.mosaic == c0_rep.mosaic);
    report("resolve_stateless_determinism", det_ok, det_ok ? "exact_match" : "mismatch");
  }

  auto aligner = AlignmentEngine::Create(AlignmentType::kNW, 1, -3, -2);

  // 2. Evidence empty noise
  {
    Graph g;
    g.AddAlignment({}, "ACGTACGT");
    g.AddAlignment(aligner->Align("ACGAACGT", g), "ACGAACGT");
    auto w = g.Evidence({});
    report("evidence_empty_noise", w.empty(), "size=" + std::to_string(w.size()));
  }

  // 3. Evidence 8bp 1-sub exact reads + alias inversion (0.02 and 0.98)
  {
    Graph g;
    std::string t0 = "ACGTACGT", t1 = "ACGAACGT";
    g.AddAlignment({}, t0);
    g.AddAlignment(aligner->Align(t1, g), t1);
    g.AddAlignment(aligner->Align(t0, g), t0);
    g.AddAlignment(aligner->Align(t1, g), t1);
    g.AddAlignment(aligner->Align(t0, g), t0);
    std::vector<Noise> ns = {
        {0.02, 0.02, 0.02, 0},
        {0.02, 0.02, 0.02, 0},
        {0.98, 0.02, 0.02, 0},
    };
    auto w = g.Evidence(ns);
    bool sz = (w.size() == 3) && valid_pair(w[0]) && valid_pair(w[1]) && valid_pair(w[2]);
    report("evidence_8bp_exact_ref", sz && w[0][0] > 0.70,
           "w0=" + (w.size() > 0 ? std::to_string(w[0][0]) : "none"));
    report("evidence_8bp_exact_alt", sz && w[1][1] > 0.70,
           "w1=" + (w.size() > 1 ? std::to_string(w[1][1]) : "none"));
    report("evidence_8bp_alias_inversion", sz && w[2][1] > 0.70,
           "w1_alias98=" + (w.size() > 2 ? std::to_string(w[2][1]) : "none"));
  }

  // 4. Evidence anchor clipping & single-base deletion (AAAACCCCGGGG vs TTTTCCCCGGGG)
  {
    Graph g;
    std::string t0 = "AAAACCCCGGGG", t1 = "TTTTCCCCGGGG";
    g.AddAlignment({}, t0);
    g.AddAlignment(aligner->Align(t1, g), t1);
    std::vector<std::string> obs = {"AAAAC", "TTTTC", "CCCCGGGG", "AAAC"};
    std::vector<Noise> ns = {
        {0.01, 0.01, 0.01, 5},
        {0.01, 0.01, 0.01, 5},
        {0.01, 0.01, 0.01, -8},
        {0.01, 0.01, 0.30, 5},
    };
    for (const auto& s : obs) g.AddAlignment(aligner->Align(s, g), s);
    auto w = g.Evidence(ns);
    bool sz = (w.size() == 4) && valid_pair(w[0]) && valid_pair(w[1]) &&
              valid_pair(w[2]) && valid_pair(w[3]);
    report("evidence_anchor_left5_ref", sz && w[0][0] > 0.80,
           "w0=" + (w.size() > 0 ? std::to_string(w[0][0]) : "none"));
    report("evidence_anchor_left5_alt", sz && w[1][1] > 0.80,
           "w1=" + (w.size() > 1 ? std::to_string(w[1][1]) : "none"));
    report("evidence_anchor_right8_shared", sz && std::abs(w[2][0] - 0.5) < 0.05,
           "w0=" + (w.size() > 2 ? std::to_string(w[2][0]) : "none"));
    report("evidence_anchor_left5_delA", sz && w[3][0] > 0.80,
           "w0=" + (w.size() > 3 ? std::to_string(w[3][0]) : "none"));

    // Repeat call on same graph to check determinism & statelessness
    auto w_rep = g.Evidence(ns);
    report("evidence_stateless_determinism", w == w_rep, w == w_rep ? "exact_match" : "mismatch");
  }

  return (g_fail == 0) ? 0 : 1;
}
