#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr double kRho[2][3] = {
    {0.68, 0.88, 0.97},
    {0.03, 0.29, 0.92},
};

constexpr char kDNA[4] = {'A', 'C', 'G', 'T'};

// Ceilings directly from CONTRACT.md
constexpr double kLimits[5][6] = {
    {0.103828, 0.147513, 0.059786, 0.034481, 0.217329, 0.008674},  // Pooled
    {0.121259, 0.171431, 0.068809, 0.036975, 0.298768, 0.010501},  // Group 1
    {0.087693, 0.126156, 0.051844, 0.033427, 0.179724, 0.007488},  // Group 2
    {0.107528, 0.153754, 0.058507, 0.025336, 0.128769, 0.007049},  // Group 3
    {0.106550, 0.149677, 0.064433, 0.044741, 0.278224, 0.010304},  // Group 4
};

struct RegimeSpec {
  int group_id;
  int n_min, n_max;
  int m_min, m_max;
  double f_min, f_max;
  double exp_min, exp_max;
  double exp_c2_mult;
  double flip_min, flip_max;
  double leak_min, leak_max;
  double ret_del_min, ret_del_max;
  double ret_dup_min, ret_dup_max;
  double split_min, split_max;
  double tag_err_min, tag_err_max;
  double alias_min, alias_max;
  double sub_min, sub_max;
  double gap_min, gap_max;
  double p_k1, p_k2;
  double p_span2_given_k2;
  double p_anchor_clip;
  double p_c2_mol;
  double c2_visit_w[3];
  int tpl_len_min, tpl_len_max;
};

struct TruthBlock {
  int group;
  int n;
  std::array<std::string, 4> founder;  // A, B, C, D
  int u, v;
  bool has_clone;
  int K, R, T;
};

inline double u_real(std::mt19937_64& rng, double lo, double hi) {
  if (hi <= lo) return lo;
  return std::uniform_real_distribution<double>(lo, hi)(rng);
}

inline int u_int(std::mt19937_64& rng, int lo, int hi) {
  if (hi <= lo) return lo;
  return std::uniform_int_distribution<int>(lo, hi)(rng);
}

std::pair<std::string, std::string> make_templates(std::mt19937_64& rng, int len_min, int len_max) {
  int L0 = u_int(rng, len_min, len_max);
  std::string t0(L0, 'A');
  for (int i = 0; i < L0; ++i) t0[i] = kDNA[u_int(rng, 0, 3)];
  std::string t1 = t0;
  int kind = u_int(rng, 0, 2);
  if (kind == 0) {
    int n_edits = u_int(rng, 1, std::min(3, L0));
    for (int e = 0; e < n_edits; ++e) {
      int pos = u_int(rng, 0, L0 - 1);
      int cur = static_cast<int>(std::string("ACGT").find(t1[pos]));
      t1[pos] = kDNA[(cur + 1 + u_int(rng, 0, 2)) % 4];
    }
  } else if (kind == 1 && L0 >= 5) {
    int del_len = u_int(rng, 1, std::min(2, L0 - 4));
    int pos = u_int(rng, 1, L0 - del_len - 1);
    t1.erase(pos, del_len);
  } else if (L0 <= 125) {
    int ins_len = u_int(rng, 1, std::min(2, 128 - L0));
    int pos = u_int(rng, 1, L0 - 1);
    std::string ins(ins_len, 'A');
    for (int i = 0; i < ins_len; ++i) ins[i] = kDNA[u_int(rng, 0, 3)];
    t1.insert(pos, ins);
  }
  if (t1 == t0) {
    int cur = static_cast<int>(std::string("ACGT").find(t1[0]));
    t1[0] = kDNA[(cur + 1) % 4];
  }
  return {t0, t1};
}

void generate_block(std::mt19937_64& rng, const RegimeSpec& spec,
                    std::ostream* out, TruthBlock& tr,
                    int force_change = 0, int force_visit_c2 = -1,
                    int force_anchor_mode = -1) {
  int n = u_int(rng, spec.n_min, spec.n_max);
  int m = u_int(rng, spec.m_min, spec.m_max);

  tr.group = spec.group_id;
  tr.n = n;
  std::vector<double> freq(n);
  std::vector<std::array<std::string, 2>> tpls(n);
  std::vector<int> change(n);
  std::vector<double> retention(n), leakage(n);
  std::vector<std::array<double, 4>> exposure(n), flip(n);

  for (int i = 0; i < n; ++i) {
    freq[i] = u_real(rng, spec.f_min, spec.f_max);
    auto [t0, t1] = make_templates(rng, spec.tpl_len_min, spec.tpl_len_max);
    tpls[i] = {t0, t1};
    change[i] = (force_change != 0) ? force_change : (u_int(rng, 0, 1) == 0 ? -1 : 1);
    retention[i] = (change[i] == -1)
        ? u_real(rng, spec.ret_del_min, spec.ret_del_max)
        : u_real(rng, spec.ret_dup_min, spec.ret_dup_max);
    leakage[i] = u_real(rng, spec.leak_min, spec.leak_max);
    for (int s = 0; s < 4; ++s) {
      double e = u_real(rng, spec.exp_min, spec.exp_max);
      if (s == 2) e = std::min(8.0, e * spec.exp_c2_mult);
      exposure[i][s] = e;
      flip[i][s] = (i == 0) ? 0.0 : u_real(rng, spec.flip_min, spec.flip_max);
    }
  }

  for (int h = 0; h < 4; ++h) tr.founder[h].assign(n, '0');
  for (int i = 0; i < n; ++i) {
    std::bernoulli_distribution bd(freq[i]);
    for (int h = 0; h < 4; ++h) tr.founder[h][i] = bd(rng) ? '1' : '0';
  }
  tr.u = u_int(rng, 0, 1);
  tr.v = u_int(rng, 0, 1);

  auto get_X = [&](int s, int h, int i) -> int {
    int f_idx = 0;
    if (s == 0) f_idx = h;
    else if (s == 1) f_idx = 2 + h;
    else if (s == 2) f_idx = (h == 0) ? 0 : 2;
    else f_idx = (h == 0) ? (tr.u ? 1 : 0) : (tr.v ? 3 : 2);
    return tr.founder[f_idx][i] - '0';
  };

  tr.has_clone = (u_real(rng, 0.0, 1.0) >= 0.20);
  if (tr.has_clone) {
    tr.K = u_int(rng, 0, n - 1);
    tr.R = u_int(rng, 0, 1);
    tr.T = u_int(rng, 0, 1);
  } else {
    tr.K = n;
    tr.R = 0;
    tr.T = 0;
  }

  std::vector<std::array<int, 4>> Z(n);
  for (int s = 0; s < 4; ++s) {
    Z[0][s] = u_int(rng, 0, 1);
    for (int i = 1; i < n; ++i) {
      int sw = std::bernoulli_distribution(flip[i][s])(rng) ? 1 : 0;
      Z[i][s] = Z[i - 1][s] ^ sw;
    }
  }

  if (out) {
    *out << n << ' ' << m << '\n';
    *out << std::setprecision(6) << std::fixed;
  }

  for (int i = 0; i < n; ++i) {
    auto draw_pair = [&](int s, int v) -> std::pair<int, int> {
      double c0 = 1.0 + change[i] * get_X(s, 0, i);
      double c1 = 1.0 + change[i] * get_X(s, 1, i);
      double m0 = 1.0, m1 = 1.0;
      if (s == 2 && tr.has_clone && i >= tr.K) {
        double rho = kRho[tr.T][v];
        if (tr.R == 0) { m0 = 1.0 + rho; m1 = 1.0 - rho; }
        else           { m0 = 1.0 - rho; m1 = 1.0 + rho; }
      }
      double D0 = m0 * c0, D1 = m1 * c1;
      double h0 = (Z[i][s] == 0) ? D0 : D1;
      double h1 = (Z[i][s] == 0) ? D1 : D0;
      double lam0 = 0.15 + exposure[i][s] * ((1.0 - leakage[i]) * h0 + leakage[i] * h1);
      double lam1 = 0.15 + exposure[i][s] * ((1.0 - leakage[i]) * h1 + leakage[i] * h0);
      return {std::poisson_distribution<int>(lam0)(rng),
              std::poisson_distribution<int>(lam1)(rng)};
    };
    if (out) {
      *out << freq[i] << ' ' << tpls[i][0] << ' ' << tpls[i][1] << ' '
           << change[i] << ' ' << retention[i] << ' ' << leakage[i];
    }
    for (int s = 0; s < 4; ++s) {
      auto [cnt0, cnt1] = draw_pair(s, 2);
      if (out) *out << ' ' << exposure[i][s] << ' ' << flip[i][s] << ' ' << cnt0 << ' ' << cnt1;
    }
    auto [e0, e1] = draw_pair(2, 0);
    auto [m0, m1] = draw_pair(2, 1);
    if (out) *out << ' ' << e0 << ' ' << e1 << ' ' << m0 << ' ' << m1 << '\n';
  }

  double c2_wsum = spec.c2_visit_w[0] + spec.c2_visit_w[1] + spec.c2_visit_w[2];
  for (int r = 0; r < m; ++r) {
    int s;
    if (u_real(rng, 0.0, 1.0) < spec.p_c2_mol) s = 2;
    else { int o = u_int(rng, 0, 2); s = (o < 2) ? o : 3; }
    int v = 2;
    if (s == 2) {
      if (force_visit_c2 >= 0) v = force_visit_c2;
      else {
        double rv = u_real(rng, 0.0, c2_wsum);
        if (rv < spec.c2_visit_w[0]) v = 0;
        else if (rv < spec.c2_visit_w[0] + spec.c2_visit_w[1]) v = 1;
        else v = 2;
      }
    }
    double split = u_real(rng, spec.split_min, spec.split_max);
    double tag_err = u_real(rng, spec.tag_err_min, spec.tag_err_max);

    double rk = u_real(rng, 0.0, 1.0);
    int k = (rk < spec.p_k1) ? 1 : ((rk < spec.p_k1 + spec.p_k2) ? 2 : 3);
    std::vector<int> sites;
    if (k == 1) {
      sites = {u_int(rng, 0, n - 1)};
    } else if (k == 2) {
      bool span2 = (n >= 3) && (u_real(rng, 0.0, 1.0) < spec.p_span2_given_k2);
      if (span2) {
        int i0 = u_int(rng, 0, n - 3);
        sites = {i0, i0 + 2};
      } else {
        int i0 = u_int(rng, 0, n - 2);
        sites = {i0, i0 + 1};
      }
    } else {
      int i0 = u_int(rng, 0, n - 3);
      sites = {i0, i0 + 1, i0 + 2};
    }

    auto draw_source = [&](const std::vector<int>& qsites) -> std::pair<int, int> {
      double pi[2] = {1.0, 0.0};
      if (s == 2 && tr.has_clone) {
        double rho = kRho[tr.T][v];
        pi[0] = 1.0 - rho;
        pi[1] = rho;
      }
      double w[4], wsum = 0.0;
      for (int src = 0; src < 4; ++src) {
        int c = src >> 1, a = src & 1;
        double ww = pi[c];
        if (ww > 0.0) {
          for (int si : qsites) {
            int h = (c == 1 && tr.has_clone && si >= tr.K) ? tr.R : a;
            if (get_X(s, h, si) == 1) ww *= retention[si];
          }
        }
        w[src] = ww;
        wsum += ww;
      }
      double rr = u_real(rng, 0.0, wsum);
      int pick = 0;
      double acc = w[0];
      while (pick < 3 && rr > acc) { ++pick; acc += w[pick]; }
      return {pick >> 1, pick & 1};
    };

    bool is_split = std::bernoulli_distribution(split)(rng);
    std::vector<std::pair<int, int>> srcs(k);
    if (is_split) {
      for (int j = 0; j < k; ++j) srcs[j] = draw_source({sites[j]});
    } else {
      auto sc = draw_source(sites);
      for (int j = 0; j < k; ++j) srcs[j] = sc;
    }

    int last_s = sites[k - 1];
    int last_h = (srcs[k - 1].first == 1 && tr.has_clone && last_s >= tr.K)
                 ? tr.R : srcs[k - 1].second;
    int e_bit = std::bernoulli_distribution(tag_err)(rng) ? 1 : 0;
    int tag = last_h ^ Z[last_s][s] ^ e_bit;

    if (out) *out << s << ' ' << v << ' ' << split << ' ' << tag << ' ' << tag_err << ' ' << k;
    for (int j = 0; j < k; ++j) {
      int si = sites[j];
      double alias = u_real(rng, spec.alias_min, spec.alias_max);
      double sub = u_real(rng, spec.sub_min, spec.sub_max);
      double gap = u_real(rng, spec.gap_min, spec.gap_max);
      int minL = static_cast<int>(std::min(tpls[si][0].size(), tpls[si][1].size()));
      int anchor = 0;
      if (force_anchor_mode == 1 && minL >= 2) anchor = 2;
      else if (force_anchor_mode == 2 && minL >= 2) anchor = -2;
      else if (force_anchor_mode == 3 && minL >= 3) anchor = minL - 1;
      else if (force_anchor_mode == 4 && minL >= 3) anchor = -(minL - 1);
      else if (minL >= 4 && u_real(rng, 0.0, 1.0) < spec.p_anchor_clip) {
        int mag = u_int(rng, 2, minL - 1);
        anchor = (u_int(rng, 0, 1) == 0) ? mag : -mag;
      }

      int h = (srcs[j].first == 1 && tr.has_clone && si >= tr.K) ? tr.R : srcs[j].second;
      int true_b = get_X(s, h, si);
      int rec_b = true_b ^ (std::bernoulli_distribution(alias)(rng) ? 1 : 0);
      std::string seq = tpls[si][rec_b];
      if (anchor > 0) seq = seq.substr(0, anchor);
      else if (anchor < 0) seq = seq.substr(seq.size() - (-anchor), -anchor);

      if (std::bernoulli_distribution(gap)(rng)) {
        if (u_int(rng, 0, 1) == 0) {
          int dpos = u_int(rng, 0, static_cast<int>(seq.size()) - 1);
          seq.erase(dpos, 1);
        } else {
          int ipos = u_int(rng, 0, static_cast<int>(seq.size()));
          char ch = kDNA[u_int(rng, 0, 3)];
          seq.insert(ipos, 1, ch);
        }
      }
      for (char& ch : seq) {
        if (std::bernoulli_distribution(sub)(rng)) {
          int cur = static_cast<int>(std::string("ACGT").find(ch));
          ch = kDNA[(cur + 1 + u_int(rng, 0, 2)) % 4];
        }
      }
      if (out) *out << ' ' << si << ' ' << alias << ' ' << sub << ' ' << gap << ' ' << anchor << ' ' << seq;
    }
    if (out) *out << '\n';
  }
}

std::vector<RegimeSpec> get_scored_specs() {
  return {
    // Group 1: Strong retention bias + low-moderate depth + moderate reads & intact spanning molecules
    {1, 4, 7, 40, 54, 0.28, 0.72,
     0.65, 1.50, 1.32,
     0.020, 0.088,
     0.09, 0.23,
     0.10, 0.55,
     1.15, 1.85,
     0.020, 0.095,
     0.022, 0.100,
     0.030, 0.110,
     0.01, 0.04,
     0.04, 0.16,
     0.21, 0.46, 0.26, 0.22,
     0.32, {1.0, 1.0, 1.2}, 8, 22},

    // Group 2: Strong reads + balanced depth + moderate phasing/tag noise
    {2, 4, 7, 44, 59, 0.28, 0.72,
     1.10, 2.35, 1.72,
     0.044, 0.160,
     0.045, 0.150,
     0.18, 0.70,
     1.05, 1.65,
     0.040, 0.145,
     0.040, 0.138,
     0.025, 0.092,
     0.01, 0.04,
     0.04, 0.16,
     0.24, 0.46, 0.26, 0.24,
     0.34, {1.0, 1.0, 1.2}, 8, 22},

    // Group 3: Strong serial depth + locked phase scaffold + high-alias/sparser molecules
    {3, 4, 7, 37, 50, 0.28, 0.72,
     1.40, 2.85, 1.72,
     0.006, 0.038,
     0.015, 0.068,
     0.12, 0.55,
     1.10, 1.80,
     0.012, 0.080,
     0.012, 0.070,
     0.072, 0.185,
     0.01, 0.05,
     0.05, 0.18,
     0.20, 0.46, 0.26, 0.26,
     0.35, {1.1, 1.1, 1.0}, 8, 22},

    // Group 4: High split chimerism + high flip + noisy tags + anchor clipping + moderate reads/depth
    {4, 4, 7, 53, 70, 0.28, 0.72,
     0.88, 1.98, 1.22,
     0.072, 0.220,
     0.065, 0.185,
     0.15, 0.65,
     1.08, 1.72,
     0.070, 0.210,
     0.050, 0.180,
     0.030, 0.100,
     0.01, 0.04,
     0.04, 0.16,
     0.25, 0.46, 0.26, 0.36,
     0.32, {1.0, 1.0, 1.2}, 8, 22},
  };
}

void generate_24_boundary(std::ostream* out, std::vector<TruthBlock>& truths) {
  std::mt19937_64 rng(0xB00DA272026ULL);
  RegimeSpec base{0, 6, 6, 20, 20, 0.3, 0.7, 1.5, 2.5, 1.0,
                  0.05, 0.15, 0.05, 0.15, 0.4, 0.8, 1.1, 1.5,
                  0.05, 0.15, 0.05, 0.15, 0.05, 0.10, 0.02, 0.05, 0.05, 0.15,
                  0.3, 0.4, 0.3, 0.2, 0.3, {1.0, 1.0, 1.0}, 10, 20};

  for (int idx = 0; idx < 24; ++idx) {
    RegimeSpec sp = base;
    int f_chg = 0, f_vis = -1, f_anc = -1;
    switch (idx) {
      case 0: sp.n_min = sp.n_max = 3; sp.m_min = sp.m_max = 1; break;                   // min n=3, m=1
      case 1: sp.n_min = sp.n_max = 16; sp.m_min = sp.m_max = 240; break;               // max n=16, m=240
      case 2: sp.n_min = sp.n_max = 4; sp.tpl_len_min = sp.tpl_len_max = 4; break;      // min template len 4
      case 3: sp.n_min = sp.n_max = 4; sp.tpl_len_min = sp.tpl_len_max = 126; break;    // max template len ~128
      case 4: sp.exp_min = sp.exp_max = 0.0; break;                                     // zero exposure
      case 5: sp.exp_min = sp.exp_max = 8.0; break;                                     // max exposure 8
      case 6: sp.leak_min = sp.leak_max = 0.0; break;                                   // zero leakage
      case 7: sp.leak_min = sp.leak_max = 0.5; break;                                   // max leakage 0.5
      case 8: sp.flip_min = sp.flip_max = 0.0; break;                                   // zero flip
      case 9: sp.flip_min = sp.flip_max = 0.5; break;                                   // max flip 0.5
      case 10: sp.ret_del_min = sp.ret_del_max = 0.03; sp.ret_dup_min = sp.ret_dup_max = 0.03; break; // min retention 0.03
      case 11: sp.ret_del_min = sp.ret_del_max = 2.0; sp.ret_dup_min = sp.ret_dup_max = 2.0; break;   // max retention 2.0
      case 12: sp.split_min = sp.split_max = 0.0; break;                                // split = 0
      case 13: sp.split_min = sp.split_max = 1.0; break;                                // split = 1
      case 14: sp.tag_err_min = sp.tag_err_max = 0.0; break;                            // tag_error = 0
      case 15: sp.tag_err_min = sp.tag_err_max = 0.5; break;                            // tag_error = 0.5
      case 16: sp.alias_min = sp.alias_max = 0.0; sp.sub_min = sp.sub_max = 0.0; sp.gap_min = sp.gap_max = 0.0; break; // noiseless reads
      case 17: sp.alias_min = sp.alias_max = 0.98; break;                               // extreme alias inversion
      case 18: sp.gap_min = sp.gap_max = 1.0; sp.sub_min = sp.sub_max = 0.25; break;    // 100% indel reads
      case 19: sp.f_min = sp.f_max = 0.01; f_chg = -1; break;                           // rare allele all-DEL
      case 20: sp.f_min = sp.f_max = 0.99; f_chg = 1; break;                            // common allele all-DUP
      case 21: f_vis = 0; sp.p_c2_mol = 0.9; f_anc = 1; break;                          // visit 0 + anchor +2
      case 22: f_vis = 1; sp.p_c2_mol = 0.9; f_anc = 2; break;                          // visit 1 + anchor -2
      case 23: sp.n_min = sp.n_max = 12; sp.m_min = sp.m_max = 120; sp.p_k1 = 0.0; sp.p_k2 = 0.5; sp.p_span2_given_k2 = 1.0; f_anc = 4; break; // all span-2 & span-3 + max neg anchor
    }
    TruthBlock tr;
    generate_block(rng, sp, out, tr, f_chg, f_vis, f_anc);
    truths.push_back(tr);
  }
}

struct Metrics {
  double gerr_num = 0, gerr_den = 0;
  double gbrier_num = 0, gbrier_den = 0;
  double path_num = 0, path_den = 0;
  double cis_num = 0, cis_den = 0;
  double tract_num = 0, tract_den = 0;
  double shift_num = 0, shift_den = 0;
  int invariant_fails = 0;
  std::string first_fail_reason;
};

void record_inv_fail(Metrics& m, int block_idx, const std::string& reason) {
  ++m.invariant_fails;
  if (m.first_fail_reason.empty()) {
    m.first_fail_reason = "block=" + std::to_string(block_idx) + ":" + reason;
  }
}

bool parse_and_score_line(int block_idx, const TruthBlock& tr, const std::string& line,
                          Metrics& m, bool compute_losses) {
  std::istringstream iss(line);
  std::array<std::string, 4> p;
  int u = -1, v = -1;
  if (!(iss >> p[0] >> p[1] >> p[2] >> p[3] >> u >> v)) {
    record_inv_fail(m, block_idx, "header_parse");
    return false;
  }
  const int n = tr.n;
  for (int h = 0; h < 4; ++h) {
    if (static_cast<int>(p[h].size()) != n) {
      record_inv_fail(m, block_idx, "path_len");
      return false;
    }
    for (char ch : p[h]) {
      if (ch != '0' && ch != '1') {
        record_inv_fail(m, block_idx, "path_char");
        return false;
      }
    }
  }
  if ((u != 0 && u != 1) || (v != 0 && v != 1)) {
    record_inv_fail(m, block_idx, "uv_range");
    return false;
  }

  std::vector<std::array<double, 3>> geno(4 * n);
  for (int k = 0; k < 4 * n; ++k) {
    double s = 0.0;
    for (int d = 0; d < 3; ++d) {
      if (!(iss >> geno[k][d])) {
        record_inv_fail(m, block_idx, "geno_parse");
        return false;
      }
      if (!std::isfinite(geno[k][d]) || geno[k][d] < 0.0 || geno[k][d] > 1.0) {
        record_inv_fail(m, block_idx, "geno_range");
        return false;
      }
      s += geno[k][d];
    }
    if (std::abs(s - 1.0) > 1e-6) {
      record_inv_fail(m, block_idx, "geno_sum");
      return false;
    }
  }

  const int np = n * (n - 1) / 2;
  std::vector<double> cis(4 * np);
  for (int k = 0; k < 4 * np; ++k) {
    if (!(iss >> cis[k])) {
      record_inv_fail(m, block_idx, "cis_parse");
      return false;
    }
    if (!std::isfinite(cis[k]) || cis[k] < 0.0 || cis[k] > 1.0) {
      record_inv_fail(m, block_idx, "cis_range");
      return false;
    }
  }

  std::vector<std::array<double, 8>> mos(n);
  for (int i = 0; i < n; ++i) {
    double sp = 0.0, sq = 0.0;
    for (int j = 0; j < 8; ++j) {
      if (!(iss >> mos[i][j]) || !std::isfinite(mos[i][j])) {
        record_inv_fail(m, block_idx, "mosaic_parse");
        return false;
      }
    }
    for (int j = 0; j < 4; ++j) {
      if (mos[i][j] < 0.0 || mos[i][j] > 1.0) {
        record_inv_fail(m, block_idx, "P_range");
        return false;
      }
      sp += mos[i][j];
      if (std::abs(mos[i][4 + j]) > mos[i][j] + 1e-6) {
        record_inv_fail(m, block_idx, "Q_gt_P");
        return false;
      }
      sq += std::abs(mos[i][4 + j]);
      if (i > 0 && mos[i][j] < mos[i - 1][j] - 1e-6) {
        record_inv_fail(m, block_idx, "P_nonmonotone");
        return false;
      }
    }
    if (sp > 1.0 + 1e-6) {
      record_inv_fail(m, block_idx, "P_sum");
      return false;
    }
    if (sq > geno[2 * n + i][1] + 1e-6) {
      record_inv_fail(m, block_idx, "Q_sum_gt_het");
      return false;
    }
  }

  std::string extra;
  if (iss >> extra) {
    record_inv_fail(m, block_idx, "extra_tokens");
    return false;
  }

  if (!compute_losses) return true;

  auto ind_paths = [&](const std::array<std::string, 4>& F, int uu, int vv, int s)
      -> std::pair<std::string, std::string> {
    if (s == 0) return {F[0], F[1]};
    if (s == 1) return {F[2], F[3]};
    if (s == 2) return {F[0], F[2]};
    return {uu ? F[1] : F[0], vv ? F[3] : F[2]};
  };

  for (int s = 0; s < 4; ++s) {
    auto [tx, ty] = ind_paths(tr.founder, tr.u, tr.v, s);
    auto [cx, cy] = ind_paths(p, u, v, s);
    int hd = 0, hs = 0;
    for (int i = 0; i < n; ++i) {
      int tg = (tx[i] - '0') + (ty[i] - '0');
      int cg = (cx[i] - '0') + (cy[i] - '0');
      m.gerr_num += (cg != tg);
      m.gerr_den += 1.0;
      for (int d = 0; d < 3; ++d) {
        double diff = geno[s * n + i][d] - (tg == d ? 1.0 : 0.0);
        m.gbrier_num += diff * diff;
      }
      m.gbrier_den += 1.0;
      hd += (tx[i] != cx[i]) + (ty[i] != cy[i]);
      hs += (tx[i] != cy[i]) + (ty[i] != cx[i]);
    }
    m.path_num += std::min(hd, hs);
    m.path_den += 2.0 * n;

    int pidx = 0;
    for (int i = 0; i < n; ++i) {
      for (int j = i + 1; j < n; ++j, ++pidx) {
        if (tx[i] != ty[i] && tx[j] != ty[j]) {
          double target = (tx[i] == tx[j]) ? 1.0 : 0.0;
          double diff = cis[s * np + pidx] - target;
          m.cis_num += diff * diff;
          m.cis_den += 1.0;
        }
      }
    }
  }

  for (int i = 0; i < n; ++i) {
    double sp = mos[i][0] + mos[i][1] + mos[i][2] + mos[i][3];
    double pred[5] = {mos[i][0], mos[i][1], mos[i][2], mos[i][3], 1.0 - sp};
    int act = (tr.has_clone && i >= tr.K) ? (2 * tr.T + tr.R) : 4;
    for (int c = 0; c < 5; ++c) {
      double diff = pred[c] - (c == act ? 1.0 : 0.0);
      m.tract_num += diff * diff;
    }
    m.tract_den += 1.0;

    int x0 = tr.founder[0][i] - '0', x1 = tr.founder[2][i] - '0';
    for (int vv = 0; vv < 3; ++vv) {
      double ps = 0.0;
      for (int j = 0; j < 4; ++j) ps += kRho[j / 2][vv] * mos[i][4 + j];
      ps *= 0.5;
      double ts = 0.0;
      if (tr.has_clone && i >= tr.K) {
        int diff_x = (tr.R == 0) ? (x0 - x1) : (x1 - x0);
        ts = 0.5 * kRho[tr.T][vv] * diff_x;
      }
      double e = ps - ts;
      m.shift_num += e * e;
      m.shift_den += 1.0;
    }
  }
  return true;
}

// Generate deterministic shuffled sequence of 20,000 blocks (5,000 per group)
void run_scored_stream(std::ostream* out, std::vector<TruthBlock>& truths) {
  constexpr int kPerGroup = 5000;
  constexpr int kTotal = 4 * kPerGroup;
  std::vector<int> order(kTotal);
  for (int g = 0; g < 4; ++g) {
    for (int i = 0; i < kPerGroup; ++i) order[g * kPerGroup + i] = g;
  }
  std::mt19937_64 shuf_rng(0x5A0F15B2270001ULL);
  std::shuffle(order.begin(), order.end(), shuf_rng);

  auto specs = get_scored_specs();
  std::mt19937_64 rng(0xB3E227B11D2026ULL);
  truths.clear();
  truths.reserve(kTotal);
  for (int idx = 0; idx < kTotal; ++idx) {
    TruthBlock tr;
    generate_block(rng, specs[order[idx]], out, tr);
    truths.push_back(tr);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: hidden_bench <gen_boundary|check_boundary|gen_scored|score_scored> <path> [json_out]\n";
    return 2;
  }
  std::string mode = argv[1];
  std::string path = argv[2];

  if (mode == "gen_boundary") {
    std::ofstream fout(path);
    std::vector<TruthBlock> truths;
    generate_24_boundary(&fout, truths);
    return fout.good() ? 0 : 1;
  }

  if (mode == "check_boundary") {
    std::vector<TruthBlock> truths;
    generate_24_boundary(nullptr, truths);
    std::ifstream fin(path);
    Metrics m;
    std::string line;
    int seen = 0;
    while (std::getline(fin, line)) {
      if (seen >= static_cast<int>(truths.size())) {
        record_inv_fail(m, seen, "extra_lines");
        ++seen;
        break;
      }
      parse_and_score_line(seen, truths[seen], line, m, false);
      ++seen;
    }
    if (seen != static_cast<int>(truths.size())) {
      record_inv_fail(m, seen, "line_count_" + std::to_string(seen) + "_vs_24");
    }
    std::cout << "{\"lines\":" << seen << ",\"invariant_fails\":" << m.invariant_fails
              << ",\"first_fail\":\"" << m.first_fail_reason << "\"}\n";
    return (m.invariant_fails == 0 && seen == 24) ? 0 : 1;
  }

  if (mode == "gen_scored") {
    std::ofstream fout(path);
    std::vector<TruthBlock> truths;
    run_scored_stream(&fout, truths);
    return fout.good() ? 0 : 1;
  }

  if (mode == "score_scored") {
    if (argc < 4) return 2;
    std::string json_path = argv[3];
    std::vector<TruthBlock> truths;
    run_scored_stream(nullptr, truths);

    std::ifstream fin(path);
    Metrics pooled;
    Metrics grp[4];
    std::string line;
    int seen = 0;
    while (std::getline(fin, line)) {
      if (seen >= static_cast<int>(truths.size())) {
        record_inv_fail(pooled, seen, "extra_lines");
        ++seen;
        break;
      }
      bool ok = parse_and_score_line(seen, truths[seen], line, pooled, true);
      if (ok) {
        parse_and_score_line(seen, truths[seen], line, grp[truths[seen].group - 1], true);
      } else {
        ++grp[truths[seen].group - 1].invariant_fails;
      }
      ++seen;
    }
    if (seen != static_cast<int>(truths.size())) {
      record_inv_fail(pooled, seen, "line_count_" + std::to_string(seen) + "_vs_20000");
    }

    auto write_group_json = [](std::ostream& os, const Metrics& mm, int idx) {
      double vals[6] = {
          mm.gerr_den > 0 ? mm.gerr_num / mm.gerr_den : 1.0,
          mm.gbrier_den > 0 ? mm.gbrier_num / mm.gbrier_den : 2.0,
          mm.path_den > 0 ? mm.path_num / mm.path_den : 1.0,
          mm.cis_den > 0 ? mm.cis_num / mm.cis_den : 1.0,
          mm.tract_den > 0 ? mm.tract_num / mm.tract_den : 2.0,
          mm.shift_den > 0 ? mm.shift_num / mm.shift_den : 1.0,
      };
      const char* names[6] = {"GErr", "GBrier", "Path", "Cis", "Tract", "Shift"};
      bool all_ok = (mm.invariant_fails == 0);
      os << "{";
      for (int k = 0; k < 6; ++k) {
        bool ok = (vals[k] <= kLimits[idx][k]);
        if (!ok) all_ok = false;
        double hr = (kLimits[idx][k] - vals[k]) / kLimits[idx][k] * 100.0;
        os << "\"" << names[k] << "\":{\"value\":" << std::setprecision(9) << vals[k]
           << ",\"limit\":" << std::setprecision(6) << kLimits[idx][k]
           << ",\"headroom_pct\":" << std::setprecision(4) << hr
           << ",\"pass\":" << (ok ? "true" : "false") << "},";
      }
      os << "\"invariant_fails\":" << mm.invariant_fails
         << ",\"pass\":" << (all_ok ? "true" : "false") << "}";
    };

    std::ofstream jf(json_path);
    jf << "{\"lines\":" << seen << ",\"expected_lines\":" << truths.size()
       << ",\"invariant_fails\":" << pooled.invariant_fails
       << ",\"first_fail\":\"" << pooled.first_fail_reason << "\""
       << ",\"pooled\":";
    write_group_json(jf, pooled, 0);
    for (int g = 0; g < 4; ++g) {
      jf << ",\"group" << (g + 1) << "\":";
      write_group_json(jf, grp[g], g + 1);
    }
    jf << "}\n";
    return 0;
  }

  return 2;
}
