// Fast C++17 synthetic generator + exact CONTRACT.md scorer for Role B regime calibration
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

struct RegimeParams {
  int n_min, n_max;
  int m_min, m_max;
  double f_min, f_max;
  double del_prob;
  double ret_del_min, ret_del_max;
  double ret_dup_min, ret_dup_max;
  double leak_min, leak_max;
  double exp_min, exp_max;
  double flip_min, flip_max;
  double p_k1, p_k2; // p_k3 = 1 - p_k1 - p_k2
  double p_skip2;    // for k=2, prob of (i, i+2) instead of (i, i+1)
  double split_min, split_max;
  double tag_err_min, tag_err_max;
  double alias_min, alias_max;
  double sub_min, sub_max;
  double gap_min, gap_max;
  double anchor_prob;
  int tmpl_min, tmpl_max;
  int diff_min, diff_max;
  double asym_sample;
};

struct TruthBlock {
  int group;
  int n;
  std::array<std::string, 4> chr;
  int u, v;
};

static const char BASES[4] = {'A', 'C', 'G', 'T'};

char rand_other_base(char c, std::mt19937_64& rng) {
  int r = rng() % 3;
  for (int i = 0; i < 4; ++i) {
    if (BASES[i] == c) continue;
    if (r == 0) return BASES[i];
    --r;
  }
  return 'A';
}

double u_range(std::mt19937_64& rng, double a, double b) {
  if (b <= a) return a;
  std::uniform_real_distribution<double> d(a, b);
  return d(rng);
}

int i_range(std::mt19937_64& rng, int a, int b) {
  if (b <= a) return a;
  std::uniform_int_distribution<int> d(a, b);
  return d(rng);
}

std::pair<std::string, std::string> make_templates(std::mt19937_64& rng, const RegimeParams& rp) {
  int len = i_range(rng, rp.tmpl_min, rp.tmpl_max);
  std::string t0(len, 'A');
  for (int i = 0; i < len; ++i) t0[i] = BASES[rng() % 4];
  std::string t1 = t0;
  int ndiff = i_range(rng, rp.diff_min, rp.diff_max);
  bool do_indel = (len >= 6 && (rng() % 3 == 0));
  if (do_indel) {
    if (rng() % 2 == 0 && len < 128) {
      int pos = i_range(rng, 1, len - 1);
      t1.insert(t1.begin() + pos, BASES[rng() % 4]);
    } else if (len > 4) {
      int pos = i_range(rng, 1, len - 2);
      t1.erase(t1.begin() + pos);
    }
    --ndiff;
  }
  for (int d = 0; d < ndiff; ++d) {
    int pos = rng() % t1.size();
    t1[pos] = rand_other_base(t1[pos], rng);
  }
  if (t1 == t0) {
    int pos = rng() % t1.size();
    t1[pos] = rand_other_base(t1[pos], rng);
  }
  return {t0, t1};
}

std::string simulate_read(std::mt19937_64& rng, const std::string& t0, const std::string& t1,
                          int true_branch, double alias, double sub, double gap, int anchor) {
  int rec = true_branch;
  if (u_range(rng, 0.0, 1.0) < alias) rec = 1 - rec;
  const std::string& tmpl = (rec == 0) ? t0 : t1;
  int tlen = static_cast<int>(tmpl.size());
  std::string s;
  if (anchor == 0) s = tmpl;
  else if (anchor > 0) s = tmpl.substr(0, anchor);
  else s = tmpl.substr(tlen - (-anchor));
  if (u_range(rng, 0.0, 1.0) < gap) {
    if (rng() % 2 == 0) {
      int p = rng() % s.size();
      s.erase(s.begin() + p);
    } else {
      int p = rng() % (s.size() + 1);
      s.insert(s.begin() + p, BASES[rng() % 4]);
    }
  }
  for (char& c : s) {
    if (u_range(rng, 0.0, 1.0) < sub) c = rand_other_base(c, rng);
  }
  return s;
}

void generate_block(std::mt19937_64& rng, const RegimeParams& rp, int group,
                    std::ostream& out, TruthBlock& tb) {
  int n = i_range(rng, rp.n_min, rp.n_max);
  int m = i_range(rng, rp.m_min, rp.m_max);
  tb.group = group;
  tb.n = n;

  std::vector<double> freq(n);
  std::vector<std::array<std::string, 2>> tmpls(n);
  std::vector<int> change(n);
  std::vector<double> retention(n), leakage(n);

  for (int i = 0; i < n; ++i) {
    freq[i] = u_range(rng, rp.f_min, rp.f_max);
    auto pr = make_templates(rng, rp);
    tmpls[i][0] = pr.first;
    tmpls[i][1] = pr.second;
    bool is_del = u_range(rng, 0.0, 1.0) < rp.del_prob;
    change[i] = is_del ? -1 : 1;
    retention[i] = is_del ? u_range(rng, rp.ret_del_min, rp.ret_del_max)
                          : u_range(rng, rp.ret_dup_min, rp.ret_dup_max);
    leakage[i] = u_range(rng, rp.leak_min, rp.leak_max);
  }

  for (int c = 0; c < 4; ++c) {
    tb.chr[c].assign(n, '0');
    for (int i = 0; i < n; ++i) {
      if (u_range(rng, 0.0, 1.0) < freq[i]) tb.chr[c][i] = '1';
    }
  }
  tb.u = rng() & 1;
  tb.v = rng() & 1;

  auto get_X = [&](int s, int h, int i) -> int {
    int cid = 0;
    if (s == 0) cid = (h == 0 ? 0 : 1);
    else if (s == 1) cid = (h == 0 ? 2 : 3);
    else if (s == 2) cid = (h == 0 ? 0 : 2);
    else cid = (h == 0 ? (tb.u ? 1 : 0) : (tb.v ? 3 : 2));
    return tb.chr[cid][i] - '0';
  };

  double sample_exp_mult[4] = {1.0, 1.0, 1.0, 1.0};
  double sample_read_w[4] = {1.0, 1.0, 1.0, 1.0};
  if (u_range(rng, 0.0, 1.0) < rp.asym_sample) {
    int low_s = rng() % 4;
    sample_exp_mult[low_s] = u_range(rng, 0.08, 0.35);
    sample_read_w[low_s] = u_range(rng, 0.15, 0.38);
    if (rng() % 2 == 0) {
      int low_s2 = (low_s + 1 + (rng() % 3)) % 4;
      sample_exp_mult[low_s2] = u_range(rng, 0.25, 0.55);
      sample_read_w[low_s2] = u_range(rng, 0.30, 0.58);
    }
  }

  std::vector<std::array<int, 4>> Z(n);
  std::vector<std::array<double, 4>> exposure(n), flip(n);
  std::vector<std::array<std::array<int, 2>, 4>> counts(n);

  for (int s = 0; s < 4; ++s) {
    Z[0][s] = rng() & 1;
    for (int i = 0; i < n; ++i) {
      flip[i][s] = (i == 0) ? 0.0 : u_range(rng, rp.flip_min, rp.flip_max);
      if (i > 0) {
        int fl = (u_range(rng, 0.0, 1.0) < flip[i][s]) ? 1 : 0;
        Z[i][s] = Z[i - 1][s] ^ fl;
      }
      double ex = u_range(rng, rp.exp_min, rp.exp_max) * sample_exp_mult[s];
      if (ex > 8.0) ex = 8.0;
      exposure[i][s] = ex;

      int C0 = 1 + change[i] * get_X(s, 0, i);
      int C1 = 1 + change[i] * get_X(s, 1, i);
      for (int b = 0; b < 2; ++b) {
        int h = b ^ Z[i][s];
        double Ch = (h == 0) ? C0 : C1;
        double Cother = (h == 0) ? C1 : C0;
        double lam = 0.15 + ex * ((1.0 - leakage[i]) * Ch + leakage[i] * Cother);
        std::poisson_distribution<int> pois(lam);
        counts[i][s][b] = pois(rng);
      }
    }
  }

  out << n << ' ' << m << '\n';
  for (int i = 0; i < n; ++i) {
    out << std::fixed << std::setprecision(4)
        << freq[i] << ' ' << tmpls[i][0] << ' ' << tmpls[i][1] << ' '
        << change[i] << ' ' << retention[i] << ' ' << leakage[i];
    for (int s = 0; s < 4; ++s) {
      out << ' ' << exposure[i][s] << ' ' << flip[i][s]
          << ' ' << counts[i][s][0] << ' ' << counts[i][s][1];
    }
    out << '\n';
  }

  double rw_sum = sample_read_w[0] + sample_read_w[1] + sample_read_w[2] + sample_read_w[3];
  for (int r = 0; r < m; ++r) {
    double u_s = u_range(rng, 0.0, rw_sum);
    int s = 3;
    double acc = 0.0;
    for (int ss = 0; ss < 4; ++ss) {
      acc += sample_read_w[ss];
      if (u_s <= acc) { s = ss; break; }
    }
    double uk = u_range(rng, 0.0, 1.0);
    int k = (uk < rp.p_k1) ? 1 : ((uk < rp.p_k1 + rp.p_k2) ? 2 : 3);
    std::vector<int> sites;
    if (k == 1) {
      sites = {i_range(rng, 0, n - 1)};
    } else if (k == 2) {
      if (n >= 3 && u_range(rng, 0.0, 1.0) < rp.p_skip2) {
        int st = i_range(rng, 0, n - 3);
        sites = {st, st + 2};
      } else {
        int st = i_range(rng, 0, n - 2);
        sites = {st, st + 1};
      }
    } else {
      int st = i_range(rng, 0, n - 3);
      sites = {st, st + 1, st + 2};
    }

    double split = u_range(rng, rp.split_min, rp.split_max);
    double tag_err = u_range(rng, rp.tag_err_min, rp.tag_err_max);

    bool is_split = (k > 1 && u_range(rng, 0.0, 1.0) < split);
    std::vector<int> drawn_h(k);
    if (!is_split) {
      double W0 = 1.0, W1 = 1.0;
      for (int st : sites) {
        if (get_X(s, 0, st)) W0 *= retention[st];
        if (get_X(s, 1, st)) W1 *= retention[st];
      }
      int h = (u_range(rng, 0.0, W0 + W1) < W0) ? 0 : 1;
      for (int t = 0; t < k; ++t) drawn_h[t] = h;
    } else {
      for (int t = 0; t < k; ++t) {
        int st = sites[t];
        double w0 = get_X(s, 0, st) ? retention[st] : 1.0;
        double w1 = get_X(s, 1, st) ? retention[st] : 1.0;
        drawn_h[t] = (u_range(rng, 0.0, w0 + w1) < w0) ? 0 : 1;
      }
    }

    int last_site = sites.back();
    int last_h = drawn_h.back();
    int err_bit = (u_range(rng, 0.0, 1.0) < tag_err) ? 1 : 0;
    int tag = last_h ^ Z[last_site][s] ^ err_bit;

    out << s << ' ' << split << ' ' << tag << ' ' << tag_err << ' ' << k;
    for (int t = 0; t < k; ++t) {
      int st = sites[t];
      double al = u_range(rng, rp.alias_min, rp.alias_max);
      double sub = u_range(rng, rp.sub_min, rp.sub_max);
      double gap = u_range(rng, rp.gap_min, rp.gap_max);
      int min_len = std::min(tmpls[st][0].size(), tmpls[st][1].size());
      int anchor = 0;
      if (min_len >= 4 && u_range(rng, 0.0, 1.0) < rp.anchor_prob) {
        int mag = i_range(rng, 2, std::max(2, min_len - 1));
        anchor = (rng() % 2 == 0) ? mag : -mag;
      }
      int true_b = get_X(s, drawn_h[t], st);
      std::string bases = simulate_read(rng, tmpls[st][0], tmpls[st][1], true_b, al, sub, gap, anchor);
      out << ' ' << st << ' ' << al << ' ' << sub << ' ' << gap << ' ' << anchor << ' ' << bases;
    }
    out << '\n';
  }
}

struct Metrics {
  double gerr_num = 0, gerr_den = 0;
  double gbrier_num = 0, gbrier_den = 0;
  double path_num = 0, path_den = 0;
  double cis_num = 0, cis_den = 0;
};

void score_line(const std::string& line, const TruthBlock& tb, Metrics& M) {
  std::istringstream iss(line);
  std::array<std::string, 4> p;
  int pu, pv;
  iss >> p[0] >> p[1] >> p[2] >> p[3] >> pu >> pv;
  int n = tb.n;

  auto get_pair = [&](const std::array<std::string, 4>& c, int u, int v, int s)
      -> std::pair<const std::string&, const std::string&> {
    if (s == 0) return {c[0], c[1]};
    if (s == 1) return {c[2], c[3]};
    if (s == 2) return {c[0], c[2]};
    return {u ? c[1] : c[0], v ? c[3] : c[2]};
  };

  for (int s = 0; s < 4; ++s) {
    auto [tx, ty] = get_pair(tb.chr, tb.u, tb.v, s);
    auto [px, py] = get_pair(p, pu, pv, s);
    int h_dir = 0, h_swp = 0;
    for (int i = 0; i < n; ++i) {
      int tg = (tx[i] - '0') + (ty[i] - '0');
      int pg = (px[i] - '0') + (py[i] - '0');
      if (tg != pg) M.gerr_num += 1.0;
      M.gerr_den += 1.0;
      h_dir += (tx[i] != px[i]) + (ty[i] != py[i]);
      h_swp += (tx[i] != py[i]) + (ty[i] != px[i]);
    }
    M.path_num += std::min(h_dir, h_swp);
    M.path_den += 2.0 * n;
  }

  for (int s = 0; s < 4; ++s) {
    auto [tx, ty] = get_pair(tb.chr, tb.u, tb.v, s);
    for (int i = 0; i < n; ++i) {
      double g[3];
      iss >> g[0] >> g[1] >> g[2];
      int tg = (tx[i] - '0') + (ty[i] - '0');
      for (int d = 0; d < 3; ++d) {
        double diff = g[d] - (tg == d ? 1.0 : 0.0);
        M.gbrier_num += diff * diff;
      }
      M.gbrier_den += 1.0;
    }
  }

  for (int s = 0; s < 4; ++s) {
    auto [tx, ty] = get_pair(tb.chr, tb.u, tb.v, s);
    for (int i = 0; i < n; ++i) {
      for (int j = i + 1; j < n; ++j) {
        double pc;
        iss >> pc;
        int gi = (tx[i] - '0') + (ty[i] - '0');
        int gj = (tx[j] - '0') + (ty[j] - '0');
        if (gi == 1 && gj == 1) {
          double y = (tx[i] == tx[j]) ? 1.0 : 0.0;
          double diff = pc - y;
          M.cis_num += diff * diff;
          M.cis_den += 1.0;
        }
      }
    }
  }
}

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "Usage: explore gen|score <n_per_group> <in_file> [out_file]\n";
    return 1;
  }
  std::string mode = argv[1];
  int n_per_group = std::stoi(argv[2]);
  std::string in_path = argv[3];

  // Tuned v11 regimes targeting +17%..+23% oracle headroom on ALL 20 metrics
  RegimeParams regs[4] = {
      // Group 1: Severe capture dropout (ret 0.03-0.09) & del/dup depth coupling
      {5, 10, 44, 78, 0.25, 0.65, 0.74, 0.03, 0.09, 1.50, 2.0,
       0.08, 0.22, 0.85, 1.92, 0.024, 0.100, 0.26, 0.43, 0.25,
       0.04, 0.14, 0.022, 0.085, 0.04, 0.12, 0.03, 0.09, 0.06, 0.18,
       0.30, 8, 16, 1, 3, 0.15},
      // Group 2: High chimeric split reads & phase-scaffold switching (cleaner genotypes)
      {5, 10, 54, 92, 0.25, 0.65, 0.50, 0.15, 0.50, 1.25, 1.9,
       0.05, 0.16, 1.04, 2.34, 0.038, 0.118, 0.15, 0.45, 0.30,
       0.32, 0.56, 0.020, 0.084, 0.04, 0.11, 0.02, 0.07, 0.05, 0.15,
       0.20, 8, 18, 2, 4, 0.10},
      // Group 3: Noisy/clipped breakpoint junctions & high alias/indel, tight phase linkage
      {5, 10, 76, 130, 0.25, 0.65, 0.55, 0.10, 0.38, 1.30, 1.9,
       0.04, 0.14, 1.50, 3.25, 0.005, 0.037, 0.13, 0.44, 0.20,
       0.011, 0.062, 0.005, 0.048, 0.12, 0.26, 0.075, 0.18, 0.20, 0.42,
       0.72, 6, 14, 1, 2, 0.15},
      // Group 4: Asymmetric pedigree coverage, leaky depth, high split & phase switches
      {5, 10, 61, 110, 0.25, 0.65, 0.55, 0.08, 0.42, 1.25, 1.9,
       0.14, 0.32, 1.42, 3.12, 0.041, 0.142, 0.25, 0.43, 0.35,
       0.24, 0.46, 0.041, 0.132, 0.03, 0.10, 0.02, 0.07, 0.06, 0.16,
       0.25, 8, 16, 1, 3, 0.62}
  };

  std::mt19937_64 rng(202612302ULL);
  std::vector<TruthBlock> truths;
  truths.reserve(4 * n_per_group);

  if (mode == "gen") {
    std::ofstream ofs(in_path);
    for (int g = 0; g < 4; ++g) {
      for (int b = 0; b < n_per_group; ++b) {
        TruthBlock tb;
        generate_block(rng, regs[g], g, ofs, tb);
        truths.push_back(tb);
      }
    }
    std::cout << "Generated " << truths.size() << " blocks.\n";
  } else {
    std::ostringstream dummy;
    for (int g = 0; g < 4; ++g) {
      for (int b = 0; b < n_per_group; ++b) {
        TruthBlock tb;
        generate_block(rng, regs[g], g, dummy, tb);
        truths.push_back(tb);
      }
    }
    std::ifstream ifs(argv[4]);
    Metrics gm[4], pool;
    std::string line;
    size_t idx = 0;
    while (std::getline(ifs, line) && idx < truths.size()) {
      score_line(line, truths[idx], gm[truths[idx].group]);
      score_line(line, truths[idx], pool);
      ++idx;
    }
    const double lim[5][4] = {
        {0.10620, 0.15050, 0.06165, 0.03920},
        {0.11950, 0.16900, 0.06880, 0.04255},
        {0.09230, 0.13220, 0.05510, 0.03960},
        {0.11240, 0.15860, 0.06260, 0.03045},
        {0.10700, 0.15200, 0.06390, 0.04625}
    };
    auto print_row = [&](const char* name, const Metrics& M, const double L[4]) {
      double gerr = M.gerr_num / M.gerr_den;
      double gb = M.gbrier_num / M.gbrier_den;
      double pa = M.path_num / M.path_den;
      double ci = M.cis_num / M.cis_den;
      printf("%-7s GErr=%.5f (%+.1f%%) GBrier=%.5f (%+.1f%%) Path=%.5f (%+.1f%%) Cis=%.5f (%+.1f%%)\n",
             name,
             gerr, 100.0 * (L[0] - gerr) / L[0],
             gb, 100.0 * (L[1] - gb) / L[1],
             pa, 100.0 * (L[2] - pa) / L[2],
             ci, 100.0 * (L[3] - ci) / L[3]);
    };
    print_row("Pooled", pool, lim[0]);
    for (int g = 0; g < 4; ++g) {
      char buf[16];
      snprintf(buf, sizeof(buf), "Group%d", g + 1);
      print_row(buf, gm[g], lim[g + 1]);
    }
  }
  return 0;
}
