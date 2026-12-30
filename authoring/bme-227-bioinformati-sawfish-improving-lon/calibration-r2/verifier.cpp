// Serial family workload generator & Exact CONTRACT.md Evaluator
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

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
  double p_k1, p_k2;
  double p_skip2;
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
  int start, state;  // state = 2 * trajectory + retained parental origin

};

constexpr double fraction[2][3]={{.68,.88,.97},{.03,.29,.92}};

// Fixed hidden acquisition regimes (Groups 1..4)
static const RegimeParams HIDDEN_REGIMES[4] = {
    // Group 1: Severe capture dropout (ret 0.03-0.09) & del/dup depth coupling
    {6, 10, 44, 78, 0.25, 0.65, 0.74, 0.03, 0.09, 1.50, 2.0,
     0.08, 0.22, 0.85, 1.92, 0.024, 0.100, 0.26, 0.43, 0.25,
     0.04, 0.14, 0.022, 0.085, 0.04, 0.12, 0.03, 0.09, 0.06, 0.18,
     0.30, 8, 16, 1, 3, 0.15},
    // Group 2: High chimeric split reads & phase-scaffold switching
    {6, 10, 55, 94, 0.25, 0.65, 0.50, 0.15, 0.50, 1.25, 1.9,
     0.05, 0.16, 1.05, 2.36, 0.031, 0.096, 0.14, 0.45, 0.30,
     0.31, 0.55, 0.016, 0.072, 0.04, 0.11, 0.02, 0.07, 0.05, 0.15,
     0.20, 8, 18, 2, 4, 0.10},
    // Group 3: Noisy/clipped breakpoint junctions & high alias/indel, tight phase linkage
    {6, 10, 76, 130, 0.25, 0.65, 0.55, 0.10, 0.38, 1.30, 1.9,
     0.04, 0.14, 1.50, 3.25, 0.005, 0.037, 0.13, 0.44, 0.20,
     0.011, 0.062, 0.005, 0.048, 0.12, 0.26, 0.075, 0.18, 0.20, 0.42,
     0.72, 6, 14, 1, 2, 0.15},
    // Group 4: Asymmetric pedigree coverage, leaky depth, high split & phase switches
    {6, 10, 61, 110, 0.25, 0.65, 0.55, 0.08, 0.42, 1.25, 1.9,
     0.14, 0.32, 1.42, 3.12, 0.044, 0.150, 0.25, 0.43, 0.35,
     0.24, 0.46, 0.044, 0.140, 0.03, 0.10, 0.02, 0.07, 0.06, 0.16,
     0.25, 8, 16, 1, 3, 0.62}
};

// Exact CONTRACT.md limits: row 0 = Pooled, rows 1..4 = Groups 1..4
static const double LIMITS[5][6] = {
    {0.103905, 0.147852, 0.059682, 0.034100, 0.217381, 0.008739},
    {0.121414, 0.171958, 0.068584, 0.036782, 0.301534, 0.010538},
    {0.087627, 0.126214, 0.051759, 0.033003, 0.179582, 0.007564},
    {0.107729, 0.154302, 0.058489, 0.024926, 0.127932, 0.007188},
    {0.106541, 0.149878, 0.064322, 0.044182, 0.276542, 0.010314}
};

std::pair<std::string, std::string> make_templates(std::mt19937_64& rng, int len_min, int len_max,
                                                   int diff_min, int diff_max) {
  int len = i_range(rng, len_min, len_max);
  std::string t0(len, 'A');
  for (int i = 0; i < len; ++i) t0[i] = BASES[rng() % 4];
  std::string t1 = t0;
  int ndiff = i_range(rng, diff_min, diff_max);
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

void generate_regime_block(std::mt19937_64& rng, const RegimeParams& rp, int group,
                           std::ostream* out, TruthBlock& tb) {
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
    auto pr = make_templates(rng, rp.tmpl_min, rp.tmpl_max, rp.diff_min, rp.diff_max);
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
  tb.start = u_range(rng,0,1)<.20 ? n : i_range(rng,0,n-1);
  tb.state = i_range(rng,0,3);
  int retained = tb.state%2;
  auto rho = [&](int visit){return fraction[tb.state/2][visit];};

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
  std::vector<std::array<std::array<int,2>,2>> earlier(n);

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
        for(int visit=s==2?0:2;visit<=2;visit++){
          double q=(s==2 && i>=tb.start) ? (h==retained?1:-1)*rho(visit) : 0;
          double lam=.15+ex*((1-leakage[i])*Ch*(1+q)+leakage[i]*Cother*(1-q));
          int count=std::poisson_distribution<int>(lam)(rng);
          if(visit<2) earlier[i][visit][b]=count;
          else counts[i][s][b]=count;
        }
      }
    }
  }

  if (out) {
    (*out) << n << ' ' << m << '\n';
    for (int i = 0; i < n; ++i) {
      (*out) << std::defaultfloat << std::setprecision(17)
             << freq[i] << ' ' << tmpls[i][0] << ' ' << tmpls[i][1] << ' '
             << change[i] << ' ' << retention[i] << ' ' << leakage[i];
      for (int s = 0; s < 4; ++s) {
        (*out) << ' ' << exposure[i][s] << ' ' << flip[i][s]
               << ' ' << counts[i][s][0] << ' ' << counts[i][s][1];
      }
      for(auto v:earlier[i]) (*out) << ' ' << v[0] << ' ' << v[1];
      (*out) << '\n';
    }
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

    int visit=s==2?i_range(rng,0,2):2;
    bool is_split = u_range(rng,0,1)<split;
    std::vector<int> drawn_h(k);
    // Slot 0 and 1 in normal cells, then slot 0 and 1 in the clone.
    auto ancestry=[&](int slot,int i){
      return slot>=2 && i>=tb.start ? retained : slot%2;
    };
    for(int first=0;first<k;){
      int end=is_split?first+1:k;
      double q=s==2?rho(visit):0;
      double w[4]={1-q,1-q,q,q};
      for(int slot=0;slot<4;slot++) for(int j=first;j<end;j++){
        int i=sites[j];
        if(get_X(s,ancestry(slot,i),i)) w[slot]*=retention[i];
      }
      int slot=std::discrete_distribution<int>(w,w+4)(rng);
      for(int j=first;j<end;j++) drawn_h[j]=ancestry(slot,sites[j]);
      first=end;
    }

    int last_site = sites.back();
    int last_h = drawn_h.back();
    int err_bit = (u_range(rng, 0.0, 1.0) < tag_err) ? 1 : 0;
    int tag = last_h ^ Z[last_site][s] ^ err_bit;

    if (out) (*out) << s << ' ' << visit << ' ' << split << ' ' << tag << ' ' << tag_err << ' ' << k;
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
      if (out) (*out) << ' ' << st << ' ' << al << ' ' << sub << ' ' << gap << ' ' << anchor << ' ' << bases;
    }
    if (out) (*out) << '\n';
  }
}

// Generate 24 distinct valid adversarial boundary blocks per CONTRACT.md
void generate_boundary_suite(std::ostream* out, std::vector<int>& block_ns) {
  std::mt19937_64 rng(98765432101ULL);
  block_ns.clear();

  struct BSpec {
    int n, m, lmin, lmax;
    double f_val, ret_val, leak_val, exp_val, flip_val;
    double split_val, tag_err_val, alias_val, sub_val, gap_val;
    int anchor_mode; // 0: none, 1: +2/-2, 2: +min/-min, 3: mixed
    int k_mode;      // 0: mixed, 1: k=1, 2: skip2 (i,i+2), 3: k=3
    int force_chr;   // -1: random, 0: all0, 1: all1, 2: identical parents
    int change_mode; // 0: mixed, -1: all del, 1: all dup
  };

  const BSpec specs[24] = {
      {3,   1,   4,   8, 0.500, 1.00, 0.05, 2.0, 0.10, 0.00, 0.10, 0.05, 0.02, 0.05, 0, 0, -1,  0}, // 1. min n=3, m=1
      {16,  1,   8,  16, 0.500, 1.00, 0.00, 0.0, 0.00, 0.00, 0.50, 0.00, 0.00, 0.00, 0, 1, -1,  0}, // 2. max n=16, m=1, exp=0
      {16,240,   8,  20, 0.450, 0.30, 0.10, 3.0, 0.15, 0.20, 0.10, 0.05, 0.04, 0.10, 3, 0, -1,  0}, // 3. max n=16, m=240
      {3, 240,   6,  12, 0.500, 0.50, 0.10, 2.0, 0.20, 0.30, 0.15, 0.10, 0.05, 0.15, 3, 0, -1,  0}, // 4. min n=3, max m=240
      {5,  20,   4,   4, 0.500, 1.00, 0.05, 1.5, 0.10, 0.10, 0.10, 0.05, 0.05, 0.10, 1, 0, -1,  0}, // 5. min L=4, anchor +-2
      {6,  24, 128, 128, 0.500, 1.00, 0.05, 1.5, 0.10, 0.10, 0.10, 0.05, 0.03, 0.10, 2, 0, -1,  0}, // 6. max L=128, full/clipped
      {6,  30,  10,  16, 0.400, 0.80, 0.00, 2.0, 0.05, 0.00, 0.00, 0.00, 0.00, 0.00, 0, 0, -1,  0}, // 7. noiseless seq/tag/leak
      {5,  20,   8,  12, 0.500, 1.00, 0.05, 1.0, 0.10, 0.00, 0.10, 0.00, 1.00, 0.00, 0, 0, -1,  0}, // 8. sub=1.0 boundary
      {6,  30,   8,  16, 0.500, 1.00, 0.05, 1.5, 0.10, 0.10, 0.10, 0.00, 0.00, 1.00, 3, 0, -1,  0}, // 9. gap=1.0, sub=0.0
      {6,  30,   8,  14, 0.500, 1.00, 0.05, 1.5, 0.10, 0.10, 0.10, 0.50, 0.05, 0.10, 0, 0, -1,  0}, // 10. alias=0.5 uninformative
      {6,  30,   8,  14, 0.500, 1.00, 0.05, 1.5, 0.10, 0.10, 0.10, 1.00, 0.02, 0.05, 0, 0, -1,  0}, // 11. alias=1.0 inverted
      {8,  40,   8,  16, 0.500, 0.50, 0.00, 0.0, 0.10, 0.10, 0.05, 0.05, 0.03, 0.10, 0, 0, -1,  0}, // 12. exposure=0.0 only
      {8,  40,   8,  16, 0.500, 0.50, 0.00, 8.0, 0.05, 0.10, 0.05, 0.05, 0.03, 0.10, 0, 0, -1,  0}, // 13. max exposure=8.0, leak=0
      {8,  40,   8,  16, 0.500, 0.50, 0.50, 6.0, 0.05, 0.10, 0.05, 0.05, 0.03, 0.10, 0, 0, -1,  0}, // 14. leakage=0.5 boundary
      {12, 60,   8,  14, 0.500, 0.40, 0.10, 2.5, 0.00, 0.05, 0.05, 0.05, 0.03, 0.08, 0, 0, -1,  0}, // 15. flip=0.0 locked phase
      {12, 60,   8,  14, 0.500, 0.40, 0.10, 2.5, 0.50, 0.05, 0.05, 0.05, 0.03, 0.08, 0, 0, -1,  0}, // 16. flip=0.5 memoryless
      {8,  50,   8,  16, 0.500, 0.03, 0.10, 2.0, 0.10, 0.10, 0.10, 0.05, 0.03, 0.10, 0, 0, -1, -1}, // 17. min retention=0.03 del
      {8,  50,   8,  16, 0.500, 2.00, 0.10, 2.0, 0.10, 0.10, 0.10, 0.05, 0.03, 0.10, 0, 0, -1,  1}, // 18. max retention=2.0 dup
      {8,  50,   8,  16, 0.500, 0.60, 0.10, 2.0, 0.10, 1.00, 0.50, 0.05, 0.03, 0.10, 0, 0, -1,  0}, // 19. split=1.0, tag_err=0.5
      {8,  40,   8,  16, 0.001, 0.50, 0.10, 2.0, 0.10, 0.10, 0.10, 0.05, 0.03, 0.10, 0, 0, -1,  0}, // 20. extreme low f=0.001
      {8,  40,   8,  16, 0.999, 1.50, 0.10, 2.0, 0.10, 0.10, 0.10, 0.05, 0.03, 0.10, 0, 0, -1,  0}, // 21. extreme high f=0.999
      {7,  36,   8,  14, 0.500, 0.25, 0.05, 2.0, 0.10, 0.10, 0.10, 0.05, 0.03, 0.10, 0, 0,  2,  0}, // 22. identical parents A==B, C==D
      {10, 60,   8,  16, 0.500, 0.40, 0.10, 2.0, 0.10, 0.15, 0.10, 0.05, 0.03, 0.10, 3, 2, -1,  0}, // 23. skip-2 (i, i+2) only
      {14,120,   6,  24, 0.500, 0.20, 0.25, 1.5, 0.30, 0.40, 0.20, 0.15, 0.10, 0.25, 3, 3, -1,  0}  // 24. n=14 all k=3 stress
  };

  for (int idx = 0; idx < 24; ++idx) {
    const auto& sp = specs[idx];
    int n = sp.n, m = sp.m;
    block_ns.push_back(n);

    std::vector<double> freq(n, sp.f_val);
    std::vector<std::array<std::string, 2>> tmpls(n);
    std::vector<int> change(n);
    std::vector<double> retention(n, sp.ret_val), leakage(n, sp.leak_val);
    for (int i = 0; i < n; ++i) {
      auto pr = make_templates(rng, sp.lmin, sp.lmax, 1, 3);
      tmpls[i][0] = pr.first;
      tmpls[i][1] = pr.second;
      if (sp.change_mode == -1) change[i] = -1;
      else if (sp.change_mode == 1) change[i] = 1;
      else change[i] = (i % 2 == 0) ? -1 : 1;
    }

    std::array<std::string, 4> chr;
    for (int c = 0; c < 4; ++c) {
      chr[c].assign(n, '0');
      for (int i = 0; i < n; ++i) {
        if (sp.force_chr == 0) chr[c][i] = '0';
        else if (sp.force_chr == 1) chr[c][i] = '1';
        else if (sp.force_chr == 2) {
          if (c == 0 || c == 2) chr[c][i] = (u_range(rng, 0.0, 1.0) < freq[i]) ? '1' : '0';
          else chr[c][i] = chr[c - 1][i];
        } else {
          if (u_range(rng, 0.0, 1.0) < freq[i]) chr[c][i] = '1';
        }
      }
    }
    int tu = rng() & 1, tv = rng() & 1;
    auto get_X = [&](int s, int h, int i) -> int {
      int cid = 0;
      if (s == 0) cid = (h == 0 ? 0 : 1);
      else if (s == 1) cid = (h == 0 ? 2 : 3);
      else if (s == 2) cid = (h == 0 ? 0 : 2);
      else cid = (h == 0 ? (tu ? 1 : 0) : (tv ? 3 : 2));
      return chr[cid][i] - '0';
    };

    std::vector<std::array<int, 4>> Z(n);
    std::vector<std::array<std::array<int, 2>, 4>> counts(n);
    std::vector<std::array<std::array<int,2>,2>> earlier(n);
    for (int s = 0; s < 4; ++s) {
      Z[0][s] = rng() & 1;
      for (int i = 0; i < n; ++i) {
        if (i > 0) Z[i][s] = Z[i - 1][s] ^ ((u_range(rng, 0.0, 1.0) < sp.flip_val) ? 1 : 0);
        int C0 = 1 + change[i] * get_X(s, 0, i);
        int C1 = 1 + change[i] * get_X(s, 1, i);
        for (int b = 0; b < 2; ++b) {
          int h = b ^ Z[i][s];
          double Ch = (h == 0) ? C0 : C1;
          double Cother = (h == 0) ? C1 : C0;
          double lam = 0.15 + sp.exp_val * ((1.0 - leakage[i]) * Ch + leakage[i] * Cother);
          std::poisson_distribution<int> pois(lam);
          counts[i][s][b] = pois(rng);
          if(s==2) for(auto& v:earlier[i]) v[b]=pois(rng);
        }
      }
    }

    if (out) {
      (*out) << n << ' ' << m << '\n';
      for (int i = 0; i < n; ++i) {
        (*out) << std::defaultfloat << std::setprecision(17)
               << freq[i] << ' ' << tmpls[i][0] << ' ' << tmpls[i][1] << ' '
               << change[i] << ' ' << retention[i] << ' ' << leakage[i];
        for (int s = 0; s < 4; ++s) {
          (*out) << ' ' << sp.exp_val << ' ' << (i == 0 ? 0.0 : sp.flip_val)
                 << ' ' << counts[i][s][0] << ' ' << counts[i][s][1];
        }
        for(auto v:earlier[i]) (*out) << ' ' << v[0] << ' ' << v[1];
        (*out) << '\n';
      }
    }

    for (int r = 0; r < m; ++r) {
      int s = r % 4;
      std::vector<int> sites;
      if (sp.k_mode == 1) {
        sites = {i_range(rng, 0, n - 1)};
      } else if (sp.k_mode == 2) {
        int st = i_range(rng, 0, n - 3);
        sites = {st, st + 2};
      } else if (sp.k_mode == 3) {
        int st = i_range(rng, 0, n - 3);
        sites = {st, st + 1, st + 2};
      } else {
        int k = 1 + (r % 3);
        if (k == 1) sites = {i_range(rng, 0, n - 1)};
        else if (k == 2) {
          int st = i_range(rng, 0, n - 2);
          sites = {st, st + 1};
        } else {
          int st = i_range(rng, 0, n - 3);
          sites = {st, st + 1, st + 2};
        }
      }
      int k = static_cast<int>(sites.size());
      bool is_split = (k > 1 && u_range(rng, 0.0, 1.0) < sp.split_val);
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
      int tag = drawn_h.back() ^ Z[last_site][s] ^ ((u_range(rng, 0.0, 1.0) < sp.tag_err_val) ? 1 : 0);

      if (out) (*out) << s << ' ' << 2 << ' ' << sp.split_val << ' ' << tag << ' ' << sp.tag_err_val << ' ' << k;
      for (int t = 0; t < k; ++t) {
        int st = sites[t];
        int min_len = std::min(tmpls[st][0].size(), tmpls[st][1].size());
        int anchor = 0;
        if (sp.anchor_mode == 1) anchor = (r % 2 == 0) ? 2 : -2;
        else if (sp.anchor_mode == 2) {
          int mod = r % 4;
          if (mod == 0) anchor = 0;
          else if (mod == 1) anchor = min_len;
          else if (mod == 2) anchor = -min_len;
          else anchor = (t % 2 == 0) ? 2 : -2;
        } else if (sp.anchor_mode == 3 && min_len >= 4) {
          int mag = i_range(rng, 2, min_len);
          anchor = (rng() % 3 == 0) ? 0 : ((rng() % 2 == 0) ? mag : -mag);
        }
        int true_b = get_X(s, drawn_h[t], st);
        std::string bases = simulate_read(rng, tmpls[st][0], tmpls[st][1], true_b,
                                          sp.alias_val, sp.sub_val, sp.gap_val, anchor);
        if (out) (*out) << ' ' << st << ' ' << sp.alias_val << ' ' << sp.sub_val << ' '
                        << sp.gap_val << ' ' << anchor << ' ' << bases;
      }
      if (out) (*out) << '\n';
    }
  }
}

void generate_scored_suite(int n_per_group, std::ostream* out, std::vector<TruthBlock>& truths) {
  std::mt19937_64 rng(806475193ULL); // scored
  std::vector<int> group_order;
  group_order.reserve(4 * n_per_group);
  for (int g = 0; g < 4; ++g)
    for (int i = 0; i < n_per_group; ++i) group_order.push_back(g);
  std::shuffle(group_order.begin(), group_order.end(), rng);

  truths.clear();
  truths.resize(group_order.size());
  for (size_t i = 0; i < group_order.size(); ++i) {
    int g = group_order[i];
    generate_regime_block(rng, HIDDEN_REGIMES[g], g, out, truths[i]);
  }
}

struct Metrics {
  double tract=0, shift=0, sites=0;
  double gerr_num = 0, gerr_den = 0;
  double gbrier_num = 0, gbrier_den = 0;
  double path_num = 0, path_den = 0;
  double cis_num = 0, cis_den = 0;
};

bool parse_strict_double(const std::string& tok, double& val) {
  if (tok.empty()) return false;
  char* endp = nullptr;
  val = std::strtod(tok.c_str(), &endp);
  if (endp != tok.c_str() + tok.size()) return false;
  if (!std::isfinite(val)) return false;
  return true;
}

bool validate_and_score_line(const std::string& line, int n, const TruthBlock* tb,
                             Metrics* gm, Metrics* pool, std::string& err) {
  std::istringstream iss(line);
  std::vector<std::string> toks;
  std::string tok;
  while (iss >> tok) toks.push_back(tok);

  size_t expected = static_cast<size_t>(6 + 20 * n + 2 * n * (n - 1));
  if (toks.size() != expected) {
    err = "token_count_mismatch: got " + std::to_string(toks.size()) +
          " expected " + std::to_string(expected);
    return false;
  }

  std::array<std::string, 4> p;
  for (int i = 0; i < 4; ++i) {
    p[i] = toks[i];
    if (static_cast<int>(p[i].size()) != n) {
      err = "path_length_mismatch";
      return false;
    }
    for (char ch : p[i]) {
      if (ch != '0' && ch != '1') {
        err = "path_nonbinary_char";
        return false;
      }
    }
  }
  if ((toks[4] != "0" && toks[4] != "1") || (toks[5] != "0" && toks[5] != "1")) {
    err = "invalid_uv";
    return false;
  }
  int pu = toks[4][0] - '0';
  int pv = toks[5][0] - '0';

  size_t pos = 6;
  std::vector<std::array<double, 3>> geno(4 * n);
  for (int idx = 0; idx < 4 * n; ++idx) {
    double s = 0.0;
    for (int d = 0; d < 3; ++d) {
      double v = 0.0;
      if (!parse_strict_double(toks[pos++], v) || v < 0.0 || v > 1.0) {
        err = "invalid_genotype_prob";
        return false;
      }
      geno[idx][d] = v;
      s += v;
    }
    if (std::fabs(s - 1.0) > 1e-6) {
      err = "genotype_sum_out_of_tolerance";
      return false;
    }
  }

  int n_cis = 2 * n * (n - 1);
  std::vector<double> cis(n_cis);
  for (int idx = 0; idx < n_cis; ++idx) {
    double v = 0.0;
    if (!parse_strict_double(toks[pos++], v) || v < 0.0 || v > 1.0) {
      err = "invalid_cis_prob";
      return false;
    }
    cis[idx] = v;
  }

  std::array<double,4> prev{};
  double tract=0,shift=0;
  for(int i=0;i<n;i++){
    double sum=0,used=0,delta[3]={};
    double a[4],d[4];
    for(auto& x:a) if(!parse_strict_double(toks[pos++],x) || x<0 || x>1){
      err="invalid_tract_mass"; return false;
    }
    for(auto& x:d) if(!parse_strict_double(toks[pos++],x)){
      err="invalid_contrast"; return false;
    }
    for(int j=0;j<4;j++){
      if(a[j]+1e-6<prev[j] || std::abs(d[j])>a[j]+1e-6){
        err="invalid_tract_or_contrast";return false;
      }
      sum+=a[j]; used+=std::abs(d[j]); prev[j]=a[j];
      if(tb){
        double diff=a[j]-int(i>=tb->start && j==tb->state);
        tract+=diff*diff;
      }
      for(int v=0;v<3;v++) delta[v]+=.5*fraction[j/2][v]*d[j];
    }
    if(sum>1+1e-6 || used>geno[2*n+i][1]+1e-6){
      err="inconsistent_mosaic_mass";return false;
    }
    if(tb){
      double diff=double(i>=tb->start)-sum;
      tract+=diff*diff;
      int h=tb->state%2;
      int sign=i<tb->start?0:tb->chr[2*h][i]-tb->chr[2*(1-h)][i];
      for(int v=0;v<3;v++){
        double residual=delta[v]-.5*fraction[tb->state/2][v]*sign;
        shift+=residual*residual;
      }
    }
  }

  if (tb && gm && pool) {
    auto get_pair = [&](const std::array<std::string, 4>& c, int u, int v, int s)
        -> std::pair<const std::string&, const std::string&> {
      if (s == 0) return {c[0], c[1]};
      if (s == 1) return {c[2], c[3]};
      if (s == 2) return {c[0], c[2]};
      return {u ? c[1] : c[0], v ? c[3] : c[2]};
    };
    auto add_to = [&](Metrics& M) {
      M.tract+=tract; M.shift+=shift; M.sites+=n;
      for (int s = 0; s < 4; ++s) {
        auto [tx, ty] = get_pair(tb->chr, tb->u, tb->v, s);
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
        auto [tx, ty] = get_pair(tb->chr, tb->u, tb->v, s);
        for (int i = 0; i < n; ++i) {
          int tg = (tx[i] - '0') + (ty[i] - '0');
          const auto& g = geno[s * n + i];
          for (int d = 0; d < 3; ++d) {
            double diff = g[d] - (tg == d ? 1.0 : 0.0);
            M.gbrier_num += diff * diff;
          }
          M.gbrier_den += 1.0;
        }
      }
      int cidx = 0;
      for (int s = 0; s < 4; ++s) {
        auto [tx, ty] = get_pair(tb->chr, tb->u, tb->v, s);
        for (int i = 0; i < n; ++i) {
          for (int j = i + 1; j < n; ++j, ++cidx) {
            int gi = (tx[i] - '0') + (ty[i] - '0');
            int gj = (tx[j] - '0') + (ty[j] - '0');
            if (gi == 1 && gj == 1) {
              double y = (tx[i] == tx[j]) ? 1.0 : 0.0;
              double diff = cis[cidx] - y;
              M.cis_num += diff * diff;
              M.cis_den += 1.0;
            }
          }
        }
      }
    };
    add_to(*gm);
    add_to(*pool);
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage:\n"
              << "  verifier gen_boundary <out_in>\n"
              << "  verifier check_boundary <out1> <out2>\n"
              << "  verifier gen_scored <out_in> [n_per_group=5000]\n"
              << "  verifier eval_scored <out_file> <json_out> [n_per_group=5000]\n";
    return 1;
  }
  std::string cmd = argv[1];
  if (cmd == "gen_boundary") {
    std::ofstream ofs(argv[2]);
    std::vector<int> ns;
    generate_boundary_suite(&ofs, ns);
    return 0;
  }
  if (cmd == "check_boundary") {
    if (argc < 4) return 1;
    std::vector<int> ns;
    generate_boundary_suite(nullptr, ns);

    std::ifstream f1(argv[2], std::ios::binary);
    std::ifstream f2(argv[3], std::ios::binary);
    std::string b1((std::istreambuf_iterator<char>(f1)), std::istreambuf_iterator<char>());
    std::string b2((std::istreambuf_iterator<char>(f2)), std::istreambuf_iterator<char>());
    bool byte_identical = (b1 == b2) && !b1.empty();

    std::istringstream iss(b1);
    std::string line;
    std::vector<std::string> lines;
    while (std::getline(iss, line)) lines.push_back(line);

    bool line_count_ok = (lines.size() == ns.size());
    int bad_lines = 0;
    std::string first_err;
    if (line_count_ok) {
      for (size_t i = 0; i < ns.size(); ++i) {
        std::string err;
        if (!validate_and_score_line(lines[i], ns[i], nullptr, nullptr, nullptr, err)) {
          if (first_err.empty()) first_err = "line_" + std::to_string(i) + ":" + err;
          ++bad_lines;
        }
      }
    }
    std::cout << "{\"byte_identical\":" << (byte_identical ? "true" : "false")
              << ",\"line_count\":" << lines.size()
              << ",\"expected_lines\":" << ns.size()
              << ",\"bad_lines\":" << bad_lines
              << ",\"first_error\":\"" << first_err << "\"}\n";
    return (byte_identical && line_count_ok && bad_lines == 0) ? 0 : 1;
  }
  if (cmd == "gen_scored") {
    int npg = (argc >= 4) ? std::stoi(argv[3]) : 5000;
    std::ofstream ofs(argv[2]);
    std::vector<TruthBlock> truths;
    generate_scored_suite(npg, &ofs, truths);
    return 0;
  }
  if (cmd == "eval_scored") {
    if (argc < 4) return 1;
    int npg = (argc >= 5) ? std::stoi(argv[4]) : 5000;
    std::vector<TruthBlock> truths;
    generate_scored_suite(npg, nullptr, truths);

    std::ifstream ifs(argv[2]);
    std::string line;
    Metrics gm[4], pool;
    size_t idx = 0;
    int bad_lines = 0;
    std::string first_err;
    while (std::getline(ifs, line)) {
      if (idx < truths.size()) {
        std::string err;
        if (!validate_and_score_line(line, truths[idx].n, &truths[idx],
                                     &gm[truths[idx].group], &pool, err)) {
          if (first_err.empty()) first_err = "line_" + std::to_string(idx) + ":" + err;
          ++bad_lines;
        }
      }
      ++idx;
    }
    bool line_count_ok = (idx == truths.size());
    bool invariants_ok = line_count_ok && (bad_lines == 0);

    std::ofstream jout(argv[3]);
    jout << std::fixed << std::setprecision(8);
    jout << "{\n";
    jout << "  \"line_count\": " << idx << ",\n";
    jout << "  \"expected_lines\": " << truths.size() << ",\n";
    jout << "  \"bad_lines\": " << bad_lines << ",\n";
    jout << "  \"first_error\": \"" << first_err << "\",\n";
    jout << "  \"invariants_ok\": " << (invariants_ok ? "true" : "false") << ",\n";

    auto emit_metrics = [&](const char* key, const Metrics& M, const double L[6], bool trailing_comma) {
      double gerr = M.gerr_den > 0 ? M.gerr_num / M.gerr_den : 1.0;
      double gb = M.gbrier_den > 0 ? M.gbrier_num / M.gbrier_den : 2.0;
      double pa = M.path_den > 0 ? M.path_num / M.path_den : 1.0;
      double ci = M.cis_den > 0 ? M.cis_num / M.cis_den : 1.0;
      double tr=M.sites?M.tract/M.sites:2, sh=M.sites?M.shift/(3*M.sites):1;
      bool p_gerr = invariants_ok && (gerr <= L[0]);
      bool p_gb = invariants_ok && (gb <= L[1]);
      bool p_pa = invariants_ok && (pa <= L[2]);
      bool p_ci = invariants_ok && (ci <= L[3]);
      jout << "  \"" << key << "\": {\n"
           << "    \"GErr\": {\"value\": " << gerr << ", \"limit\": " << L[0]
           << ", \"headroom_pct\": " << (100.0 * (L[0] - gerr) / L[0])
           << ", \"pass\": " << (p_gerr ? "true" : "false") << "},\n"
           << "    \"GBrier\": {\"value\": " << gb << ", \"limit\": " << L[1]
           << ", \"headroom_pct\": " << (100.0 * (L[1] - gb) / L[1])
           << ", \"pass\": " << (p_gb ? "true" : "false") << "},\n"
           << "    \"Path\": {\"value\": " << pa << ", \"limit\": " << L[2]
           << ", \"headroom_pct\": " << (100.0 * (L[2] - pa) / L[2])
           << ", \"pass\": " << (p_pa ? "true" : "false") << "},\n"
           << "    \"Cis\": {\"value\": " << ci << ", \"limit\": " << L[3]
           << ", \"headroom_pct\": " << (100.0 * (L[3] - ci) / L[3])
           << ", \"pass\": " << (p_ci ? "true" : "false") << "},\n"
           << "    \"Tract\": {\"value\": " << tr << ", \"limit\": " << L[4]
           << ", \"headroom_pct\": " << (100.0 * (L[4] - tr) / L[4])
           << ", \"pass\": " << ((invariants_ok && tr<=L[4]) ? "true" : "false") << "},\n"
           << "    \"Shift\": {\"value\": " << sh << ", \"limit\": " << L[5]
           << ", \"headroom_pct\": " << (100.0 * (L[5] - sh) / L[5])
           << ", \"pass\": " << ((invariants_ok && sh<=L[5]) ? "true" : "false") << "},\n"
           << "    \"cis_pairs\": " << static_cast<long long>(M.cis_den) << "\n"
           << "  }" << (trailing_comma ? "," : "") << "\n";
    };

    emit_metrics("Pooled", pool, LIMITS[0], true);
    emit_metrics("Group1", gm[0], LIMITS[1], true);
    emit_metrics("Group2", gm[1], LIMITS[2], true);
    emit_metrics("Group3", gm[2], LIMITS[3], true);
    emit_metrics("Group4", gm[3], LIMITS[4], false);
    jout << "}\n";
    return 0;
  }
  return 1;
}
