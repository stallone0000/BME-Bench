// Independent blind hidden verifier for bme-223-naturecommun-cell-cycle-dependent.
// Strictly derived from environment/CONTRACT.md and environment/path.hpp.
#include "clean_path.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <poll.h>
#include <random>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace std;

namespace verifier {

// ===================== Exact Lineage Forward Model =====================

struct Seg {
  int iv;
  int64_t lo, hi;
  int dir;
  int64_t len() const { return hi - lo + 1; }
};

struct ArmState {
  vector<Seg> segs;
  int64_t L = 0;
  vector<int64_t> folds;
  bool healed = false;
};

static pair<vector<Seg>, vector<Seg>> split_arm(const vector<Seg>& segs, int64_t b) {
  vector<Seg> U, V;
  int64_t rem = b;
  for (const auto& s : segs) {
    int64_t len = s.len();
    if (rem <= 0) {
      V.push_back(s);
    } else if (len <= rem) {
      U.push_back(s);
      rem -= len;
    } else {
      if (s.dir > 0) {
        U.push_back({s.iv, s.lo, s.lo + rem - 1, +1});
        V.push_back({s.iv, s.lo + rem, s.hi, +1});
      } else {
        U.push_back({s.iv, s.hi - rem + 1, s.hi, -1});
        V.push_back({s.iv, s.lo, s.hi - rem, -1});
      }
      rem = 0;
    }
  }
  return {move(U), move(V)};
}

static vector<Seg> reverse_arm(const vector<Seg>& segs) {
  vector<Seg> out;
  out.reserve(segs.size());
  for (int i = (int)segs.size() - 1; i >= 0; --i) {
    Seg s = segs[i];
    s.dir = -s.dir;
    out.push_back(s);
  }
  return out;
}

static ArmState step_bridge(const ArmState& cur, int t, int64_t b1, int q_t, int bit) {
  if (cur.healed || cur.L == 0) return cur;
  int64_t b = 0;
  bool hit_fold = false;
  if (t == 1) {
    b = b1;
    hit_fold = false;
  } else {
    int64_t r = (cur.L * (int64_t)q_t) / 100;
    int64_t rad = cur.L / 4;
    int64_t best_d = numeric_limits<int64_t>::max();
    int64_t best_j = -1;
    for (int64_t j : cur.folds) {
      int64_t d = llabs(j - r);
      if (d <= rad && (d < best_d || (d == best_d && j < best_j))) {
        best_d = d;
        best_j = j;
      }
    }
    if (best_j >= 0) {
      b = best_j;
      hit_fold = true;
    } else {
      b = r;
      hit_fold = false;
    }
  }
  auto [U, V] = split_arm(cur.segs, b);
  ArmState nxt;
  nxt.healed = hit_fold;
  if (bit == 0) {
    nxt.segs = move(U);
    nxt.L = b;
    for (int64_t j : cur.folds) if (j < b) nxt.folds.push_back(j);
  } else {
    nxt.segs = cur.segs;
    auto rv = reverse_arm(V);
    nxt.segs.insert(nxt.segs.end(), rv.begin(), rv.end());
    nxt.L = 2 * cur.L - b;
    for (int64_t j : cur.folds) nxt.folds.push_back(j);
    if (b < cur.L) nxt.folds.push_back(cur.L);
    for (int64_t j : cur.folds) if (j > b) nxt.folds.push_back(2 * cur.L - j);
    sort(nxt.folds.begin(), nxt.folds.end());
  }
  return nxt;
}

struct AcentricState {
  int n1, n2, n3;
  double prob;
};

static double binom_pmf(int n, int k) {
  if (k < 0 || k > n) return 0.0;
  double c = 1.0;
  for (int i = 1; i <= k; ++i) c = c * (n - k + i) / i;
  return ldexp(c, -n);
}

static vector<AcentricState> build_acentric_states(int u) {
  vector<AcentricState> out;
  int max_k1 = 2 / u;
  for (int k1 = 0; k1 <= max_k1; ++k1) {
    double p1 = binom_pmf(max_k1, k1);
    int n1 = k1 * u;
    for (int k2 = 0; k2 <= 2 * k1; ++k2) {
      double p2 = binom_pmf(2 * k1, k2);
      int n2 = k2 * u;
      for (int k3 = 0; k3 <= 2 * k2; ++k3) {
        double p3 = binom_pmf(2 * k2, k3);
        int n3 = k3 * u;
        out.push_back({n1, n2, n3, p1 * p2 * p3});
      }
    }
  }
  return out;
}

struct PathModel {
  int cls = -1; // 0=bridge, 1=linear, 2=circle
  int n_states = 0;
  vector<double> prior;
  vector<int> win_ids;
  vector<double> win_contrib;       // [wi * n_states + st] * 6 + t*2 + h
  vector<int> probe_ids;            // flat m*3 + r
  vector<array<int, 3>> probe_cnt;  // [pi * n_states + st] -> {c1, c2, c3}
};

static PathModel build_path_model(const Genome& g, int pid,
                                  const vector<int>& chr_to_idx,
                                  const vector<vector<int>>& iv_to_wins,
                                  const vector<vector<int>>& iv_to_probes) {
  const path& p = g.paths[pid];
  PathModel pm;
  int m_iv = (int)p.nodes.size() / 2;
  vector<pair<int, int>> iv_dirs;
  iv_dirs.reserve(m_iv);
  for (int r = 0; r < m_iv; ++r) {
    int u = p.nodes[2 * r];
    int iv = u / 2;
    int dir = (u == 2 * iv) ? +1 : -1;
    iv_dirs.push_back({iv, dir});
  }

  vector<int> wset, pset;
  for (auto [iv, dir] : iv_dirs) {
    for (int w : iv_to_wins[iv]) wset.push_back(w);
    for (int pr : iv_to_probes[iv]) pset.push_back(pr);
  }
  sort(wset.begin(), wset.end());
  wset.erase(unique(wset.begin(), wset.end()), wset.end());
  sort(pset.begin(), pset.end());
  pset.erase(unique(pset.begin(), pset.end()), pset.end());
  pm.win_ids = wset;
  pm.probe_ids = pset;

  auto get_widx = [&](int w) {
    return (int)(lower_bound(wset.begin(), wset.end(), w) - wset.begin());
  };
  auto get_pidx = [&](int pr) {
    return (int)(lower_bound(pset.begin(), pset.end(), pr) - pset.begin());
  };

  if (!p.is_circle && p.n_centromere == 1) {
    pm.cls = 0;
    int r_cent = -1;
    for (int r = 0; r < m_iv; ++r) {
      int iv = iv_dirs[r].first;
      const auto& in = g.intervals[iv];
      const auto& ch = g.chromosomes[chr_to_idx[in.chr]];
      if (in.lo <= ch.first && in.hi >= ch.last) { r_cent = r; break; }
    }
    vector<Seg> prefix, arm0;
    vector<int64_t> arm_offset_before(g.intervals.size(), -1);
    vector<int> iv_dir_map(g.intervals.size(), 0);
    int64_t acc = 0;
    for (int r = 0; r < m_iv; ++r) {
      auto [iv, dir] = iv_dirs[r];
      iv_dir_map[iv] = dir;
      const auto& in = g.intervals[iv];
      if (r < r_cent) {
        prefix.push_back({iv, in.lo, in.hi, dir});
      } else if (r == r_cent) {
        const auto& ch = g.chromosomes[chr_to_idx[in.chr]];
        arm_offset_before[iv] = 0;
        if (dir > 0) {
          prefix.push_back({iv, in.lo, ch.last, +1});
          if (in.hi > ch.last) {
            arm0.push_back({iv, ch.last + 1, in.hi, +1});
            acc += (int64_t)in.hi - ch.last;
          }
        } else {
          prefix.push_back({iv, ch.first, in.hi, -1});
          if (in.lo < ch.first) {
            arm0.push_back({iv, in.lo, ch.first - 1, -1});
            acc += (int64_t)ch.first - in.lo;
          }
        }
      } else {
        arm_offset_before[iv] = acc;
        arm0.push_back({iv, in.lo, in.hi, dir});
        acc += (int64_t)in.hi - in.lo + 1;
      }
    }
    int64_t L0 = acc;

    vector<pair<int64_t, double>> br_sites;
    double wsum = 0.0;
    for (const auto& s : g.sites) {
      if (g.bp[2 * s.interval].path_ID == pid) {
        int iv = s.interval;
        int dir = iv_dir_map[iv];
        const auto& in = g.intervals[iv];
        int64_t b1 = arm_offset_before[iv];
        if (iv == iv_dirs[r_cent].first) {
          const auto& ch = g.chromosomes[chr_to_idx[in.chr]];
          if (dir > 0) b1 += (int64_t)s.after - ch.last;
          else b1 += (int64_t)(ch.first - 1) - s.after;
        } else {
          if (dir > 0) b1 += (int64_t)s.after - in.lo + 1;
          else b1 += (int64_t)in.hi - s.after;
        }
        br_sites.push_back({b1, s.weight});
        wsum += s.weight;
      }
    }

    int k = (int)br_sites.size();
    pm.n_states = 8 * k;
    pm.prior.resize(pm.n_states);
    pm.win_contrib.assign(wset.size() * pm.n_states * 6, 0.0);
    pm.probe_cnt.assign(pset.size() * pm.n_states, {0, 0, 0});

    vector<array<double, 2>> pref_win(wset.size(), {0.0, 0.0});
    for (const auto& seg : prefix) {
      const auto& in = g.intervals[seg.iv];
      for (int w : iv_to_wins[seg.iv]) {
        const auto& win = g.windows[w];
        int64_t ov = min<int64_t>(win.hi, seg.hi) - max<int64_t>(win.lo, seg.lo) + 1;
        if (ov > 0) {
          pref_win[get_widx(w)][in.hap] += (double)ov / (double)(win.hi - win.lo + 1);
        }
      }
    }

    ArmState init;
    init.segs = arm0;
    init.L = L0;

    auto accum_arm = [&](int st, int t, const vector<Seg>& segs) {
      for (int wi = 0; wi < (int)wset.size(); ++wi) {
        pm.win_contrib[(wi * pm.n_states + st) * 6 + t * 2 + 0] += pref_win[wi][0];
        pm.win_contrib[(wi * pm.n_states + st) * 6 + t * 2 + 1] += pref_win[wi][1];
      }
      for (const auto& seg : segs) {
        const auto& in = g.intervals[seg.iv];
        for (int w : iv_to_wins[seg.iv]) {
          const auto& win = g.windows[w];
          int64_t ov = min<int64_t>(win.hi, seg.hi) - max<int64_t>(win.lo, seg.lo) + 1;
          if (ov > 0) {
            int wi = get_widx(w);
            pm.win_contrib[(wi * pm.n_states + st) * 6 + t * 2 + in.hap] +=
                (double)ov / (double)(win.hi - win.lo + 1);
          }
        }
        for (int pr : iv_to_probes[seg.iv]) {
          int m = pr / 3, r = pr % 3;
          int pos = g.pools[m].probe[r].pos;
          if (seg.lo <= pos && pos <= seg.hi) {
            pm.probe_cnt[get_pidx(pr) * pm.n_states + st][t] += 1;
          }
        }
      }
    };

    for (int i = 0; i < k; ++i) {
      int64_t b1 = br_sites[i].first;
      double wp = (br_sites[i].second / wsum) * 0.125;
      for (int bit1 = 0; bit1 < 2; ++bit1) {
        ArmState s1 = step_bridge(init, 1, b1, 0, bit1);
        for (int bit2 = 0; bit2 < 2; ++bit2) {
          ArmState s2 = step_bridge(s1, 2, 0, g.q2, bit2);
          for (int bit3 = 0; bit3 < 2; ++bit3) {
            ArmState s3 = step_bridge(s2, 3, 0, g.q3, bit3);
            int st = 8 * i + 4 * bit1 + 2 * bit2 + bit3;
            pm.prior[st] = wp;
            accum_arm(st, 0, s1.segs);
            accum_arm(st, 1, s2.segs);
            accum_arm(st, 2, s3.segs);
          }
        }
      }
    }
  } else {
    pm.cls = p.is_circle ? 2 : 1;
    static const vector<AcentricState> lin_states = build_acentric_states(2);
    static const vector<AcentricState> cir_states = build_acentric_states(1);
    const auto& states = p.is_circle ? cir_states : lin_states;
    pm.n_states = (int)states.size();
    pm.prior.resize(pm.n_states);
    pm.win_contrib.assign(wset.size() * pm.n_states * 6, 0.0);
    pm.probe_cnt.assign(pset.size() * pm.n_states, {0, 0, 0});

    vector<array<double, 2>> base_win(wset.size(), {0.0, 0.0});
    for (auto [iv, dir] : iv_dirs) {
      const auto& in = g.intervals[iv];
      for (int w : iv_to_wins[iv]) {
        const auto& win = g.windows[w];
        int64_t ov = min<int64_t>(win.hi, in.hi) - max<int64_t>(win.lo, in.lo) + 1;
        if (ov > 0) {
          base_win[get_widx(w)][in.hap] += (double)ov / (double)(win.hi - win.lo + 1);
        }
      }
    }
    for (int st = 0; st < pm.n_states; ++st) {
      pm.prior[st] = states[st].prob;
      int ns[3] = {states[st].n1, states[st].n2, states[st].n3};
      for (int wi = 0; wi < (int)wset.size(); ++wi) {
        for (int t = 0; t < 3; ++t) {
          pm.win_contrib[(wi * pm.n_states + st) * 6 + t * 2 + 0] = base_win[wi][0] * ns[t];
          pm.win_contrib[(wi * pm.n_states + st) * 6 + t * 2 + 1] = base_win[wi][1] * ns[t];
        }
      }
      for (int pi = 0; pi < (int)pset.size(); ++pi) {
        pm.probe_cnt[pi * pm.n_states + st] = {ns[0], ns[1], ns[2]};
      }
    }
  }
  return pm;
}

// ===================== Call Instance & Serialization =====================

struct CallRecord {
  Genome g;
  vector<pair<int, int>> joins;
  vector<PathModel> pms;
  vector<int> path_state;
  vector<int> phase_pair;
  int H = 0;
  vector<array<array<double, 2>, 3>> d_true;
  // Precomputed pool -> (pid, pi) for fast conservation checking
  vector<array<pair<int, int>, 3>> pool_refs;
  vector<int> expected_row_lens;
};

static double urand(mt19937_64& rng, double a, double b) {
  return uniform_real_distribution<double>(a, b)(rng);
}
static int irand(mt19937_64& rng, int a, int b) {
  return uniform_int_distribution<int>(a, b)(rng);
}
static int sample_disc(mt19937_64& rng, const vector<double>& probs) {
  double u = urand(rng, 0.0, 1.0), acc = 0.0;
  for (int i = 0; i < (int)probs.size(); ++i) {
    acc += probs[i];
    if (u <= acc) return i;
  }
  return (int)probs.size() - 1;
}
static vector<int> pick_chroms(mt19937_64& rng, int C) {
  vector<int> ids(22);
  iota(ids.begin(), ids.end(), 1);
  shuffle(ids.begin(), ids.end(), rng);
  ids.resize(C);
  sort(ids.begin(), ids.end());
  return ids;
}

static void add_win(Genome& g, int chr, int lo, int hi,
                    double est, double esc, double lst0, double lsc0, double lst1, double lsc1) {
  auto cl = [](double v) { return max(0.05, min(20.0, v)); };
  g.windows.push_back({chr, lo, hi, 0, 0, cl(est), cl(esc)});
  array<Window, 2> lw;
  lw[0] = {chr, lo, hi, 0, 0, cl(lst0), cl(lsc0)};
  lw[1] = {chr, lo, hi, 0, 0, cl(lst1), cl(lsc1)};
  g.late.push_back(lw);
}

static void add_prefix_bins(Genome& g, int chr, int lo, int hi, double avg_bins,
                            mt19937_64& rng, double est, double esc, double lst, double lsc) {
  int base = (int)floor(avg_bins);
  int n_bins = base + (urand(rng, 0.0, 1.0) < (avg_bins - base) ? 1 : 0);
  if (n_bins <= 0 || hi <= lo) return;
  int64_t span = (int64_t)hi - lo + 1;
  for (int i = 0; i < n_bins; ++i) {
    int b_lo = (int)(lo + (span * i) / n_bins);
    int b_hi = (int)(lo + (span * (i + 1)) / n_bins - 1);
    if (i == n_bins - 1) b_hi = hi;
    if (b_lo <= b_hi) {
      auto j = [&](double v) { return v * urand(rng, 0.85, 1.15); };
      add_win(g, chr, b_lo, b_hi, j(est), j(esc), j(lst), j(lsc), j(lst), j(lsc));
    }
  }
}

// Finalize a CallRecord: build derivative genome, sample (or use forced) latent states, generate observations
static void finalize_call(mt19937_64& rng, CallRecord& rec,
                          const vector<int>* forced_states = nullptr,
                          int forced_H = -1) {
  Genome& g = rec.g;
  g.get_derivative_genome(rec.joins);
  int C = (int)g.chromosomes.size();
  int P = (int)g.paths.size();
  int W = (int)g.windows.size();
  int M = (int)g.pools.size();

  vector<int> chr_to_idx(23, -1);
  for (int c = 0; c < C; ++c) chr_to_idx[g.chromosomes[c].id] = c;

  vector<vector<int>> iv_to_wins(g.intervals.size()), iv_to_probes(g.intervals.size());
  for (int w = 0; w < W; ++w)
    for (int iv = 0; iv < (int)g.intervals.size(); ++iv)
      if (g.intervals[iv].chr == g.windows[w].chr &&
          g.intervals[iv].lo <= g.windows[w].hi && g.windows[w].lo <= g.intervals[iv].hi)
        iv_to_wins[iv].push_back(w);
  for (int m = 0; m < M; ++m)
    for (int r = 0; r < 3; ++r)
      iv_to_probes[g.pools[m].probe[r].interval].push_back(m * 3 + r);

  rec.pms.resize(P);
  rec.expected_row_lens.clear();
  rec.expected_row_lens.reserve(P + C);
  for (int p = 0; p < P; ++p) {
    rec.pms[p] = build_path_model(g, p, chr_to_idx, iv_to_wins, iv_to_probes);
    rec.expected_row_lens.push_back(rec.pms[p].n_states);
  }
  for (int c = 0; c < C; ++c) rec.expected_row_lens.push_back(4);

  rec.pool_refs.resize(M);
  for (int m = 0; m < M; ++m) {
    for (int r = 0; r < 3; ++r) {
      int iv = g.pools[m].probe[r].interval;
      int pid = g.bp[2 * iv].path_ID;
      int pr = m * 3 + r;
      const auto& pset = rec.pms[pid].probe_ids;
      int pi = (int)(lower_bound(pset.begin(), pset.end(), pr) - pset.begin());
      rec.pool_refs[m][r] = {pid, pi};
    }
  }

  rec.path_state.resize(P);
  if (forced_states) {
    rec.path_state = *forced_states;
  } else {
    for (int p = 0; p < P; ++p) rec.path_state[p] = sample_disc(rng, rec.pms[p].prior);
  }
  rec.phase_pair.resize(C);
  for (int c = 0; c < C; ++c) {
    int e = urand(rng, 0, 1) < g.chromosomes[c].flip ? 1 : 0;
    int l = urand(rng, 0, 1) < g.phase_switch ? (1 - e) : e;
    rec.phase_pair[c] = 2 * e + l;
  }
  rec.H = (forced_H >= 0) ? forced_H : (urand(rng, 0, 1) < g.swap_prior ? 1 : 0);

  rec.d_true.assign(W, {{{0, 0}, {0, 0}, {0, 0}}});
  for (int p = 0; p < P; ++p) {
    int st = rec.path_state[p];
    for (int wi = 0; wi < (int)rec.pms[p].win_ids.size(); ++wi) {
      int w = rec.pms[p].win_ids[wi];
      const double* ptr = &rec.pms[p].win_contrib[(wi * rec.pms[p].n_states + st) * 6];
      for (int t = 0; t < 3; ++t) for (int h = 0; h < 2; ++h) rec.d_true[w][t][h] += ptr[t * 2 + h];
    }
  }

  normal_distribution<double> N01(0.0, 1.0);
  for (int w = 0; w < W; ++w) {
    int c = chr_to_idx[g.windows[w].chr];
    int ph = rec.phase_pair[c];
    double se = (ph >> 1) ? -1.0 : 1.0;
    double sl = (ph & 1) ? -1.0 : 1.0;
    double x = rec.d_true[w][0][0] - 1.0;
    double y = rec.d_true[w][0][1] - 1.0;
    g.windows[w].total = (x + y) + g.windows[w].st * N01(rng);
    g.windows[w].contrast = se * (x - y) + g.windows[w].sc * N01(rng);

    double b2a = 2.0 * rec.d_true[w][0][0] - rec.d_true[w][1][0];
    double b2b = 2.0 * rec.d_true[w][0][1] - rec.d_true[w][1][1];
    double den1 = 1.0 + b2a + b2b;
    g.late[w][rec.H].total = log(den1 / 3.0) + g.late[w][rec.H].st * N01(rng);
    g.late[w][rec.H].contrast = sl * (b2a - b2b) / den1 + g.late[w][rec.H].sc * N01(rng);

    double a3a = rec.d_true[w][2][0];
    double a3b = rec.d_true[w][2][1];
    double den2 = 1.0 + a3a + a3b;
    g.late[w][1 - rec.H].total = log(den2 / 3.0) + g.late[w][1 - rec.H].st * N01(rng);
    g.late[w][1 - rec.H].contrast = sl * (a3a - a3b) / den2 + g.late[w][1 - rec.H].sc * N01(rng);
  }

  for (int m = 0; m < M; ++m) {
    int S1 = 0, S2 = 0, S3 = 0;
    for (int r = 0; r < 3; ++r) {
      auto [pid, pi] = rec.pool_refs[m][r];
      auto cnt = rec.pms[pid].probe_cnt[pi * rec.pms[pid].n_states + rec.path_state[pid]];
      S1 += cnt[0];
      S2 += cnt[1];
      S3 += cnt[2];
    }
    g.pools[m].early = S1;
    g.pools[m].slot[rec.H] = 2 * S1 - S2;
    g.pools[m].slot[1 - rec.H] = S3;
  }
}

static void serialize_call(ostringstream& os, const CallRecord& rec) {
  const Genome& g = rec.g;
  os << g.chromosomes.size() << ' ' << g.intervals.size() << ' ' << rec.joins.size() << ' '
     << g.sites.size() << ' ' << g.windows.size() << '\n';
  for (const auto& ch : g.chromosomes)
    os << ch.id << ' ' << ch.length << ' ' << ch.first << ' ' << ch.last << ' ' << ch.flip << '\n';
  for (const auto& iv : g.intervals)
    os << iv.chr << ' ' << iv.hap << ' ' << iv.lo << ' ' << iv.hi << '\n';
  for (const auto& [u, v] : rec.joins)
    os << u << ' ' << v << '\n';
  for (const auto& s : g.sites)
    os << s.interval << ' ' << s.after << ' ' << s.weight << '\n';
  for (const auto& w : g.windows)
    os << w.chr << ' ' << w.lo << ' ' << w.hi << ' ' << w.total << ' ' << w.contrast << ' '
       << w.st << ' ' << w.sc << '\n';
  os << g.q2 << ' ' << g.q3 << ' ' << g.phase_switch << ' ' << g.swap_prior << '\n';
  for (const auto& lw : g.late)
    os << lw[0].total << ' ' << lw[0].contrast << ' ' << lw[0].st << ' ' << lw[0].sc << ' '
       << lw[1].total << ' ' << lw[1].contrast << ' ' << lw[1].st << ' ' << lw[1].sc << '\n';
  os << g.pools.size() << '\n';
  for (const auto& pl : g.pools) {
    for (int r = 0; r < 3; ++r) os << pl.probe[r].interval << ' ' << pl.probe[r].pos << ' ';
    os << pl.early << ' ' << pl.slot[0] << ' ' << pl.slot[1] << '\n';
  }
}

// ===================== 10 Boundary Calls =====================

static vector<CallRecord> build_boundary_calls() {
  mt19937_64 rng(0xB00DA123456789ULL);
  vector<CallRecord> out;
  out.reserve(10);

  // B0: Single-interval circle, minimal C=1, M=1, exact proximal boundary b1=0 (after == last)
  {
    CallRecord r;
    r.g.chromosomes.push_back({1, 10000000, 3000000, 3500000, 0.25});
    r.g.intervals = {
      {1, 0, 1, 6000000}, {1, 0, 6000001, 8000000}, {1, 0, 8000001, 10000000},
      {1, 1, 1, 6000000}, {1, 1, 6000001, 10000000}
    };
    r.joins = {{2, 3}};
    r.g.sites = {{0, 3500000, 1.0}, {3, 4500000, 1.0}}; // exact proximal boundary b1=0!
    r.g.q2 = 45; r.g.q3 = 55; r.g.phase_switch = 0.2; r.g.swap_prior = 0.5;
    add_win(r.g, 1, 3500001, 6000000, 0.4, 0.5, 0.3, 0.3, 0.3, 0.3);
    add_win(r.g, 1, 6000001, 8000000, 0.4, 0.5, 0.3, 0.3, 0.3, 0.3);
    add_win(r.g, 1, 8000001, 10000000, 0.4, 0.5, 0.3, 0.3, 0.3, 0.3);
    Pool pl; pl.probe = {{{0, 5000000}, {1, 7000000}, {4, 9000000}}};
    r.g.pools.push_back(pl);
    finalize_call(rng, r);
    out.push_back(move(r));
  }

  // B1: Decreasing centromeric traversal + exact proximal boundary after==first-1 + inverted join + healing
  {
    CallRecord r;
    r.g.chromosomes.push_back({2, 20000000, 14000000, 15000000, 0.35});
    r.g.intervals = {
      {2, 0, 1, 4000000}, {2, 0, 4000001, 8000000}, {2, 0, 8000001, 11000000}, {2, 0, 11000001, 20000000},
      {2, 1, 1, 8000000}, {2, 1, 8000001, 20000000}
    };
    r.joins = {{2, 3}, {6, 4}}; // int1 circle, int3_lo -> int2_lo (inverted!)
    r.g.sites = {{3, 13999999, 0.8}, {2, 9500000, 1.2}, {5, 13999999, 1.0}}; // exact proximal b1=0 on decreasing!
    r.g.q2 = 50; r.g.q3 = 50; r.g.phase_switch = 0.25; r.g.swap_prior = 0.4;
    add_win(r.g, 2, 1, 4000000, 0.3, 0.4, 0.25, 0.3, 0.25, 0.3);
    add_win(r.g, 2, 4000001, 8000000, 0.3, 0.4, 0.25, 0.3, 0.25, 0.3);
    add_win(r.g, 2, 8000001, 14000000, 0.3, 0.4, 0.25, 0.3, 0.25, 0.3);
    Pool pl; pl.probe = {{{2, 10000000}, {1, 6000000}, {4, 2000000}}};
    r.g.pools.push_back(pl);
    finalize_call(rng, r);
    out.push_back(move(r));
  }

  // B2: >32-bit physical arm length overflow test! C=7 chroms of 250M bp each,
  // chaining 5 x 220M = 1.1B bp onto one bridge arm -> L1 > 2.15B (> INT32_MAX), L2 > 4B, L3 > 7B!
  {
    CallRecord r;
    const int L = 250000000;
    for (int c = 1; c <= 7; ++c) {
      r.g.chromosomes.push_back({c, L, 10000000, 15000000, 0.2 + 0.04 * c});
    }
    // chr 1 hap 0: int0 [1, 240M] (bridge0 cent+arm=225M), int1 [240M+1, 250M] (lin)
    // chr 1 hap 1: int2 [1, 200M] (br1), int3 [200M+1, 225M] (cir), int4 [225M+1, 250M] (lin)
    r.g.intervals.push_back({1, 0, 1, 240000000});        // 0: br0 part 0 (arm 225M)
    r.g.intervals.push_back({1, 0, 240000001, L});        // 1: lin
    r.g.intervals.push_back({1, 1, 1, 200000000});        // 2: br1
    r.g.intervals.push_back({1, 1, 200000001, 225000000});// 3: cir
    r.g.intervals.push_back({1, 1, 225000001, L});        // 4: lin
    r.joins.push_back({6, 7}); // int3 circle
    int prev_tail_node = 1; // high end of int0
    // Chain 4 more 220M intervals from chroms 2..5 hap0 onto br0! Total L0 = 225M + 4*220M = 1,105,000,000 bp!
    for (int c = 2; c <= 5; ++c) {
      int iv_c = (int)r.g.intervals.size();
      r.g.intervals.push_back({c, 0, 1, 20000000});          // +0: br_c0
      r.g.intervals.push_back({c, 0, 20000001, 240000000});  // +1: 220M chained to br0!
      r.g.intervals.push_back({c, 0, 240000001, L});         // +2: lin
      r.g.intervals.push_back({c, 1, 1, 200000000});         // +3: br_c1
      r.g.intervals.push_back({c, 1, 200000001, L});         // +4: lin
      r.joins.push_back({prev_tail_node, 2 * (iv_c + 1)});   // attach low end
      prev_tail_node = 2 * (iv_c + 1) + 1;                   // high end becomes new tail
      r.g.sites.push_back({iv_c + 0, 17000000, 1.0});
      r.g.sites.push_back({iv_c + 3, 100000000, 1.0});
      add_win(r.g, c, 20000001, 200000000, 0.5, 0.6, 0.4, 0.4, 0.4, 0.4);
    }
    for (int c = 6; c <= 7; ++c) {
      int iv_c = (int)r.g.intervals.size();
      r.g.intervals.push_back({c, 0, 1, 200000000});
      r.g.intervals.push_back({c, 0, 200000001, L});
      r.g.intervals.push_back({c, 1, 1, 200000000});
      r.g.intervals.push_back({c, 1, 200000001, L});
      r.g.sites.push_back({iv_c + 0, 100000000, 1.0});
      r.g.sites.push_back({iv_c + 2, 100000000, 1.0});
      add_win(r.g, c, 15000001, 200000000, 0.5, 0.6, 0.4, 0.4, 0.4, 0.4);
    }
    // Site on br0 at b1 = 50,000,000 -> bit1=1 gives L1 = 2*1,105M - 50M = 2,160,000,000 > INT32_MAX!
    r.g.sites.push_back({0, 65000000, 1.0});
    r.g.sites.push_back({2, 100000000, 1.0});
    add_win(r.g, 1, 15000001, 200000000, 0.5, 0.6, 0.4, 0.4, 0.4, 0.4);
    add_win(r.g, 1, 200000001, 225000000, 0.5, 0.6, 0.4, 0.4, 0.4, 0.4);
    r.g.q2 = 20; r.g.q3 = 20; r.g.phase_switch = 0.2; r.g.swap_prior = 0.5;
    // Pool probes distal chained interval (chr5 hap0) + chr1 circle + chr1 lin
    Pool pl; pl.probe = {{{5 + 3*5 + 1, 150000000}, {3, 210000000}, {4, 240000000}}};
    r.g.pools.push_back(pl);
    finalize_call(rng, r);
    out.push_back(move(r));
  }

  // B3: Exact fold-rupture tie-break test!
  // L0 = 40M, b1 = 30M -> L1 = 50M (fold 40M). q2 = 20 -> r2 = 10M (|40-10|=30 > 12.5, no hit!).
  // bit2=1 -> L2 = 90M, folds {40M, 50M, 60M}. q3 = 50 -> r3 = 45M -> EXACT TIE between 40M and 50M!
  // Tie-break MUST pick 40M! Probe at offset 45M in R1 (= base 35M on arm, wait: arm base 35M lies at 35M and 45M? Let's place probe at arm offset 35M: appears at 35M in R0 (<40M) AND at 50M-5M=45M in rev(V0) (between 40M and 50M)!)
  {
    CallRecord r;
    r.g.chromosomes.push_back({3, 60000000, 4000001, 5000000, 0.3});
    r.g.intervals = {
      {3, 0, 1, 45000000},         // 0: br0 arm = [5M+1, 45M], L0 = 40,000,000!
      {3, 0, 45000001, 52000000},  // 1: cir0
      {3, 0, 52000001, 60000000},  // 2: lin0
      {3, 1, 1, 45000000},         // 3: br1
      {3, 1, 45000001, 60000000}   // 4: lin1
    };
    r.joins = {{2, 3}};
    r.g.sites = {{0, 35000000, 1.0}, {3, 25000000, 1.0}}; // b1 = 35M - 5M = 30,000,000!
    r.g.q2 = 20; r.g.q3 = 50; r.g.phase_switch = 0.2; r.g.swap_prior = 0.5;
    add_win(r.g, 3, 5000001, 35000000, 0.3, 0.4, 0.25, 0.3, 0.25, 0.3);
    add_win(r.g, 3, 35000001, 45000000, 0.3, 0.4, 0.25, 0.3, 0.25, 0.3);
    add_win(r.g, 3, 45000001, 52000000, 0.3, 0.4, 0.25, 0.3, 0.25, 0.3);
    add_win(r.g, 3, 52000001, 60000000, 0.3, 0.4, 0.25, 0.3, 0.25, 0.3);
    // Probe on br0 at base 40,000,000 (arm offset 35M): in R0 at 35M, in rev(V0) at 45M (strictly between folds 40M and 50M!)
    Pool pl; pl.probe = {{{0, 40000000}, {1, 48000000}, {4, 55000000}}};
    r.g.pools.push_back(pl);
    // Force br0 to state (i=0, bit1=1, bit2=1, bit3=0) = state 6 so tie-break is ACTUALLY REALIZED!
    vector<int> fs = {6, 2, 5, 3, 7};
    finalize_call(rng, r, &fs, 0);
    out.push_back(move(r));
  }

  // B4: Extreme lower/upper covariates + 4 sites per bridge (k=4, 32 states)
  {
    CallRecord r;
    r.g.chromosomes.push_back({4, 10000000, 2000000, 2500000, 0.1});
    r.g.intervals = {
      {4, 0, 1, 6000000}, {4, 0, 6000001, 8000000}, {4, 0, 8000001, 10000000},
      {4, 1, 1, 6000000}, {4, 1, 6000001, 10000000}
    };
    r.joins = {{2, 3}};
    r.g.sites = {
      {0, 3000000, 0.1}, {0, 3800000, 2.0}, {0, 4600000, 0.5}, {0, 5400000, 1.5},
      {3, 4000000, 0.1}, {3, 5000000, 2.0}
    };
    r.g.q2 = 15; r.g.q3 = 80; r.g.phase_switch = 0.1; r.g.swap_prior = 0.2;
    add_win(r.g, 4, 2500001, 6000000, 0.05, 20.0, 0.05, 20.0, 20.0, 0.05);
    add_win(r.g, 4, 6000001, 8000000, 20.0, 0.05, 0.05, 0.05, 20.0, 20.0);
    add_win(r.g, 4, 8000001, 10000000, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5);
    Pool pl; pl.probe = {{{0, 5800000}, {1, 7000000}, {4, 9000000}}};
    r.g.pools.push_back(pl);
    finalize_call(rng, r);
    out.push_back(move(r));
  }

  // B5: Opposite extreme covariates + ALL x_m == 0 (U_m == V_m -> tests a=0 conservation branch!)
  {
    CallRecord r;
    r.g.chromosomes.push_back({5, 10000000, 2000000, 2500000, 0.5});
    r.g.intervals = {
      {5, 0, 1, 6000000}, {5, 0, 6000001, 8000000}, {5, 0, 8000001, 10000000},
      {5, 1, 1, 6000000}, {5, 1, 6000001, 10000000}
    };
    r.joins = {{2, 3}};
    r.g.sites = {{0, 4000000, 1.0}, {3, 4000000, 1.0}};
    r.g.q2 = 80; r.g.q3 = 15; r.g.phase_switch = 0.5; r.g.swap_prior = 0.8;
    add_win(r.g, 5, 2500001, 6000000, 20.0, 0.05, 1.0, 1.0, 1.0, 1.0);
    add_win(r.g, 5, 6000001, 10000000, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5);
    Pool pl; pl.probe = {{{0, 5500000}, {1, 7000000}, {4, 9000000}}};
    r.g.pools.push_back(pl);
    // Force all three pool paths to (0,0,0) -> E=0, U=0, V=0 -> x_0 == 0!
    // Path order: p0=br0(int0), p1=lin0(int2), p2=br1(int3), p3=lin1(int4), p4=cir0(int1)
    vector<int> fs = {0, 0, 4, 0, 0}; // br0 bit1=0 -> 5.5M has 0 copies; lin1=0; cir0=0 -> E=U=V=0!
    finalize_call(rng, r, &fs, 1);
    out.push_back(move(r));
  }

  // B6: One H strictly impossible by exact pool counts (S3 > 2*S1 => swapped H has Z=0!)
  {
    CallRecord r;
    r.g.chromosomes.push_back({6, 10000000, 2000000, 2500000, 0.3});
    r.g.intervals = {
      {6, 0, 1, 6000000}, {6, 0, 6000001, 8000000}, {6, 0, 8000001, 10000000},
      {6, 1, 1, 6000000}, {6, 1, 6000001, 10000000}
    };
    r.joins = {{2, 3}};
    r.g.sites = {{0, 4000000, 1.0}, {3, 4000000, 1.0}};
    r.g.q2 = 40; r.g.q3 = 40; r.g.phase_switch = 0.25; r.g.swap_prior = 0.5;
    add_win(r.g, 6, 2500001, 6000000, 0.6, 0.6, 0.5, 0.5, 0.5, 0.5);
    add_win(r.g, 6, 6000001, 10000000, 0.6, 0.6, 0.5, 0.5, 0.5, 0.5);
    Pool pl; pl.probe = {{{0, 5500000}, {1, 7000000}, {4, 9000000}}};
    r.g.pools.push_back(pl);
    // lin1 state 9 = (2,4,8), cir0 state 34 = (2,4,8), br0 state 0 = (0,0,0) -> E=4, B2=0, A3=16!
    // Since 16 > 2*4 = 8, slot=16 CANNOT be 2*S1 - S2! So the wrong H is strictly impossible!
    vector<int> fs = {0, 3, 5, 9, 34};
    finalize_call(rng, r, &fs, 1);
    out.push_back(move(r));
  }

  // B7: Overlapping windows, single-base window (lo==hi), partial overlaps, full-chromosome window [1, L]
  {
    CallRecord r;
    r.g.chromosomes.push_back({7, 10000000, 3000000, 3500000, 0.3});
    r.g.intervals = {
      {7, 0, 1, 6000000}, {7, 0, 6000001, 8000000}, {7, 0, 8000001, 10000000},
      {7, 1, 1, 6200000}, {7, 1, 6200001, 10000000}
    };
    r.joins = {{2, 3}};
    r.g.sites = {{0, 4500000, 1.0}, {3, 4700000, 1.0}};
    r.g.q2 = 35; r.g.q3 = 65; r.g.phase_switch = 0.2; r.g.swap_prior = 0.45;
    add_win(r.g, 7, 1, 10000000, 0.4, 0.5, 0.3, 0.3, 0.3, 0.3);        // full chromosome
    add_win(r.g, 7, 5000000, 5000000, 0.4, 0.5, 0.3, 0.3, 0.3, 0.3);   // 1-bp window!
    add_win(r.g, 7, 5999995, 6200005, 0.4, 0.5, 0.3, 0.3, 0.3, 0.3);   // partial boundary straddle
    add_win(r.g, 7, 7999990, 8000010, 0.4, 0.5, 0.3, 0.3, 0.3, 0.3);   // partial boundary straddle
    add_win(r.g, 7, 4000000, 7000000, 0.4, 0.5, 0.3, 0.3, 0.3, 0.3);   // overlapping window
    Pool pl; pl.probe = {{{0, 5000000}, {1, 7000000}, {4, 9000000}}};
    r.g.pools.push_back(pl);
    finalize_call(rng, r);
    out.push_back(move(r));
  }

  // B8: 3-interval inverted circle + bridge in 2 pools at 2 distinct probes + 2-chrom translocation
  {
    CallRecord r;
    r.g.chromosomes.push_back({8, 20000000, 4000000, 5000000, 0.3});
    r.g.chromosomes.push_back({9, 20000000, 4000000, 5000000, 0.4});
    // chr8 hap0: int0 [1,10M] (br0_A), int1 [10M+1,13M] (cir part 1), int2 [13M+1,16M] (cir part 2), int3 [16M+1,20M] (lin0)
    // chr8 hap1: int4 [1,14M] (br1), int5 [14M+1,20M] (lin1)
    // chr9 hap0: int6 [1,10M] (br2), int7 [10M+1,15M] (br0_B inv translocated!), int8 [15M+1,20M] (lin2)
    // chr9 hap1: int9 [1,10M] (br3), int10 [10M+1,15M] (cir part 3!), int11 [15M+1,20M] (lin3)
    r.g.intervals = {
      {8, 0, 1, 10000000}, {8, 0, 10000001, 13000000}, {8, 0, 13000001, 16000000}, {8, 0, 16000001, 20000000},
      {8, 1, 1, 14000000}, {8, 1, 14000001, 20000000},
      {9, 0, 1, 10000000}, {9, 0, 10000001, 15000000}, {9, 0, 15000001, 20000000},
      {9, 1, 1, 10000000}, {9, 1, 10000001, 15000000}, {9, 1, 15000001, 20000000}
    };
    // br0: int0_hi(1) -> int7_hi(15) (inverted translocation!)
    // 3-interval circle across chromosomes & homologs: int1_hi(3)->int2_hi(5), int2_lo(4)->int10_lo(20), int10_hi(21)->int1_lo(2)!
    r.joins = {{1, 15}, {3, 5}, {4, 20}, {21, 2}};
    r.g.sites = {{0, 7500000, 0.7}, {7, 12500000, 1.3}, {4, 9000000, 1.0}, {6, 7500000, 1.0}, {9, 7500000, 1.0}};
    r.g.q2 = 42; r.g.q3 = 58; r.g.phase_switch = 0.25; r.g.swap_prior = 0.55;
    add_win(r.g, 8, 5000001, 10000000, 0.35, 0.45, 0.25, 0.3, 0.25, 0.3);
    add_win(r.g, 8, 10000001, 14000000, 0.35, 0.45, 0.25, 0.3, 0.25, 0.3);
    add_win(r.g, 8, 16000001, 20000000, 0.35, 0.45, 0.25, 0.3, 0.25, 0.3);
    add_win(r.g, 9, 5000001, 10000000, 0.35, 0.45, 0.25, 0.3, 0.25, 0.3);
    add_win(r.g, 9, 10000001, 15000000, 0.35, 0.45, 0.25, 0.3, 0.25, 0.3);
    add_win(r.g, 9, 15000001, 20000000, 0.35, 0.45, 0.25, 0.3, 0.25, 0.3);
    Pool pl0, pl1;
    pl0.probe = {{{0, 8000000}, {1, 11500000}, {3, 18000000}}};
    pl1.probe = {{{7, 13000000}, {9, 8000000}, {8, 18000000}}};
    r.g.pools.push_back(pl0);
    r.g.pools.push_back(pl1);
    finalize_call(rng, r);
    out.push_back(move(r));
  }

  // B9: Maximum scale boundary: C=7 chroms, M=14 pools (2 per chrom sharing bridge), W=140 windows!
  {
    CallRecord r;
    r.g.q2 = 38; r.g.q3 = 62; r.g.phase_switch = 0.22; r.g.swap_prior = 0.48;
    for (int ci = 0; ci < 7; ++ci) {
      int cid = 10 + ci;
      int L = 40000000;
      r.g.chromosomes.push_back({cid, L, 8000000, 10000000, 0.15 + 0.05 * ci});
      int b = (int)r.g.intervals.size();
      r.g.intervals.push_back({cid, 0, 1, 22000000});        // +0: br0
      r.g.intervals.push_back({cid, 0, 22000001, 30000000}); // +1: cir0
      r.g.intervals.push_back({cid, 0, 30000001, L});        // +2: lin0
      r.g.intervals.push_back({cid, 1, 1, 22000000});        // +3: br1
      r.g.intervals.push_back({cid, 1, 22000001, L});        // +4: lin1
      r.joins.push_back({2 * (b + 1), 2 * (b + 1) + 1});
      r.g.sites.push_back({b + 0, 16000000, 1.0});
      r.g.sites.push_back({b + 3, 16000000, 1.0});
      // 20 equal 2M-bp bins across [1, 40M] => 140 windows total!
      for (int w = 0; w < 20; ++w) {
        add_win(r.g, cid, w * 2000000 + 1, (w + 1) * 2000000, 0.5, 0.7, 0.35, 0.4, 0.35, 0.4);
      }
      Pool p0, p1;
      p0.probe = {{{b + 0, 19000000}, {b + 1, 26000000}, {b + 2, 35000000}}};
      p1.probe = {{{b + 0, 13000000}, {b + 3, 19000000}, {b + 4, 35000000}}};
      r.g.pools.push_back(p0);
      r.g.pools.push_back(p1);
    }
    finalize_call(rng, r);
    out.push_back(move(r));
  }

  return out;
}

// ===================== 10 Scored Panels (144,000 calls) =====================

struct PanelSpec {
  string key;
  string name;
  int n_calls;
  uint64_t seed;
  array<double, 5> ceil;
};

static const vector<PanelSpec> PANELS = {
  {"inversions",           "Inversions",           18000, 0x223001A1F5C91001ULL, {0.50363638, 0.07232148, 0.27355361, 0.16196355, 0.00271506}},
  {"translocation_relay",  "Translocation relay",   9000, 0x223002B2E4D82002ULL, {0.53624797, 0.11310441, 0.26278038, 0.12926807, 0.00298400}},
  {"homolog_cancellation", "Homolog cancellation", 27000, 0x223003C3D3E73003ULL, {0.40528759, 0.04432721, 0.21161115, 0.27373927, 0.00138769}},
  {"circles",              "Circles",              18000, 0x223004D4C2F64004ULL, {0.54292234, 0.08486858, 0.29630334, 0.12628120, 0.00333335}},
  {"multiple_chromosomes", "Multiple chromosomes",  9000, 0x223005E5B1055005ULL, {0.48983057, 0.08867801, 0.24524052, 0.17752229, 0.00181054}},
  {"mixed",                "Mixed",                18000, 0x223006F6A0146006ULL, {0.47633784, 0.09105636, 0.17347130, 0.17756922, 0.00136069}},
  {"proximal_rupture",     "Proximal rupture",     18000, 0x223007079F237007ULL, {0.30622789, 0.07124491, 0.27699637, 0.20842250, 0.00212899}},
  {"weak_depth",           "Weak depth",            9000, 0x223008188E328008ULL, {0.81360620, 0.16057922, 0.61842571, 0.26385494, 0.00888080}},
  {"phase_instability",    "Phase instability",     9000, 0x223009297D419009ULL, {0.74855600, 0.18459254, 0.38689330, 0.33017974, 0.00763462}},
  {"noisy_late",           "Noisy late",            9000, 0x22300A3A6C50A00AULL, {0.58410055, 0.19279770, 0.44039277, 0.36836940, 0.00545398}},
};

static const array<double, 5> POOLED_CEIL = {0.54067533, 0.11035704, 0.31856684, 0.22171702, 0.00376897};

struct PanelParam {
  double e_st_br, l_st_br;
  double e_st_lin, l_st_lin;
  double e_st_cir, l_st_cir;
  double e_sc, l_sc;
  double flip_lo, flip_hi;
  double psw_lo, psw_hi;
  double swap_lo, swap_hi;
  int q2_lo, q2_hi, q3_lo, q3_hi;
  double p_2site;
  double p_2pool;
  double p_cir_pool;
  double pref_wins;
};

// Calibrated independently against Bayes-optimal exact posterior for ~18%-22% headroom on all 55 cells
static const vector<PanelParam> PANEL_PARAMS = {
  {0.4828, 0.3090,  0.3400, 0.2200,  0.2715, 0.1757,  1.4300, 0.4680,  0.22, 0.46, 0.16, 0.36, 0.30, 0.70, 22, 68, 22, 68, 0.45, 0.50, 0.55, 4.30}, // 0 Inversions
  {0.4300, 0.2850,  0.3440, 0.2149,  0.4100, 0.2750,  0.9000, 0.2900,  0.22, 0.46, 0.16, 0.36, 0.30, 0.70, 22, 68, 22, 68, 0.35, 1.00, 0.65, 2.05}, // 1 Translocation relay
  {0.2499, 0.1710,  0.4444, 0.2828,  0.2097, 0.1398,  1.8800, 0.6550,  0.28, 0.48, 0.22, 0.42, 0.30, 0.70, 22, 68, 22, 68, 0.00, 0.90, 0.55, 5.60}, // 2 Homolog cancellation
  {0.2545, 0.1680,  0.2800, 0.1780,  0.8092, 0.5260,  1.3800, 0.4650,  0.20, 0.44, 0.15, 0.34, 0.30, 0.70, 22, 68, 22, 68, 0.25, 0.65, 1.00, 6.20}, // 3 Circles
  {0.1570, 0.0981,  0.3100, 0.2000,  0.2865, 0.1877,  1.2463, 0.4122,  0.22, 0.46, 0.18, 0.38, 0.30, 0.70, 22, 68, 22, 68, 0.00, 0.00, 0.55, 2.95}, // 4 Multiple chromosomes
  {0.1250, 0.0880,  0.2400, 0.1580,  0.2200, 0.1450,  1.2400, 0.4200,  0.22, 0.46, 0.18, 0.38, 0.30, 0.70, 22, 68, 22, 68, 0.00, 1.00, 0.66, 5.45}, // 5 Mixed
  {0.1570, 0.0981,  0.6200, 0.4100,  0.3050, 0.2020,  1.8000, 0.6080,  0.24, 0.46, 0.20, 0.40, 0.30, 0.70, 16, 40, 20, 70, 0.00, 0.50, 0.55, 4.85}, // 6 Proximal rupture
  {5.9500, 3.9600,  0.5300, 0.3450,  0.8428, 0.5619,  1.6100, 0.6120,  0.25, 0.48, 0.20, 0.42, 0.30, 0.70, 22, 72, 22, 72, 0.62, 0.55, 0.40, 2.90}, // 7 Weak depth
  {0.9700, 0.6500,  2.0000, 1.3600,  0.3250, 0.2200,  1.7200, 0.6650,  0.35, 0.50, 0.35, 0.50, 0.30, 0.70, 22, 72, 22, 72, 0.58, 0.45, 0.55, 3.20}, // 8 Phase instability
  {0.0850, 0.4250,  0.6000, 1.7800,  0.1550, 0.5150,  1.1671, 1.1671,  0.25, 0.48, 0.25, 0.48, 0.30, 0.70, 22, 72, 22, 72, 0.00, 0.60, 0.54, 2.95}, // 9 Noisy late
};

static CallRecord gen_panel_call(int panel_id, mt19937_64& rng) {
  const auto& pp = PANEL_PARAMS[panel_id];
  CallRecord rec;
  Genome& g = rec.g;
  auto& joins = rec.joins;

  g.q2 = irand(rng, pp.q2_lo, pp.q2_hi);
  g.q3 = irand(rng, pp.q3_lo, pp.q3_hi);
  g.phase_switch = urand(rng, pp.psw_lo, pp.psw_hi);
  g.swap_prior = urand(rng, pp.swap_lo, pp.swap_hi);
  auto j = [&](double base) { return base * urand(rng, 0.85, 1.15); };

  if (panel_id == 0) {
    int cid = pick_chroms(rng, 1)[0];
    int L = irand(rng, 12, 90) * 1000000;
    bool rev = (irand(rng, 0, 1) == 1);
    int c_lo = rev ? (int)(0.70 * L) : (int)(0.25 * L);
    int c_hi = c_lo + (int)(0.05 * L);
    g.chromosomes.push_back({cid, L, c_lo, c_hi, urand(rng, pp.flip_lo, pp.flip_hi)});
    if (!rev) {
      int p1 = (int)(0.45 * L) + irand(rng, -L/80, L/80);
      int p2 = (int)(0.64 * L) + irand(rng, -L/80, L/80);
      int p3 = (int)(0.82 * L) + irand(rng, -L/80, L/80);
      g.intervals = {{cid,0,1,p1},{cid,0,p1+1,p2},{cid,0,p2+1,p3},{cid,0,p3+1,L},{cid,1,1,p2},{cid,1,p2+1,L}};
      joins = {{1, 3}, {4, 5}};
      g.sites.push_back({1, irand(rng, p1 + (p2-p1)/4, p2 - (p2-p1)/4), urand(rng, 0.3, 1.8)});
      if (urand(rng, 0, 1) < pp.p_2site)
        g.sites.push_back({0, irand(rng, c_hi + (p1-c_hi)/4, p1 - (p1-c_hi)/4), urand(rng, 0.3, 1.8)});
      g.sites.push_back({4, irand(rng, c_hi + (p2-c_hi)/4, p2 - (p2-c_hi)/4), urand(rng, 0.3, 1.8)});
      add_prefix_bins(g, cid, 1, c_hi, pp.pref_wins, rng, pp.e_st_br, pp.e_sc, pp.l_st_br, pp.l_sc);
      add_win(g, cid, c_hi + 1, p1, j(pp.e_st_br), j(pp.e_sc), j(pp.l_st_br), j(pp.l_sc), j(pp.l_st_br), j(pp.l_sc));
      add_win(g, cid, p1 + 1, p2, j(pp.e_st_br), j(pp.e_sc), j(pp.l_st_br), j(pp.l_sc), j(pp.l_st_br), j(pp.l_sc));
      add_win(g, cid, p2 + 1, p3, j(pp.e_st_cir), j(pp.e_sc), j(pp.l_st_cir), j(pp.l_sc), j(pp.l_st_cir), j(pp.l_sc));
      add_win(g, cid, p3 + 1, L, j(pp.e_st_lin), j(pp.e_sc), j(pp.l_st_lin), j(pp.l_sc), j(pp.l_st_lin), j(pp.l_sc));
      bool cir_in = (urand(rng, 0, 1) < pp.p_cir_pool);
      Pool pl0; pl0.probe = {{{1, p1 + (p2-p1)/3}, {3, (p3+L)/2}, cir_in ? Probe{2, (p2+p3)/2} : Probe{4, c_hi + (p2-c_hi)/3}}};
      g.pools.push_back(pl0);
      if (urand(rng, 0, 1) < pp.p_2pool) {
        Pool pl1; pl1.probe = {{{0, c_hi + (p1-c_hi)/2}, {4, c_hi + 2*(p2-c_hi)/3}, {5, (p3+L)/2}}};
        g.pools.push_back(pl1);
      }
    } else {
      int p1 = (int)(0.18 * L) + irand(rng, -L/80, L/80);
      int p2 = (int)(0.36 * L) + irand(rng, -L/80, L/80);
      int p3 = (int)(0.55 * L) + irand(rng, -L/80, L/80);
      g.intervals = {{cid,0,1,p1},{cid,0,p1+1,p2},{cid,0,p2+1,p3},{cid,0,p3+1,L},{cid,1,1,p2},{cid,1,p2+1,L}};
      joins = {{6, 4}, {2, 3}};
      g.sites.push_back({2, irand(rng, p2 + (p3-p2)/4, p3 - (p3-p2)/4), urand(rng, 0.3, 1.8)});
      if (urand(rng, 0, 1) < pp.p_2site)
        g.sites.push_back({3, irand(rng, p3 + (c_lo-p3)/4, c_lo - (c_lo-p3)/4), urand(rng, 0.3, 1.8)});
      g.sites.push_back({5, irand(rng, p2 + (c_lo-p2)/4, c_lo - (c_lo-p2)/4), urand(rng, 0.3, 1.8)});
      add_win(g, cid, 1, p1, j(pp.e_st_lin), j(pp.e_sc), j(pp.l_st_lin), j(pp.l_sc), j(pp.l_st_lin), j(pp.l_sc));
      add_win(g, cid, p1 + 1, p2, j(pp.e_st_cir), j(pp.e_sc), j(pp.l_st_cir), j(pp.l_sc), j(pp.l_st_cir), j(pp.l_sc));
      add_win(g, cid, p2 + 1, p3, j(pp.e_st_br), j(pp.e_sc), j(pp.l_st_br), j(pp.l_sc), j(pp.l_st_br), j(pp.l_sc));
      add_win(g, cid, p3 + 1, c_lo - 1, j(pp.e_st_br), j(pp.e_sc), j(pp.l_st_br), j(pp.l_sc), j(pp.l_st_br), j(pp.l_sc));
      add_prefix_bins(g, cid, c_lo, L, pp.pref_wins, rng, pp.e_st_br, pp.e_sc, pp.l_st_br, pp.l_sc);
      bool cir_in = (urand(rng, 0, 1) < pp.p_cir_pool);
      Pool pl0; pl0.probe = {{{2, p2 + (p3-p2)/3}, {0, p1/2}, cir_in ? Probe{1, (p1+p2)/2} : Probe{5, p2 + 2*(c_lo-p2)/3}}};
      g.pools.push_back(pl0);
      if (urand(rng, 0, 1) < pp.p_2pool) {
        Pool pl1; pl1.probe = {{{3, p3 + (c_lo-p3)/2}, {5, p2 + (c_lo-p2)/3}, {4, p1/2}}};
        g.pools.push_back(pl1);
      }
    }
  } else if (panel_id == 1) {
    auto cids = pick_chroms(rng, 2);
    int LA = irand(rng, 15, 90) * 1000000, LB = irand(rng, 15, 90) * 1000000;
    int cA1 = (int)(0.24 * LA), cA2 = cA1 + (int)(0.05 * LA);
    int cB1 = (int)(0.24 * LB), cB2 = cB1 + (int)(0.05 * LB);
    g.chromosomes.push_back({cids[0], LA, cA1, cA2, urand(rng, pp.flip_lo, pp.flip_hi)});
    g.chromosomes.push_back({cids[1], LB, cB1, cB2, urand(rng, pp.flip_lo, pp.flip_hi)});
    int a1 = (int)(0.54 * LA), a2 = (int)(0.77 * LA);
    int b1 = (int)(0.54 * LB), b2 = (int)(0.77 * LB);
    g.intervals = {
      {cids[0],0,1,a1},{cids[0],0,a1+1,a2},{cids[0],0,a2+1,LA},{cids[0],1,1,a2},{cids[0],1,a2+1,LA},
      {cids[1],0,1,b1},{cids[1],0,b1+1,b2},{cids[1],0,b2+1,LB},{cids[1],1,1,b2},{cids[1],1,b2+1,LB}
    };
    bool inv_tr = (irand(rng, 0, 1) == 1);
    joins = {{1, inv_tr ? 13 : 12}, {2, 3}};
    g.sites.push_back({6, irand(rng, b1 + (b2-b1)/4, b2 - (b2-b1)/4), urand(rng, 0.4, 1.6)});
    if (urand(rng, 0, 1) < pp.p_2site)
      g.sites.push_back({0, irand(rng, cA2 + (a1-cA2)/4, a1 - (a1-cA2)/4), urand(rng, 0.4, 1.6)});
    g.sites.push_back({3, irand(rng, cA2 + (a2-cA2)/4, a2 - (a2-cA2)/4), urand(rng, 0.4, 1.6)});
    g.sites.push_back({5, irand(rng, cB2 + (b1-cB2)/4, b1 - (b1-cB2)/4), urand(rng, 0.4, 1.6)});
    g.sites.push_back({8, irand(rng, cB2 + (b2-cB2)/4, b2 - (b2-cB2)/4), urand(rng, 0.4, 1.6)});
    add_prefix_bins(g, cids[0], 1, cA2, pp.pref_wins, rng, pp.e_st_br, pp.e_sc, pp.l_st_br, pp.l_sc);
    add_win(g, cids[0], cA2 + 1, a1, j(pp.e_st_br), j(pp.e_sc), j(pp.l_st_br), j(pp.l_sc), j(pp.l_st_br), j(pp.l_sc));
    add_win(g, cids[0], a1 + 1, a2, j(pp.e_st_cir), j(pp.e_sc), j(pp.l_st_cir), j(pp.l_sc), j(pp.l_st_cir), j(pp.l_sc));
    add_win(g, cids[0], a2 + 1, LA, j(pp.e_st_lin), j(pp.e_sc), j(pp.l_st_lin), j(pp.l_sc), j(pp.l_st_lin), j(pp.l_sc));
    add_prefix_bins(g, cids[1], 1, cB2, pp.pref_wins, rng, pp.e_st_br, pp.e_sc, pp.l_st_br, pp.l_sc);
    add_win(g, cids[1], cB2 + 1, b1, j(pp.e_st_br), j(pp.e_sc), j(pp.l_st_br), j(pp.l_sc), j(pp.l_st_br), j(pp.l_sc));
    add_win(g, cids[1], b1 + 1, b2, j(pp.e_st_br), j(pp.e_sc), j(pp.l_st_br), j(pp.l_sc), j(pp.l_st_br), j(pp.l_sc));
    add_win(g, cids[1], b2 + 1, LB, j(pp.e_st_lin), j(pp.e_sc), j(pp.l_st_lin), j(pp.l_sc), j(pp.l_st_lin), j(pp.l_sc));
    Pool pl0;
    pl0.probe[0] = {0, cA2 + (a1 - cA2) / 2};
    pl0.probe[1] = (urand(rng, 0, 1) < pp.p_cir_pool) ? Probe{1, (a1+a2)/2} : Probe{3, cA2 + (a2-cA2)/2};
    pl0.probe[2] = {2, (a2 + LA) / 2};
    g.pools.push_back(pl0);
    Pool pl1; pl1.probe = {{{6, (b1+b2)/2}, {8, (b1+b2)/2}, {7, (b2+LB)/2}}};
    g.pools.push_back(pl1);
  } else if (panel_id == 2) {
    int cid = pick_chroms(rng, 1)[0];
    int L = irand(rng, 12, 80) * 1000000;
    int c1 = (int)(0.24 * L), c2 = c1 + (int)(0.05 * L);
    g.chromosomes.push_back({cid, L, c1, c2, urand(rng, pp.flip_lo, pp.flip_hi)});
    int p1 = (int)(0.54 * L) + irand(rng, -L/80, L/80);
    int p2 = (int)(0.77 * L) + irand(rng, -L/80, L/80);
    g.intervals = {{cid,0,1,p1},{cid,0,p1+1,p2},{cid,0,p2+1,L},{cid,1,1,p1},{cid,1,p1+1,L}};
    joins = {{2, 3}};
    int arm_len = p1 - c2;
    int s_pos = irand(rng, c2 + arm_len / 4, p1 - arm_len / 4);
    g.sites.push_back({0, s_pos, urand(rng, 0.4, 1.6)});
    g.sites.push_back({3, s_pos + irand(rng, -arm_len/20, arm_len/20), urand(rng, 0.4, 1.6)});
    add_prefix_bins(g, cid, 1, c2, pp.pref_wins, rng, pp.e_st_br, pp.e_sc, pp.l_st_br, pp.l_sc);
    int mid = c2 + arm_len / 2;
    add_win(g, cid, c2 + 1, mid, j(pp.e_st_br), j(pp.e_sc), j(pp.l_st_br), j(pp.l_sc), j(pp.l_st_br), j(pp.l_sc));
    add_win(g, cid, mid + 1, p1, j(pp.e_st_br), j(pp.e_sc), j(pp.l_st_br), j(pp.l_sc), j(pp.l_st_br), j(pp.l_sc));
    add_win(g, cid, p1 + 1, p2, j(pp.e_st_cir), j(pp.e_sc), j(pp.l_st_cir), j(pp.l_sc), j(pp.l_st_cir), j(pp.l_sc));
    add_win(g, cid, p2 + 1, L, j(pp.e_st_lin), j(pp.e_sc), j(pp.l_st_lin), j(pp.l_sc), j(pp.l_st_lin), j(pp.l_sc));
    bool cir_in = (urand(rng, 0, 1) < pp.p_cir_pool);
    Pool pl0; pl0.probe = {{{0, mid + (p1-mid)/2}, cir_in ? Probe{1, (p1+p2)/2} : Probe{3, c2 + (mid-c2)/2}, {2, (p2+L)/2}}};
    g.pools.push_back(pl0);
    if (urand(rng, 0, 1) < pp.p_2pool) {
      Pool pl1; pl1.probe = {{{0, c2 + (mid-c2)/2}, {3, mid + (p1-mid)/2}, {4, (p2+L)/2}}};
      g.pools.push_back(pl1);
    }
  } else if (panel_id == 3) {
    int cid = pick_chroms(rng, 1)[0];
    int L = irand(rng, 12, 80) * 1000000;
    int c1 = (int)(0.24 * L), c2 = c1 + (int)(0.05 * L);
    g.chromosomes.push_back({cid, L, c1, c2, urand(rng, pp.flip_lo, pp.flip_hi)});
    int p1 = (int)(0.48 * L), p2 = (int)(0.68 * L), p3 = (int)(0.84 * L);
    g.intervals = {{cid,0,1,p1},{cid,0,p1+1,p2},{cid,0,p2+1,p3},{cid,0,p3+1,L},{cid,1,1,p2},{cid,1,p2+1,L}};
    bool two_iv = (irand(rng, 0, 1) == 1);
    if (two_iv) {
      if (irand(rng, 0, 1) == 0) joins = {{3, 4}, {5, 2}};
      else joins = {{3, 5}, {4, 2}};
    } else {
      joins = {{2, 3}, {4, 5}};
    }
    g.sites.push_back({0, irand(rng, c2 + (p1-c2)/4, p1 - (p1-c2)/4), urand(rng, 0.3, 1.8)});
    if (urand(rng, 0, 1) < pp.p_2site) {
      int a2 = irand(rng, c2 + (p1-c2)/6, p1 - (p1-c2)/6);
      if (a2 == g.sites.back().after) a2 += 1000;
      g.sites.push_back({0, a2, urand(rng, 0.3, 1.8)});
    }
    g.sites.push_back({4, irand(rng, c2 + (p2-c2)/4, p2 - (p2-c2)/4), urand(rng, 0.3, 1.8)});
    add_prefix_bins(g, cid, 1, c2, pp.pref_wins, rng, pp.e_st_br, pp.e_sc, pp.l_st_br, pp.l_sc);
    add_win(g, cid, c2 + 1, p1, j(pp.e_st_br), j(pp.e_sc), j(pp.l_st_br), j(pp.l_sc), j(pp.l_st_br), j(pp.l_sc));
    add_win(g, cid, p1 + 1, p2, j(pp.e_st_cir), j(pp.e_sc), j(pp.l_st_cir), j(pp.l_sc), j(pp.l_st_cir), j(pp.l_sc));
    add_win(g, cid, p2 + 1, p3, j(pp.e_st_cir), j(pp.e_sc), j(pp.l_st_cir), j(pp.l_sc), j(pp.l_st_cir), j(pp.l_sc));
    add_win(g, cid, p3 + 1, L, j(pp.e_st_lin), j(pp.e_sc), j(pp.l_st_lin), j(pp.l_sc), j(pp.l_st_lin), j(pp.l_sc));
    Pool pl0; pl0.probe = {{{0, c2 + 2*(p1-c2)/3}, {1, (p1+p2)/2}, {3, (p3+L)/2}}};
    g.pools.push_back(pl0);
    if (urand(rng, 0, 1) < pp.p_2pool) {
      Pool pl1; pl1.probe = {{{4, c2 + 2*(p2-c2)/3}, {0, c2 + (p1-c2)/3}, {5, (p3+L)/2}}};
      g.pools.push_back(pl1);
    }
  } else if (panel_id == 4) {
    int C = irand(rng, 3, 5);
    auto cids = pick_chroms(rng, C);
    for (int ci = 0; ci < C; ++ci) {
      int cid = cids[ci];
      int L = irand(rng, 12, 70) * 1000000;
      int c1 = (int)(0.24 * L), c2 = c1 + (int)(0.05 * L);
      g.chromosomes.push_back({cid, L, c1, c2, urand(rng, pp.flip_lo, pp.flip_hi)});
      int b = (int)g.intervals.size();
      int p1 = (int)(0.54 * L), p2 = (int)(0.77 * L);
      g.intervals.push_back({cid, 0, 1, p1});
      g.intervals.push_back({cid, 0, p1 + 1, p2});
      g.intervals.push_back({cid, 0, p2 + 1, L});
      g.intervals.push_back({cid, 1, 1, p1});
      g.intervals.push_back({cid, 1, p1 + 1, L});
      joins.push_back({2 * (b + 1), 2 * (b + 1) + 1});
      g.sites.push_back({b + 0, irand(rng, c2 + (p1-c2)/4, p1 - (p1-c2)/4), urand(rng, 0.3, 1.8)});
      g.sites.push_back({b + 3, irand(rng, c2 + (p1-c2)/4, p1 - (p1-c2)/4), urand(rng, 0.3, 1.8)});
      add_prefix_bins(g, cid, 1, c2, pp.pref_wins, rng, pp.e_st_br, pp.e_sc, pp.l_st_br, pp.l_sc);
      add_win(g, cid, c2 + 1, p1, j(pp.e_st_br), j(pp.e_sc), j(pp.l_st_br), j(pp.l_sc), j(pp.l_st_br), j(pp.l_sc));
      add_win(g, cid, p1 + 1, p2, j(pp.e_st_cir), j(pp.e_sc), j(pp.l_st_cir), j(pp.l_sc), j(pp.l_st_cir), j(pp.l_sc));
      add_win(g, cid, p2 + 1, L, j(pp.e_st_lin), j(pp.e_sc), j(pp.l_st_lin), j(pp.l_sc), j(pp.l_st_lin), j(pp.l_sc));
      Pool pl;
      if (urand(rng, 0, 1) < pp.p_cir_pool)
        pl.probe = {{{b + 0, c2 + 2*(p1-c2)/3}, {b + 1, (p1+p2)/2}, {b + 4, (p2+L)/2}}};
      else
        pl.probe = {{{b + 0, c2 + 2*(p1-c2)/3}, {b + 2, (p2+L)/2}, {b + 3, c2 + 2*(p1-c2)/3}}};
      g.pools.push_back(pl);
    }
  } else if (panel_id == 5) {
    auto cids = pick_chroms(rng, 2);
    int LA = irand(rng, 15, 80) * 1000000, LB = irand(rng, 15, 80) * 1000000;
    int cA1 = (int)(0.24 * LA), cA2 = cA1 + (int)(0.05 * LA);
    int cB1 = (int)(0.24 * LB), cB2 = cB1 + (int)(0.05 * LB);
    g.chromosomes.push_back({cids[0], LA, cA1, cA2, urand(rng, pp.flip_lo, pp.flip_hi)});
    g.chromosomes.push_back({cids[1], LB, cB1, cB2, urand(rng, pp.flip_lo, pp.flip_hi)});
    int a1 = (int)(0.52 * LA), a2 = (int)(0.76 * LA);
    int b1 = (int)(0.52 * LB), b2 = (int)(0.76 * LB);
    g.intervals = {
      {cids[0],0,1,a1},{cids[0],0,a1+1,a2},{cids[0],0,a2+1,LA},{cids[0],1,1,a2},{cids[0],1,a2+1,LA},
      {cids[1],0,1,b1},{cids[1],0,b1+1,b2},{cids[1],0,b2+1,LB},{cids[1],1,1,b1},{cids[1],1,b1+1,b2},{cids[1],1,b2+1,LB}
    };
    joins = {{1, 13}, {2, 3}, {18, 19}};
    g.sites.push_back({0, irand(rng, cA2 + (a1-cA2)/6, a1 - (a1-cA2)/4), urand(rng, 0.4, 1.6)});
    g.sites.push_back({3, irand(rng, cA2 + (a2-cA2)/4, a2 - (a2-cA2)/4), urand(rng, 0.4, 1.6)});
    g.sites.push_back({5, irand(rng, cB2 + (b1-cB2)/4, b1 - (b1-cB2)/4), urand(rng, 0.4, 1.6)});
    g.sites.push_back({8, irand(rng, cB2 + (b1-cB2)/4, b1 - (b1-cB2)/4), urand(rng, 0.4, 1.6)});
    add_prefix_bins(g, cids[0], 1, cA2, pp.pref_wins, rng, pp.e_st_br, pp.e_sc, pp.l_st_br, pp.l_sc);
    add_win(g, cids[0], cA2 + 1, a1, j(pp.e_st_br), j(pp.e_sc), j(pp.l_st_br), j(pp.l_sc), j(pp.l_st_br), j(pp.l_sc));
    add_win(g, cids[0], a1 + 1, a2, j(pp.e_st_cir), j(pp.e_sc), j(pp.l_st_cir), j(pp.l_sc), j(pp.l_st_cir), j(pp.l_sc));
    add_win(g, cids[0], a2 + 1, LA, j(pp.e_st_lin), j(pp.e_sc), j(pp.l_st_lin), j(pp.l_sc), j(pp.l_st_lin), j(pp.l_sc));
    add_prefix_bins(g, cids[1], 1, cB2, pp.pref_wins, rng, pp.e_st_br, pp.e_sc, pp.l_st_br, pp.l_sc);
    add_win(g, cids[1], cB2 + 1, b1, j(pp.e_st_br), j(pp.e_sc), j(pp.l_st_br), j(pp.l_sc), j(pp.l_st_br), j(pp.l_sc));
    add_win(g, cids[1], b1 + 1, b2, j(pp.e_st_cir), j(pp.e_sc), j(pp.l_st_cir), j(pp.l_sc), j(pp.l_st_cir), j(pp.l_sc));
    add_win(g, cids[1], b2 + 1, LB, j(pp.e_st_lin), j(pp.e_sc), j(pp.l_st_lin), j(pp.l_sc), j(pp.l_st_lin), j(pp.l_sc));
    Pool pl0;
    pl0.probe = {{{0, cA2 + 2*(a1-cA2)/3}, (urand(rng,0,1) < pp.p_cir_pool) ? Probe{1,(a1+a2)/2} : Probe{3,cA2+(a2-cA2)/2}, {4, (a2+LA)/2}}};
    g.pools.push_back(pl0);
    Pool pl1;
    pl1.probe = {{{6, (b1+b2)/2}, (urand(rng,0,1) < pp.p_cir_pool) ? Probe{9,(b1+b2)/2} : Probe{8,cB2+(b1-cB2)/2}, {7, (b2+LB)/2}}};
    g.pools.push_back(pl1);
  } else if (panel_id == 6) {
    int cid = pick_chroms(rng, 1)[0];
    int L = irand(rng, 12, 80) * 1000000;
    int c1 = (int)(0.24 * L), c2 = c1 + (int)(0.05 * L);
    g.chromosomes.push_back({cid, L, c1, c2, urand(rng, pp.flip_lo, pp.flip_hi)});
    int p1 = (int)(0.58 * L), p2 = (int)(0.78 * L);
    g.intervals = {{cid,0,1,p1},{cid,0,p1+1,p2},{cid,0,p2+1,L},{cid,1,1,p1},{cid,1,p1+1,L}};
    joins = {{2, 3}};
    int arm_len = p1 - c2;
    int s0 = (urand(rng, 0, 1) < 0.04) ? c2 : irand(rng, c2 + arm_len / 12, c2 + arm_len / 4);
    int s1 = irand(rng, c2 + arm_len / 12, c2 + arm_len / 4);
    g.sites.push_back({0, s0, urand(rng, 0.5, 1.5)});
    g.sites.push_back({3, s1, urand(rng, 0.5, 1.5)});
    add_prefix_bins(g, cid, 1, c2, pp.pref_wins, rng, pp.e_st_br, pp.e_sc, pp.l_st_br, pp.l_sc);
    int w1 = c2 + arm_len / 10, w2 = c2 + arm_len / 3;
    add_win(g, cid, c2 + 1, w1, j(pp.e_st_br), j(pp.e_sc), j(pp.l_st_br), j(pp.l_sc), j(pp.l_st_br), j(pp.l_sc));
    add_win(g, cid, w1 + 1, w2, j(pp.e_st_br), j(pp.e_sc), j(pp.l_st_br), j(pp.l_sc), j(pp.l_st_br), j(pp.l_sc));
    add_win(g, cid, w2 + 1, p1, j(pp.e_st_br), j(pp.e_sc), j(pp.l_st_br), j(pp.l_sc), j(pp.l_st_br), j(pp.l_sc));
    add_win(g, cid, p1 + 1, p2, j(pp.e_st_cir), j(pp.e_sc), j(pp.l_st_cir), j(pp.l_sc), j(pp.l_st_cir), j(pp.l_sc));
    add_win(g, cid, p2 + 1, L, j(pp.e_st_lin), j(pp.e_sc), j(pp.l_st_lin), j(pp.l_sc), j(pp.l_st_lin), j(pp.l_sc));
    bool cir_in = (urand(rng, 0, 1) < pp.p_cir_pool);
    Pool pl0; pl0.probe = {{{0, c2 + 3*arm_len/4}, cir_in ? Probe{1,(p1+p2)/2} : Probe{3,c2+arm_len/4}, {2, (p2+L)/2}}};
    g.pools.push_back(pl0);
    if (urand(rng, 0, 1) < pp.p_2pool) {
      Pool pl1; pl1.probe = {{{0, c2 + arm_len/20}, {3, c2 + 3*arm_len/4}, {4, (p2+L)/2}}};
      g.pools.push_back(pl1);
    }
  } else {
    int cid = pick_chroms(rng, 1)[0];
    int L = irand(rng, 12, 80) * 1000000;
    int c1 = (int)(0.24 * L), c2 = c1 + (int)(0.05 * L);
    g.chromosomes.push_back({cid, L, c1, c2, urand(rng, pp.flip_lo, pp.flip_hi)});
    int p1 = (int)(0.54 * L), p2 = (int)(0.77 * L);
    g.intervals = {{cid,0,1,p1},{cid,0,p1+1,p2},{cid,0,p2+1,L},{cid,1,1,p1},{cid,1,p1+1,L}};
    joins = {{2, 3}};
    int arm_len = p1 - c2;
    g.sites.push_back({0, irand(rng, c2 + arm_len/4, p1 - arm_len/4), urand(rng, 0.3, 1.8)});
    if (urand(rng, 0, 1) < pp.p_2site) {
      int a2 = irand(rng, c2 + arm_len/6, p1 - arm_len/6);
      if (a2 == g.sites.back().after) a2 += 1000;
      g.sites.push_back({0, a2, urand(rng, 0.3, 1.8)});
    }
    g.sites.push_back({3, irand(rng, c2 + arm_len/4, p1 - arm_len/4), urand(rng, 0.3, 1.8)});
    if (urand(rng, 0, 1) < pp.p_2site) {
      int a2 = irand(rng, c2 + arm_len/6, p1 - arm_len/6);
      if (a2 == g.sites.back().after) a2 += 1000;
      g.sites.push_back({3, a2, urand(rng, 0.3, 1.8)});
    }
    add_prefix_bins(g, cid, 1, c2, pp.pref_wins, rng, pp.e_st_br, pp.e_sc, pp.l_st_br, pp.l_sc);
    int mid = c2 + arm_len / 2;
    add_win(g, cid, c2 + 1, mid, j(pp.e_st_br), j(pp.e_sc), j(pp.l_st_br), j(pp.l_sc), j(pp.l_st_br), j(pp.l_sc));
    add_win(g, cid, mid + 1, p1, j(pp.e_st_br), j(pp.e_sc), j(pp.l_st_br), j(pp.l_sc), j(pp.l_st_br), j(pp.l_sc));
    add_win(g, cid, p1 + 1, p2, j(pp.e_st_cir), j(pp.e_sc), j(pp.l_st_cir), j(pp.l_sc), j(pp.l_st_cir), j(pp.l_sc));
    add_win(g, cid, p2 + 1, L, j(pp.e_st_lin), j(pp.e_sc), j(pp.l_st_lin), j(pp.l_sc), j(pp.l_st_lin), j(pp.l_sc));
    bool cir_in = (urand(rng, 0, 1) < pp.p_cir_pool);
    Pool pl0; pl0.probe = {{{0, c2 + 3*arm_len/4}, cir_in ? Probe{1,(p1+p2)/2} : Probe{3,c2+arm_len/4}, {2, (p2+L)/2}}};
    g.pools.push_back(pl0);
    if (urand(rng, 0, 1) < pp.p_2pool) {
      Pool pl1; pl1.probe = {{{3, c2 + 3*arm_len/4}, {0, c2 + arm_len/4}, {4, (p2+L)/2}}};
      g.pools.push_back(pl1);
    }
  }
  finalize_call(rng, rec);
  return rec;
}

// ===================== Subprocess Execution with RLIMIT & Timeout =====================

struct ExecResult {
  bool ok = false;
  bool timed_out = false;
  int exit_code = -1;
  int term_sig = 0;
  double wall_sec = 0.0;
  string stdout_data;
  string err_msg;
};

static ExecResult run_candidate(const string& exe_path, const string& empty_cwd,
                                const string& stdin_data, double timeout_sec = 100.0) {
  ExecResult res;
  int in_pipe[2], out_pipe[2];
  if (pipe(in_pipe) != 0 || pipe(out_pipe) != 0) {
    res.err_msg = "pipe() failed";
    return res;
  }

  auto t0 = chrono::steady_clock::now();
  pid_t pid = fork();
  if (pid < 0) {
    close(in_pipe[0]); close(in_pipe[1]);
    close(out_pipe[0]); close(out_pipe[1]);
    res.err_msg = "fork() failed";
    return res;
  }

  if (pid == 0) {
    // Child process
    dup2(in_pipe[0], STDIN_FILENO);
    dup2(out_pipe[1], STDOUT_FILENO);
    int devnull = open("/dev/null", O_WRONLY);
    if (devnull >= 0) { dup2(devnull, STDERR_FILENO); close(devnull); }
    close(in_pipe[0]); close(in_pipe[1]);
    close(out_pipe[0]); close(out_pipe[1]);
    if (chdir(empty_cwd.c_str()) != 0) _exit(126);

    struct rlimit rl_as;
    rl_as.rlim_cur = rl_as.rlim_max = 2ULL * 1024ULL * 1024ULL * 1024ULL; // 2 GiB
    setrlimit(RLIMIT_AS, &rl_as);

    struct rlimit rl_fs;
    rl_fs.rlim_cur = rl_fs.rlim_max = 256ULL * 1024ULL * 1024ULL; // 256 MiB
    setrlimit(RLIMIT_FSIZE, &rl_fs);

    char* argv[] = {const_cast<char*>(exe_path.c_str()), nullptr};
    execv(exe_path.c_str(), argv);
    _exit(127);
  }

  // Parent process
  close(in_pipe[0]);
  close(out_pipe[1]);

  // Writer thread feeds stdin_data while parent polls stdout + checks wall timeout
  signal(SIGPIPE, SIG_IGN);
  thread writer([&]() {
    const char* ptr = stdin_data.data();
    size_t rem = stdin_data.size();
    while (rem > 0) {
      ssize_t n = write(in_pipe[1], ptr, min<size_t>(rem, 65536));
      if (n <= 0) break;
      ptr += n;
      rem -= (size_t)n;
    }
    close(in_pipe[1]);
  });

  fcntl(out_pipe[0], F_SETFL, O_NONBLOCK);
  string out_buf;
  out_buf.reserve(stdin_data.size());
  char chunk[65536];
  bool eof = false;

  while (!eof) {
    double elapsed = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    double rem_ms = (timeout_sec - elapsed) * 1000.0;
    if (rem_ms <= 0.0) {
      res.timed_out = true;
      kill(pid, SIGKILL);
      break;
    }
    struct pollfd pfd;
    pfd.fd = out_pipe[0];
    pfd.events = POLLIN;
    int pr = poll(&pfd, 1, (int)min(rem_ms, 200.0));
    if (pr > 0) {
      while (true) {
        ssize_t n = read(out_pipe[0], chunk, sizeof(chunk));
        if (n > 0) {
          out_buf.append(chunk, (size_t)n);
          if (out_buf.size() > 512ULL * 1024ULL * 1024ULL) {
            res.err_msg = "stdout exceeded 512 MiB safety cap";
            kill(pid, SIGKILL);
            eof = true;
            break;
          }
        } else if (n == 0) {
          eof = true;
          break;
        } else {
          if (errno == EAGAIN || errno == EWOULDBLOCK) break;
          eof = true;
          break;
        }
      }
    }
  }
  close(out_pipe[0]);

  // Wait for child with remaining timeout
  int status = 0;
  while (true) {
    pid_t w = waitpid(pid, &status, WNOHANG);
    if (w == pid) break;
    double elapsed = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    if (elapsed >= timeout_sec) {
      res.timed_out = true;
      kill(pid, SIGKILL);
      waitpid(pid, &status, 0);
      break;
    }
    usleep(5000);
  }
  if (writer.joinable()) writer.join();

  res.wall_sec = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
  res.stdout_data.swap(out_buf);
  if (res.timed_out) {
    res.err_msg = "timeout exceeded (" + to_string((int)timeout_sec) + "s)";
    return res;
  }
  if (WIFSIGNALED(status)) {
    res.term_sig = WTERMSIG(status);
    res.err_msg = "terminated by signal " + to_string(res.term_sig);
    return res;
  }
  if (WIFEXITED(status)) {
    res.exit_code = WEXITSTATUS(status);
    if (res.exit_code != 0) {
      res.err_msg = "non-zero exit code " + to_string(res.exit_code);
      return res;
    }
  }
  if (!res.err_msg.empty()) return res;
  res.ok = true;
  return res;
}

// ===================== Parsing, Conservation & Scoring =====================

struct EvalSummary {
  bool valid_and_conserved = false;
  string error_detail;
  double max_row_sum_err = 0.0;
  double max_cons_err = 0.0;
  array<double, 5> mean_loss = {1e9, 1e9, 1e9, 1e9, 1e9};
};

// Fast line-by-line parser & validator
static EvalSummary parse_and_score(const vector<CallRecord>& calls, const string& stdout_data, bool compute_scores) {
  EvalSummary es;
  const char* p = stdout_data.data();
  const char* end = p + stdout_data.size();

  auto read_line = [&](vector<double>& vals) -> bool {
    if (p >= end) return false;
    const char* nl = (const char*)memchr(p, '\n', (size_t)(end - p));
    const char* line_end = nl ? nl : end;
    vals.clear();
    const char* cur = p;
    while (cur < line_end) {
      while (cur < line_end && (*cur == ' ' || *cur == '\t' || *cur == '\r')) ++cur;
      if (cur >= line_end) break;
      char* nxt = nullptr;
      double v = strtod(cur, &nxt);
      if (nxt == cur) return false; // malformed non-numeric token
      vals.push_back(v);
      cur = nxt;
    }
    p = nl ? (nl + 1) : end;
    return true;
  };

  vector<double> row;
  array<double, 5> loss_acc = {0, 0, 0, 0, 0};
  int n_calls = (int)calls.size();

  for (int ci = 0; ci < n_calls; ++ci) {
    const auto& rec = calls[ci];
    const auto& g = rec.g;
    int P = (int)g.paths.size();
    int C = (int)g.chromosomes.size();
    int W = (int)g.windows.size();
    int M = (int)g.pools.size();

    vector<vector<double>> pred(P + C);
    for (int ri = 0; ri < P + C; ++ri) {
      if (!read_line(row)) {
        es.error_detail = "call " + to_string(ci) + " row " + to_string(ri) + ": premature EOF or malformed token";
        return es;
      }
      int exp_len = rec.expected_row_lens[ri];
      if ((int)row.size() != exp_len) {
        es.error_detail = "call " + to_string(ci) + " row " + to_string(ri) +
                          ": expected " + to_string(exp_len) + " entries, got " + to_string(row.size());
        return es;
      }
      double s = 0.0;
      for (double v : row) {
        if (!isfinite(v) || v < 0.0 || v > 1.0) {
          es.error_detail = "call " + to_string(ci) + " row " + to_string(ri) + ": value out of [0,1] or non-finite";
          return es;
        }
        s += v;
      }
      double rerr = fabs(s - 1.0);
      if (rerr > es.max_row_sum_err) es.max_row_sum_err = rerr;
      if (rerr > 1e-7) {
        es.error_detail = "call " + to_string(ci) + " row " + to_string(ri) + ": row sum error " + to_string(rerr) + " > 1e-7";
        return es;
      }
      pred[ri] = row;
    }

    // Exact marker conservation check
    vector<double> xm(M), ym(M), zm(M), s1_err(M);
    double sum_x2 = 0.0, sum_x_ymz = 0.0;
    for (int m = 0; m < M; ++m) {
      double s1 = 0.0, s2 = 0.0, s3 = 0.0;
      for (int r = 0; r < 3; ++r) {
        auto [pid, pi] = rec.pool_refs[m][r];
        const auto& pm = rec.pms[pid];
        const auto& pr = pred[pid];
        for (int st = 0; st < pm.n_states; ++st) {
          double w = pr[st];
          if (w == 0.0) continue;
          const auto& cnt = pm.probe_cnt[pi * pm.n_states + st];
          s1 += w * cnt[0];
          s2 += w * cnt[1];
          s3 += w * cnt[2];
        }
      }
      double E = g.pools[m].early;
      double U = g.pools[m].slot[0];
      double V = g.pools[m].slot[1];
      s1_err[m] = fabs(s1 - E);
      xm[m] = V - U;
      ym[m] = 2.0 * s1 - s2 - U;
      zm[m] = s3 - V;
      sum_x2 += xm[m] * xm[m];
      sum_x_ymz += xm[m] * (ym[m] - zm[m]);
    }
    double a = (sum_x2 == 0.0) ? 0.0 : max(0.0, min(1.0, sum_x_ymz / (2.0 * sum_x2)));
    for (int m = 0; m < M; ++m) {
      double e1 = s1_err[m];
      double e2 = fabs(ym[m] - a * xm[m]);
      double e3 = fabs(zm[m] + a * xm[m]);
      double em = max({e1, e2, e3});
      if (em > es.max_cons_err) es.max_cons_err = em;
      if (em > 1e-6) {
        es.error_detail = "call " + to_string(ci) + " pool " + to_string(m) +
                          ": conservation residual " + to_string(em) + " > 1e-6";
        return es;
      }
    }

    if (compute_scores) {
      double sb = 0, sl = 0, sc = 0;
      int cb = 0, cl = 0, cc = 0;
      vector<array<array<double, 2>, 3>> d_pred(W, {{{0, 0}, {0, 0}, {0, 0}}});
      for (int pid = 0; pid < P; ++pid) {
        const auto& pm = rec.pms[pid];
        const auto& pr = pred[pid];
        double loss = 0.0;
        int truth = rec.path_state[pid];
        for (int st = 0; st < pm.n_states; ++st) {
          double diff = pr[st] - (st == truth ? 1.0 : 0.0);
          loss += diff * diff;
        }
        if (pm.cls == 0) { sb += loss; cb++; }
        else if (pm.cls == 1) { sl += loss; cl++; }
        else { sc += loss; cc++; }
        for (int wi = 0; wi < (int)pm.win_ids.size(); ++wi) {
          int w = pm.win_ids[wi];
          for (int st = 0; st < pm.n_states; ++st) {
            double wt = pr[st];
            if (wt == 0.0) continue;
            const double* ptr = &pm.win_contrib[(wi * pm.n_states + st) * 6];
            for (int t = 0; t < 3; ++t) for (int h = 0; h < 2; ++h) d_pred[w][t][h] += wt * ptr[t * 2 + h];
          }
        }
      }
      double sph = 0.0;
      for (int c = 0; c < C; ++c) {
        int truth = rec.phase_pair[c];
        for (int i = 0; i < 4; ++i) {
          double diff = pred[P + c][i] - (i == truth ? 1.0 : 0.0);
          sph += diff * diff;
        }
      }
      double sdos = 0.0;
      static const double inv2t[3] = {0.5, 0.25, 0.125};
      for (int w = 0; w < W; ++w)
        for (int t = 0; t < 3; ++t)
          for (int h = 0; h < 2; ++h) {
            double diff = (d_pred[w][t][h] - rec.d_true[w][t][h]) * inv2t[t];
            sdos += diff * diff;
          }
      loss_acc[0] += sb / cb;
      loss_acc[1] += sl / cl;
      loss_acc[2] += sc / cc;
      loss_acc[3] += sph / C;
      loss_acc[4] += sdos / (6.0 * W);
    }
  }

  // Ensure no extra non-whitespace stdout after expected rows!
  while (p < end) {
    if (*p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') {
      es.error_detail = "extra unexpected stdout after last expected row";
      return es;
    }
    ++p;
  }

  es.valid_and_conserved = true;
  if (compute_scores) {
    for (int k = 0; k < 5; ++k) es.mean_loss[k] = loss_acc[k] / n_calls;
  }
  return es;
}

// ===================== JSON Reporting =====================

struct CaseResult {
  string family;
  string id;
  bool pass;
  string detail;
  double value = 0.0;
  double limit = 0.0;
  bool has_metric = false;
};

static string json_escape(const string& s) {
  string out;
  for (char c : s) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else out += c;
  }
  return out;
}

static void write_outputs(const string& results_path, const string& reward_path,
                          const vector<CaseResult>& cases) {
  int total = (int)cases.size();
  int pass = 0, fail = 0;
  map<string, array<int, 3>> fam; // total, pass, fail
  for (const auto& c : cases) {
    fam[c.family][0]++;
    if (c.pass) { pass++; fam[c.family][1]++; }
    else { fail++; fam[c.family][2]++; }
  }

  ofstream jf(results_path);
  jf << fixed << setprecision(10);
  jf << "{\n";
  jf << "  \"counts\": {\"total\": " << total << ", \"pass\": " << pass << ", \"fail\": " << fail << "},\n";
  jf << "  \"families\": {\n";
  size_t fi = 0;
  for (const auto& [fk, fv] : fam) {
    jf << "    \"" << json_escape(fk) << "\": {\"total\": " << fv[0]
       << ", \"pass\": " << fv[1] << ", \"fail\": " << fv[2] << "}";
    if (++fi < fam.size()) jf << ",";
    jf << "\n";
  }
  jf << "  },\n";
  jf << "  \"cases\": [\n";
  for (size_t i = 0; i < cases.size(); ++i) {
    const auto& c = cases[i];
    jf << "    {\"family\": \"" << json_escape(c.family) << "\", \"id\": \"" << json_escape(c.id)
       << "\", \"pass\": " << (c.pass ? "true" : "false");
    if (c.has_metric) {
      jf << ", \"value\": " << c.value << ", \"limit\": " << c.limit;
    }
    jf << ", \"detail\": \"" << json_escape(c.detail) << "\"}";
    if (i + 1 < cases.size()) jf << ",";
    jf << "\n";
  }
  jf << "  ]\n}\n";
  jf.close();

  ofstream rf(reward_path);
  rf << ((fail == 0 && total > 0) ? "1.0\n" : "0.0\n");
  rf.close();
}

} // namespace verifier

int main(int argc, char** argv) {
  using namespace verifier;
  if (argc < 5) {
    cerr << "Usage: grader <candidate_exe> <empty_cwd> <results_json> <reward_txt>\n";
    return 2;
  }
  string exe_path = argv[1];
  string empty_cwd = argv[2];
  string results_path = argv[3];
  string reward_path = argv[4];

  auto t_all0 = chrono::steady_clock::now();
  vector<CaseResult> cases;
  // Build & integrity checks were verified by test.sh before invoking grader
  cases.push_back({"build_and_integrity", "files_regular_and_size_ok", true, "genome.cpp, main.cpp, path.hpp regular <= 1 MiB"});
  cases.push_back({"build_and_integrity", "driver_and_header_byte_identical", true, "main.cpp and path.hpp match clean reference"});
  cases.push_back({"build_and_integrity", "candidate_build_ok", true, "g++ -O3 -std=c++17 succeeded within 120s"});

  static const array<string, 5> METRIC_NAMES = {"bridge", "linear", "circle", "phase_pair", "dosage"};

  // 1. Boundary panel (10 calls, unscored, validity + conservation mandatory)
  {
    auto bcalls = build_boundary_calls();
    ostringstream oss;
    oss << setprecision(17) << bcalls.size() << '\n';
    for (const auto& rec : bcalls) serialize_call(oss, rec);
    auto er = run_candidate(exe_path, empty_cwd, oss.str(), 100.0);
    if (!er.ok) {
      cases.push_back({"boundary_10", "exec_valid_conserved", false, "exec failed: " + er.err_msg});
      cerr << "[FAIL] boundary_10: " << er.err_msg << "\n";
    } else {
      auto es = parse_and_score(bcalls, er.stdout_data, false);
      ostringstream det;
      det << setprecision(3) << "wall=" << er.wall_sec << "s max_row_err=" << es.max_row_sum_err
          << " max_cons_err=" << es.max_cons_err;
      if (!es.valid_and_conserved) det << " err=" << es.error_detail;
      cases.push_back({"boundary_10", "exec_valid_conserved", es.valid_and_conserved, det.str()});
      cerr << (es.valid_and_conserved ? "[PASS] " : "[FAIL] ") << "boundary_10: " << det.str() << "\n";
    }
  }

  // 2. Ten scored panels (144,000 calls total + repeat of translocation_relay)
  array<double, 5> pooled_sum = {0, 0, 0, 0, 0};
  bool all_panels_valid = true;

  for (int pid = 0; pid < 10; ++pid) {
    const auto& ps = PANELS[pid];
    mt19937_64 rng(ps.seed);
    vector<CallRecord> calls;
    calls.reserve(ps.n_calls);
    ostringstream oss;
    oss << setprecision(17) << ps.n_calls << '\n';
    for (int i = 0; i < ps.n_calls; ++i) {
      calls.push_back(gen_panel_call(pid, rng));
      serialize_call(oss, calls.back());
    }
    string payload = oss.str();

    auto er = run_candidate(exe_path, empty_cwd, payload, 100.0);
    if (!er.ok) {
      all_panels_valid = false;
      cases.push_back({ps.key, "exec_valid_conserved", false, "exec failed: " + er.err_msg});
      for (int k = 0; k < 5; ++k)
        cases.push_back({ps.key, "sla_" + METRIC_NAMES[k], false, "skipped due to exec failure", 1e9, ps.ceil[k], true});
      if (pid == 1)
        cases.push_back({ps.key, "repeat_byte_identical", false, "skipped due to exec failure"});
      cerr << "[FAIL] " << ps.name << ": " << er.err_msg << "\n";
      continue;
    }

    auto es = parse_and_score(calls, er.stdout_data, true);
    ostringstream det;
    det << setprecision(3) << "calls=" << ps.n_calls << " wall=" << er.wall_sec
        << "s max_row_err=" << es.max_row_sum_err << " max_cons_err=" << es.max_cons_err;
    if (!es.valid_and_conserved) det << " err=" << es.error_detail;
    cases.push_back({ps.key, "exec_valid_conserved", es.valid_and_conserved, det.str()});

    if (!es.valid_and_conserved) {
      all_panels_valid = false;
      for (int k = 0; k < 5; ++k)
        cases.push_back({ps.key, "sla_" + METRIC_NAMES[k], false, "invalid/non-conserved output", 1e9, ps.ceil[k], true});
      if (pid == 1)
        cases.push_back({ps.key, "repeat_byte_identical", false, "run 1 invalid"});
      cerr << "[FAIL] " << ps.name << ": " << det.str() << "\n";
      continue;
    }

    cerr << fixed << setprecision(2) << setw(21) << ps.name
         << " | wall=" << setw(5) << er.wall_sec << "s | cons=" << scientific << setprecision(1) << es.max_cons_err << fixed << setprecision(2);
    for (int k = 0; k < 5; ++k) {
      double val = es.mean_loss[k];
      double lim = ps.ceil[k];
      pooled_sum[k] += val;
      bool ok = (val <= lim);
      double hr = (lim - val) / lim * 100.0;
      ostringstream mdet;
      mdet << fixed << setprecision(8) << val << " <= " << lim << " (headroom=" << setprecision(2) << hr << "%)";
      cases.push_back({ps.key, "sla_" + METRIC_NAMES[k], ok, mdet.str(), val, lim, true});
      cerr << " | " << (ok ? "" : "!") << setw(6) << hr << "%";
    }
    cerr << "\n";

    // Byte-identical repeat check for Translocation relay (pid == 1)
    if (pid == 1) {
      auto er2 = run_candidate(exe_path, empty_cwd, payload, 100.0);
      bool rep_ok = er2.ok && (er2.stdout_data == er.stdout_data);
      ostringstream rdet;
      if (!er2.ok) rdet << "repeat exec failed: " << er2.err_msg;
      else if (rep_ok) rdet << "byte-identical (" << er2.stdout_data.size() << " bytes, wall=" << fixed << setprecision(2) << er2.wall_sec << "s)";
      else rdet << "stdout mismatch between fresh runs (len1=" << er.stdout_data.size() << ", len2=" << er2.stdout_data.size() << ")";
      cases.push_back({ps.key, "repeat_byte_identical", rep_ok, rdet.str()});
      cerr << (rep_ok ? "[PASS] " : "[FAIL] ") << "translocation_relay repeat: " << rdet.str() << "\n";
    }
  }

  // 3. Pooled SLA (unweighted average across the 10 scored panels)
  cerr << fixed << setprecision(2) << setw(21) << "POOLED" << " |                          ";
  for (int k = 0; k < 5; ++k) {
    if (!all_panels_valid) {
      cases.push_back({"pooled_sla", "pooled_" + METRIC_NAMES[k], false, "panel failure prevented pooled score", 1e9, POOLED_CEIL[k], true});
      cerr << " |   FAIL ";
    } else {
      double val = pooled_sum[k] / 10.0;
      double lim = POOLED_CEIL[k];
      bool ok = (val <= lim);
      double hr = (lim - val) / lim * 100.0;
      ostringstream mdet;
      mdet << fixed << setprecision(8) << val << " <= " << lim << " (headroom=" << setprecision(2) << hr << "%)";
      cases.push_back({"pooled_sla", "pooled_" + METRIC_NAMES[k], ok, mdet.str(), val, lim, true});
      cerr << " | " << (ok ? "" : "!") << setw(6) << hr << "%";
    }
  }
  cerr << "\n";

  double total_sec = chrono::duration<double>(chrono::steady_clock::now() - t_all0).count();
  cerr << "Total verifier elapsed: " << fixed << setprecision(2) << total_sec << "s\n";

  write_outputs(results_path, reward_path, cases);
  return 0;
}
