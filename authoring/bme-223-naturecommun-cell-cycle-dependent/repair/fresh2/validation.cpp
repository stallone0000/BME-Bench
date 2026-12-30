#include <bits/stdc++.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include "clean_path.hpp"

using namespace std;

namespace {

constexpr int PANELS = 10;
constexpr int SCORED_CALLS[PANELS] = {18000,9000,27000,18000,9000,18000,18000,9000,9000,9000};
constexpr double PANEL_WALL_LIMIT_SEC = 100.0;
constexpr double ROW_SUM_TOL = 1e-7;
constexpr double CONS_TOL = 1e-6;
constexpr uint64_t RLIMIT_AS_BYTES = 2ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr uint64_t RLIMIT_FSIZE_BYTES = 256ULL * 1024ULL * 1024ULL;

// Inclusive upper limits from CONTRACT.md (zero slack)
// Rows: 0=Pooled, 1=Inversions, 2=Translocation relay, 3=Homolog cancellation,
//       4=Circles, 5=Multiple chromosomes, 6=Mixed, then the four stress panels in SCOPE_KEYS order
// Cols: 0=Bridge, 1=Linear, 2=Circle, 3=Phase pair, 4=Dosage
static const double CEILINGS[PANELS+1][5] = {
  {0.54067533, 0.11035704, 0.31856684, 0.22171702, 0.00376897},
  {0.50363638, 0.07232148, 0.27355361, 0.16196355, 0.00271506},
  {0.53624797, 0.11310441, 0.26278038, 0.12926807, 0.00298400},
  {0.40528759, 0.04432721, 0.21161115, 0.27373927, 0.00138769},
  {0.54292234, 0.08486858, 0.29630334, 0.12628120, 0.00333335},
  {0.48983057, 0.08867801, 0.24524052, 0.17752229, 0.00181054},
  {0.47633784, 0.09105636, 0.17347130, 0.17756922, 0.00136069},
  {0.30622789, 0.07124491, 0.27699637, 0.20842250, 0.00212899},
  {0.81360620, 0.16057922, 0.61842571, 0.26385494, 0.00888080},
  {0.74855600, 0.18459254, 0.38689330, 0.33017974, 0.00763462},
  {0.58410055, 0.19279770, 0.44039277, 0.36836940, 0.00545398}
};

static const char* SCOPE_KEYS[PANELS+1] = {
  "pooled", "inversions", "translocation_relay", "homolog_cancellation",
  "circles", "multiple_chromosomes", "mixed",
  "proximal_rupture", "weak_depth", "phase_instability", "noisy_late"
};

static const char* METRIC_KEYS[5] = {
  "bridge", "linear", "circle", "phase_pair", "dosage"
};

struct Seg {
  int iv, chr, hap;
  int64_t lo, hi;
  int dir; // +1 inc, -1 dec
  int64_t len() const { return hi - lo + 1; }
};

struct Arm {
  vector<Seg> segs;
  int64_t len = 0;
  vector<int64_t> folds;
  bool healed = false;
};

void split_segs(const vector<Seg>& src, int64_t b, vector<Seg>& U, vector<Seg>& V) {
  U.clear();
  V.clear();
  int64_t rem = b;
  for (const auto& s : src) {
    int64_t L = s.len();
    if (rem <= 0) {
      V.push_back(s);
    } else if (rem >= L) {
      U.push_back(s);
      rem -= L;
    } else {
      if (s.dir == +1) {
        U.push_back({s.iv, s.chr, s.hap, s.lo, s.lo + rem - 1, +1});
        V.push_back({s.iv, s.chr, s.hap, s.lo + rem, s.hi, +1});
      } else {
        U.push_back({s.iv, s.chr, s.hap, s.hi - rem + 1, s.hi, -1});
        V.push_back({s.iv, s.chr, s.hap, s.lo, s.hi - rem, -1});
      }
      rem = 0;
    }
  }
}

Arm evolve_arm(const Arm& cur, int64_t b, int bit, bool hit_fold) {
  if (cur.healed) return cur;
  Arm nxt;
  nxt.healed = hit_fold;
  if (cur.len == 0) {
    nxt.len = 0;
    return nxt;
  }
  vector<Seg> U, V;
  split_segs(cur.segs, b, U, V);
  if (bit == 0) {
    nxt.segs = std::move(U);
    nxt.len = b;
    for (int64_t j : cur.folds) {
      if (j < b) nxt.folds.push_back(j);
    }
  } else {
    nxt.segs = cur.segs;
    nxt.segs.reserve(cur.segs.size() + V.size());
    for (int i = (int)V.size() - 1; i >= 0; --i) {
      Seg rs = V[i];
      rs.dir = -rs.dir;
      nxt.segs.push_back(rs);
    }
    nxt.len = 2 * cur.len - b;
    nxt.folds = cur.folds;
    if (b < cur.len) nxt.folds.push_back(cur.len);
    for (int64_t j : cur.folds) {
      if (j > b) nxt.folds.push_back(2 * cur.len - j);
    }
    sort(nxt.folds.begin(), nxt.folds.end());
    nxt.folds.erase(unique(nxt.folds.begin(), nxt.folds.end()), nxt.folds.end());
  }
  return nxt;
}

pair<int64_t, bool> choose_rupture(const Arm& cur, int q_pct) {
  if (cur.healed || cur.len == 0) return {0, false};
  int64_t r = (cur.len * (int64_t)q_pct) / 100;
  int64_t tol = cur.len / 4;
  bool found = false;
  int64_t best_j = -1;
  int64_t best_d = LLONG_MAX;
  for (int64_t j : cur.folds) {
    int64_t d = llabs(j - r);
    if (d <= tol) {
      if (!found || d < best_d || (d == best_d && j < best_j)) {
        found = true;
        best_d = d;
        best_j = j;
      }
    }
  }
  if (found) return {best_j, true};
  return {r, false};
}

double binom_pmf(int n, int k) {
  if (k < 0 || k > n) return 0.0;
  double num = 1.0;
  for (int i = 1; i <= k; ++i) num = num * (n - k + i) / i;
  return ldexp(num, -n);
}

struct AcentricTable {
  vector<array<int, 3>> states;
  vector<double> priors;
};

AcentricTable build_acentric_table(int u) {
  AcentricTable tbl;
  int m0 = 2 / u;
  for (int k1 = 0; k1 <= m0; ++k1) {
    double p1 = binom_pmf(m0, k1);
    int n1 = k1 * u;
    int m1 = 2 * k1;
    for (int k2 = 0; k2 <= m1; ++k2) {
      double p2 = binom_pmf(m1, k2);
      int n2 = k2 * u;
      int m2 = 2 * k2;
      for (int k3 = 0; k3 <= m2; ++k3) {
        double p3 = binom_pmf(m2, k3);
        int n3 = k3 * u;
        tbl.states.push_back({n1, n2, n3});
        tbl.priors.push_back(p1 * p2 * p3);
      }
    }
  }
  return tbl;
}

const AcentricTable& linear_table() {
  static AcentricTable t = build_acentric_table(2);
  return t;
}

const AcentricTable& circle_table() {
  static AcentricTable t = build_acentric_table(1);
  return t;
}

enum PathClass { CLS_BRIDGE = 0, CLS_LINEAR = 1, CLS_CIRCLE = 2 };

int64_t overlap_len(int64_t a, int64_t b, int64_t c, int64_t d) {
  int64_t lo = max(a, c), hi = min(b, d);
  return hi >= lo ? (hi - lo + 1) : 0;
}

struct PathEvalData {
  int pid;
  PathClass cls;
  int n_states;
  vector<double> priors;
  vector<int> win_ids;
  vector<array<array<double, 2>, 3>> win_d; // [s * nw + wi][t][h]
  vector<pair<int, int>> probes;            // (pool_id, slot)
  vector<array<int, 3>> probe_c;            // [s * npr + pi]
};

struct CallEvalData {
  int C, P, W, M;
  vector<int> row_sizes; // length P + C
  vector<PathEvalData> pmodels;
  vector<array<double, 2>> base_win_d;
  vector<vector<pair<int, int>>> win_paths;
  vector<array<pair<int, int>, 3>> pool_paths;
  vector<array<int, 3>> pool_obs; // (early, slot0, slot1)
  vector<int> true_path_state;
  vector<int> true_chr_phase;
  int true_H;
  vector<array<array<double, 2>, 3>> win_true_d;
};

struct CallInstance {
  Genome g;
  vector<pair<int, int>> joins;
};

int sample_disc(mt19937_64& rng, const vector<double>& probs) {
  double u = uniform_real_distribution<double>(0.0, 1.0)(rng);
  double acc = 0.0;
  for (size_t i = 0; i < probs.size(); ++i) {
    acc += probs[i];
    if (u <= acc || i + 1 == probs.size()) return (int)i;
  }
  return (int)probs.size() - 1;
}

CallEvalData build_and_simulate(CallInstance& ci, mt19937_64& rng, bool require_equal_uv = false) {
  ci.g.get_derivative_genome(ci.joins);
  CallEvalData ed;
  ed.C = ci.g.chromosomes.size();
  ed.P = ci.g.paths.size();
  ed.W = ci.g.windows.size();
  ed.M = ci.g.pools.size();
  unordered_map<int, int> chr_to_idx;
  for (int c = 0; c < ed.C; ++c) chr_to_idx[ci.g.chromosomes[c].id] = c;

  ed.pmodels.resize(ed.P);
  ed.base_win_d.assign(ed.W, {0.0, 0.0});
  ed.win_paths.resize(ed.W);
  ed.pool_paths.resize(ed.M);

  vector<vector<tuple<int, int, int, int>>> path_probes(ed.P);
  for (int m = 0; m < ed.M; ++m) {
    for (int s = 0; s < 3; ++s) {
      int iv = ci.g.pools[m].probe[s].interval;
      int pos = ci.g.pools[m].probe[s].pos;
      int pid = ci.g.bp[2 * iv].path_ID;
      int lpi = path_probes[pid].size();
      path_probes[pid].push_back({m, s, iv, pos});
      ed.pool_paths[m][s] = {pid, lpi};
    }
  }

  vector<vector<Site>> path_sites(ed.P);
  for (const auto& st : ci.g.sites) {
    int pid = ci.g.bp[2 * st.interval].path_ID;
    path_sites[pid].push_back(st);
  }

  vector<vector<int>> chr_wins(ed.C);
  for (int w = 0; w < ed.W; ++w) chr_wins[chr_to_idx[ci.g.windows[w].chr]].push_back(w);

  for (int pid = 0; pid < ed.P; ++pid) {
    const auto& p = ci.g.paths[pid];
    auto& pm = ed.pmodels[pid];
    pm.pid = pid;
    for (auto& [m, slot, iv, pos] : path_probes[pid]) pm.probes.push_back({m, slot});
    int npr = pm.probes.size();

    int n_iv = p.nodes.size() / 2;
    vector<Seg> dir_ivs;
    dir_ivs.reserve(n_iv);
    for (int r = 0; r < n_iv; ++r) {
      int u = p.nodes[2 * r], v = p.nodes[2 * r + 1];
      int iv = u / 2;
      int dir = (u < v) ? +1 : -1;
      const auto& in = ci.g.intervals[iv];
      dir_ivs.push_back({iv, in.chr, in.hap, in.lo, in.hi, dir});
    }

    if (p.is_circle && p.n_centromere == 0) {
      pm.cls = CLS_CIRCLE;
      const auto& tbl = circle_table();
      pm.n_states = tbl.states.size();
      pm.priors = tbl.priors;
      map<int, array<double, 2>> ov;
      for (const auto& seg : dir_ivs) {
        int cidx = chr_to_idx[seg.chr];
        for (int w : chr_wins[cidx]) {
          int64_t o = overlap_len(seg.lo, seg.hi, ci.g.windows[w].lo, ci.g.windows[w].hi);
          if (o > 0) ov[w][seg.hap] += (double)o / (double)(ci.g.windows[w].hi - ci.g.windows[w].lo + 1);
        }
      }
      for (auto& [w, frac] : ov) {
        int wi = pm.win_ids.size();
        pm.win_ids.push_back(w);
        ed.win_paths[w].push_back({pid, wi});
      }
      int nw = pm.win_ids.size();
      pm.win_d.assign(pm.n_states * nw, {});
      for (int s = 0; s < pm.n_states; ++s) {
        for (int wi = 0; wi < nw; ++wi) {
          auto frac = ov[pm.win_ids[wi]];
          for (int t = 0; t < 3; ++t) {
            pm.win_d[s * nw + wi][t][0] = frac[0] * tbl.states[s][t];
            pm.win_d[s * nw + wi][t][1] = frac[1] * tbl.states[s][t];
          }
        }
      }
      pm.probe_c.assign(pm.n_states * npr, {});
      for (int s = 0; s < pm.n_states; ++s)
        for (int pi = 0; pi < npr; ++pi) pm.probe_c[s * npr + pi] = tbl.states[s];
    } else if (!p.is_circle && p.n_centromere == 0) {
      pm.cls = CLS_LINEAR;
      const auto& tbl = linear_table();
      pm.n_states = tbl.states.size();
      pm.priors = tbl.priors;
      map<int, array<double, 2>> ov;
      for (const auto& seg : dir_ivs) {
        int cidx = chr_to_idx[seg.chr];
        for (int w : chr_wins[cidx]) {
          int64_t o = overlap_len(seg.lo, seg.hi, ci.g.windows[w].lo, ci.g.windows[w].hi);
          if (o > 0) ov[w][seg.hap] += (double)o / (double)(ci.g.windows[w].hi - ci.g.windows[w].lo + 1);
        }
      }
      for (auto& [w, frac] : ov) {
        int wi = pm.win_ids.size();
        pm.win_ids.push_back(w);
        ed.win_paths[w].push_back({pid, wi});
      }
      int nw = pm.win_ids.size();
      pm.win_d.assign(pm.n_states * nw, {});
      for (int s = 0; s < pm.n_states; ++s) {
        for (int wi = 0; wi < nw; ++wi) {
          auto frac = ov[pm.win_ids[wi]];
          for (int t = 0; t < 3; ++t) {
            pm.win_d[s * nw + wi][t][0] = frac[0] * tbl.states[s][t];
            pm.win_d[s * nw + wi][t][1] = frac[1] * tbl.states[s][t];
          }
        }
      }
      pm.probe_c.assign(pm.n_states * npr, {});
      for (int s = 0; s < pm.n_states; ++s)
        for (int pi = 0; pi < npr; ++pi) pm.probe_c[s * npr + pi] = tbl.states[s];
    } else {
      pm.cls = CLS_BRIDGE;
      int r_cent = -1;
      for (int r = 0; r < n_iv; ++r) {
        const auto& ch = ci.g.chromosomes[chr_to_idx[dir_ivs[r].chr]];
        if (dir_ivs[r].lo <= ch.first && dir_ivs[r].hi >= ch.last) { r_cent = r; break; }
      }
      vector<Seg> prefix_segs;
      Arm R0;
      for (int r = 0; r < r_cent; ++r) prefix_segs.push_back(dir_ivs[r]);
      {
        const auto& cs = dir_ivs[r_cent];
        const auto& ch = ci.g.chromosomes[chr_to_idx[cs.chr]];
        if (cs.dir == +1) {
          prefix_segs.push_back({cs.iv, cs.chr, cs.hap, cs.lo, (int64_t)ch.last, +1});
          if (ch.last < cs.hi) {
            Seg as = {cs.iv, cs.chr, cs.hap, (int64_t)ch.last + 1, cs.hi, +1};
            R0.segs.push_back(as);
            R0.len += as.len();
          }
        } else {
          prefix_segs.push_back({cs.iv, cs.chr, cs.hap, (int64_t)ch.first, cs.hi, -1});
          if (ch.first > cs.lo) {
            Seg as = {cs.iv, cs.chr, cs.hap, cs.lo, (int64_t)ch.first - 1, -1};
            R0.segs.push_back(as);
            R0.len += as.len();
          }
        }
      }
      for (int r = r_cent + 1; r < n_iv; ++r) {
        R0.segs.push_back(dir_ivs[r]);
        R0.len += dir_ivs[r].len();
      }
      for (const auto& seg : prefix_segs) {
        for (int w : chr_wins[chr_to_idx[seg.chr]]) {
          int64_t o = overlap_len(seg.lo, seg.hi, ci.g.windows[w].lo, ci.g.windows[w].hi);
          if (o > 0) ed.base_win_d[w][seg.hap] += (double)o / (double)(ci.g.windows[w].hi - ci.g.windows[w].lo + 1);
        }
      }
      set<int> arm_wins;
      for (const auto& seg : R0.segs) {
        for (int w : chr_wins[chr_to_idx[seg.chr]]) {
          if (overlap_len(seg.lo, seg.hi, ci.g.windows[w].lo, ci.g.windows[w].hi) > 0) arm_wins.insert(w);
        }
      }
      for (int w : arm_wins) {
        int wi = pm.win_ids.size();
        pm.win_ids.push_back(w);
        ed.win_paths[w].push_back({pid, wi});
      }
      int nw = pm.win_ids.size();
      const auto& sites = path_sites[pid];
      int k = sites.size();
      double wsum = 0.0;
      for (const auto& st : sites) wsum += st.weight;
      pm.n_states = 8 * k;
      pm.priors.resize(pm.n_states);
      pm.win_d.assign(pm.n_states * nw, {});
      pm.probe_c.assign(pm.n_states * npr, {});

      auto site_offset = [&](const Site& st) -> int64_t {
        int64_t pref = 0;
        const auto& cs = dir_ivs[r_cent];
        const auto& ch = ci.g.chromosomes[chr_to_idx[cs.chr]];
        if (st.interval == cs.iv) {
          if (cs.dir == +1) return (int64_t)st.after - (int64_t)ch.last;
          else return ((int64_t)ch.first - 1) - (int64_t)st.after;
        }
        if (cs.dir == +1 && ch.last < cs.hi) pref += cs.hi - ch.last;
        if (cs.dir == -1 && ch.first > cs.lo) pref += ch.first - cs.lo;
        for (int r = r_cent + 1; r < n_iv; ++r) {
          const auto& seg = dir_ivs[r];
          if (seg.iv == st.interval) {
            if (seg.dir == +1) return pref + ((int64_t)st.after - seg.lo + 1);
            else return pref + (seg.hi - (int64_t)st.after);
          }
          pref += seg.len();
        }
        return 0;
      };

      auto accumulate_arm = [&](const Arm& arm, int s, int t) {
        for (const auto& seg : arm.segs) {
          for (int wi = 0; wi < nw; ++wi) {
            int w = pm.win_ids[wi];
            if (ci.g.windows[w].chr != seg.chr) continue;
            int64_t o = overlap_len(seg.lo, seg.hi, ci.g.windows[w].lo, ci.g.windows[w].hi);
            if (o > 0) {
              pm.win_d[s * nw + wi][t][seg.hap] +=
                  (double)o / (double)(ci.g.windows[w].hi - ci.g.windows[w].lo + 1);
            }
          }
          for (int pi = 0; pi < npr; ++pi) {
            auto [m, slot, piv, ppos] = path_probes[pid][pi];
            if (seg.iv == piv && seg.lo <= ppos && ppos <= seg.hi) {
              pm.probe_c[s * npr + pi][t] += 1;
            }
          }
        }
      };

      for (int si = 0; si < k; ++si) {
        int64_t b1 = site_offset(sites[si]);
        double sp = (sites[si].weight / wsum) * 0.125;
        for (int bit1 = 0; bit1 < 2; ++bit1) {
          Arm a1 = evolve_arm(R0, b1, bit1, false);
          auto [b2, hit2] = choose_rupture(a1, ci.g.q2);
          for (int bit2 = 0; bit2 < 2; ++bit2) {
            Arm a2 = evolve_arm(a1, b2, bit2, hit2);
            auto [b3, hit3] = choose_rupture(a2, ci.g.q3);
            for (int bit3 = 0; bit3 < 2; ++bit3) {
              Arm a3 = evolve_arm(a2, b3, bit3, hit3);
              int s = 8 * si + 4 * bit1 + 2 * bit2 + bit3;
              pm.priors[s] = sp;
              accumulate_arm(a1, s, 0);
              accumulate_arm(a2, s, 1);
              accumulate_arm(a3, s, 2);
            }
          }
        }
      }
    }
  }

  ed.row_sizes.resize(ed.P + ed.C);
  for (int pid = 0; pid < ed.P; ++pid) ed.row_sizes[pid] = ed.pmodels[pid].n_states;
  for (int c = 0; c < ed.C; ++c) ed.row_sizes[ed.P + c] = 4;

  // Sample ground truth (if require_equal_uv, reject until U_m == V_m for all pools)
  ed.true_path_state.resize(ed.P);
  ed.pool_obs.resize(ed.M);
  for (int attempt = 0; attempt < 50000; ++attempt) {
    for (int pid = 0; pid < ed.P; ++pid)
      ed.true_path_state[pid] = sample_disc(rng, ed.pmodels[pid].priors);
    ed.true_H = (uniform_real_distribution<double>(0.0, 1.0)(rng) < ci.g.swap_prior) ? 1 : 0;
    bool all_eq = true;
    for (int m = 0; m < ed.M; ++m) {
      int S1 = 0, S2 = 0, S3 = 0;
      for (int slot = 0; slot < 3; ++slot) {
        auto [pid, lpi] = ed.pool_paths[m][slot];
        int s = ed.true_path_state[pid];
        const auto& pm = ed.pmodels[pid];
        auto cnt = pm.probe_c[s * pm.probes.size() + lpi];
        S1 += cnt[0]; S2 += cnt[1]; S3 += cnt[2];
      }
      int u = (ed.true_H == 0) ? (2 * S1 - S2) : S3;
      int v = (ed.true_H == 0) ? S3 : (2 * S1 - S2);
      ci.g.pools[m].early = S1;
      ci.g.pools[m].slot[0] = u;
      ci.g.pools[m].slot[1] = v;
      ed.pool_obs[m] = {S1, u, v};
      if (u != v) all_eq = false;
    }
    if (!require_equal_uv || all_eq) break;
  }

  ed.true_chr_phase.resize(ed.C);
  for (int c = 0; c < ed.C; ++c) {
    int e = (uniform_real_distribution<double>(0.0, 1.0)(rng) < ci.g.chromosomes[c].flip) ? 1 : 0;
    int sw = (uniform_real_distribution<double>(0.0, 1.0)(rng) < ci.g.phase_switch) ? 1 : 0;
    ed.true_chr_phase[c] = 2 * e + (e ^ sw);
  }

  normal_distribution<double> N01(0.0, 1.0);
  ed.win_true_d.resize(ed.W);
  for (int w = 0; w < ed.W; ++w) {
    for (int t = 0; t < 3; ++t) {
      ed.win_true_d[w][t][0] = ed.base_win_d[w][0];
      ed.win_true_d[w][t][1] = ed.base_win_d[w][1];
    }
    for (auto [pid, lwi] : ed.win_paths[w]) {
      int s = ed.true_path_state[pid];
      const auto& pm = ed.pmodels[pid];
      const auto& arr = pm.win_d[s * pm.win_ids.size() + lwi];
      for (int t = 0; t < 3; ++t) {
        ed.win_true_d[w][t][0] += arr[t][0];
        ed.win_true_d[w][t][1] += arr[t][1];
      }
    }
    int cidx = chr_to_idx[ci.g.windows[w].chr];
    int ph = ed.true_chr_phase[cidx];
    double se = (ph >> 1) ? -1.0 : 1.0;
    double sl = (ph & 1) ? -1.0 : 1.0;

    auto& we = ci.g.windows[w];
    double x = ed.win_true_d[w][0][0] - 1.0;
    double y = ed.win_true_d[w][0][1] - 1.0;
    we.total = (x + y) + we.st * N01(rng);
    we.contrast = se * (x - y) + we.sc * N01(rng);

    double a2 = 2.0 * ed.win_true_d[w][0][0] - ed.win_true_d[w][1][0];
    double b2 = 2.0 * ed.win_true_d[w][0][1] - ed.win_true_d[w][1][1];
    double a3 = ed.win_true_d[w][2][0];
    double b3 = ed.win_true_d[w][2][1];

    int H = ed.true_H;
    auto& wb2 = ci.g.late[w][H];
    wb2.chr = we.chr; wb2.lo = we.lo; wb2.hi = we.hi;
    wb2.total = log((1.0 + a2 + b2) / 3.0) + wb2.st * N01(rng);
    wb2.contrast = sl * (a2 - b2) / (1.0 + a2 + b2) + wb2.sc * N01(rng);

    auto& wa3 = ci.g.late[w][1 - H];
    wa3.chr = we.chr; wa3.lo = we.lo; wa3.hi = we.hi;
    wa3.total = log((1.0 + a3 + b3) / 3.0) + wa3.st * N01(rng);
    wa3.contrast = sl * (a3 - b3) / (1.0 + a3 + b3) + wa3.sc * N01(rng);
  }
  return ed;
}

void write_call(ostream& os, const CallInstance& ci) {
  const auto& g = ci.g;
  os << g.chromosomes.size() << ' ' << g.intervals.size() << ' '
     << ci.joins.size() << ' ' << g.sites.size() << ' ' << g.windows.size() << '\n';
  for (const auto& c : g.chromosomes) {
    os << c.id << ' ' << c.length << ' ' << c.first << ' ' << c.last << ' '
       << setprecision(10) << c.flip << '\n';
  }
  for (const auto& iv : g.intervals) {
    os << iv.chr << ' ' << iv.hap << ' ' << iv.lo << ' ' << iv.hi << '\n';
  }
  for (const auto& [u, v] : ci.joins) os << u << ' ' << v << '\n';
  for (const auto& st : g.sites) {
    os << st.interval << ' ' << st.after << ' ' << setprecision(10) << st.weight << '\n';
  }
  for (const auto& w : g.windows) {
    os << w.chr << ' ' << w.lo << ' ' << w.hi << ' '
       << setprecision(12) << w.total << ' ' << w.contrast << ' '
       << setprecision(10) << w.st << ' ' << w.sc << '\n';
  }
  os << g.q2 << ' ' << g.q3 << ' ' << setprecision(10) << g.phase_switch << ' ' << g.swap_prior << '\n';
  for (size_t i = 0; i < g.windows.size(); ++i) {
    for (int j = 0; j < 2; ++j) {
      const auto& lw = g.late[i][j];
      os << setprecision(12) << lw.total << ' ' << lw.contrast << ' '
         << setprecision(10) << lw.st << ' ' << lw.sc << (j == 0 ? "  " : "\n");
    }
  }
  os << g.pools.size() << '\n';
  for (const auto& pl : g.pools) {
    for (int s = 0; s < 3; ++s) os << pl.probe[s].interval << ' ' << pl.probe[s].pos << ' ';
    os << pl.early << ' ' << pl.slot[0] << ' ' << pl.slot[1] << '\n';
  }
}

struct PathGeometry {
  int pid;
  PathClass cls;
  vector<Seg> arm_segs;
  int64_t arm_len = 0;
  int r_cent = -1, cent_iv = -1, cent_dir = 1, cent_first = 0, cent_last = 0;
};

vector<PathGeometry> extract_geometries(const Genome& g) {
  unordered_map<int, int> c2i;
  for (size_t i = 0; i < g.chromosomes.size(); ++i) c2i[g.chromosomes[i].id] = i;
  vector<PathGeometry> res(g.paths.size());
  for (size_t pid = 0; pid < g.paths.size(); ++pid) {
    const auto& p = g.paths[pid];
    auto& pg = res[pid];
    pg.pid = pid;
    int m = p.nodes.size() / 2;
    vector<Seg> segs;
    for (int r = 0; r < m; ++r) {
      int u = p.nodes[2 * r], v = p.nodes[2 * r + 1];
      int iv = u / 2, dir = (u < v) ? +1 : -1;
      const auto& in = g.intervals[iv];
      segs.push_back({iv, in.chr, in.hap, in.lo, in.hi, dir});
    }
    if (p.is_circle && p.n_centromere == 0) {
      pg.cls = CLS_CIRCLE; pg.arm_segs = segs;
    } else if (!p.is_circle && p.n_centromere == 0) {
      pg.cls = CLS_LINEAR; pg.arm_segs = segs;
    } else {
      pg.cls = CLS_BRIDGE;
      for (int r = 0; r < m; ++r) {
        const auto& ch = g.chromosomes[c2i[segs[r].chr]];
        if (segs[r].lo <= ch.first && segs[r].hi >= ch.last) {
          pg.r_cent = r; pg.cent_iv = segs[r].iv; pg.cent_dir = segs[r].dir;
          pg.cent_first = ch.first; pg.cent_last = ch.last;
          if (segs[r].dir == +1 && ch.last < segs[r].hi)
            pg.arm_segs.push_back({segs[r].iv, segs[r].chr, segs[r].hap, ch.last + 1, segs[r].hi, +1});
          else if (segs[r].dir == -1 && ch.first > segs[r].lo)
            pg.arm_segs.push_back({segs[r].iv, segs[r].chr, segs[r].hap, segs[r].lo, ch.first - 1, -1});
          break;
        }
      }
      for (int r = pg.r_cent + 1; r < m; ++r) pg.arm_segs.push_back(segs[r]);
    }
    for (const auto& s : pg.arm_segs) pg.arm_len += s.len();
  }
  return res;
}

Probe pick_probe_at_frac(const PathGeometry& pg, double frac, set<pair<int, int>>& used) {
  int64_t target = max<int64_t>(0, min<int64_t>(pg.arm_len - 1, (int64_t)(pg.arm_len * frac)));
  int64_t rem = target;
  for (const auto& s : pg.arm_segs) {
    int64_t L = s.len();
    if (rem < L) {
      int pos = (s.dir == +1) ? (int)(s.lo + rem) : (int)(s.hi - rem);
      while (used.count({s.iv, pos})) pos = (pos < s.hi) ? pos + 1 : (int)s.lo;
      used.insert({s.iv, pos});
      return {s.iv, pos};
    }
    rem -= L;
  }
  const auto& s = pg.arm_segs.back();
  int pos = (int)s.lo;
  while (used.count({s.iv, pos})) pos++;
  used.insert({s.iv, pos});
  return {s.iv, pos};
}

bool pick_site_at_frac(const PathGeometry& pg, const Genome& g, double frac,
                       set<pair<int, int>>& used, double weight, Site& out) {
  int64_t target = max<int64_t>(1, min<int64_t>(pg.arm_len - 1, (int64_t)(pg.arm_len * frac)));
  int64_t rem = target;
  for (const auto& s : pg.arm_segs) {
    int64_t L = s.len();
    if (rem < L) {
      const auto& in = g.intervals[s.iv];
      int after;
      if (s.dir == +1) {
        after = (int)(s.lo + rem - 1);
        if (after < in.lo) after = in.lo;
        if (after >= in.hi) after = in.hi - 1;
        if (s.iv == pg.cent_iv && after < pg.cent_last) after = pg.cent_last;
      } else {
        after = (int)(s.hi - rem);
        if (after < in.lo) after = in.lo;
        if (after >= in.hi) after = in.hi - 1;
        if (s.iv == pg.cent_iv && after > pg.cent_first - 1) after = pg.cent_first - 1;
      }
      if (after >= in.lo && after < in.hi && !used.count({s.iv, after})) {
        used.insert({s.iv, after});
        out = {s.iv, after, weight};
        return true;
      }
    }
    rem -= L;
  }
  for (const auto& s : pg.arm_segs) {
    const auto& in = g.intervals[s.iv];
    int lo_a = (s.iv == pg.cent_iv && s.dir == +1) ? pg.cent_last : (int)s.lo;
    int hi_a = (s.iv == pg.cent_iv && s.dir == -1) ? min((int)s.hi, pg.cent_first - 1) : (int)s.hi - 1;
    lo_a = max(lo_a, in.lo);
    hi_a = min(hi_a, in.hi - 1);
    for (int a = lo_a; a <= hi_a; a += max(1, (hi_a - lo_a) / 7)) {
      if (!used.count({s.iv, a})) {
        used.insert({s.iv, a});
        out = {s.iv, a, weight};
        return true;
      }
    }
  }
  return false;
}

void add_pools_with_structure(CallInstance& ci, const vector<PathGeometry>& geoms,
                              const vector<array<int, 3>>& pool_triples, mt19937_64& rng) {
  set<pair<int, int>> used_probes;
  vector<int> path_deg(geoms.size(), 0);
  for (const auto& tr : pool_triples) {
    Pool pl{};
    for (int s = 0; s < 3; ++s) {
      int pid = tr[s];
      double frac;
      if (geoms[pid].cls == CLS_BRIDGE) {
        if (path_deg[pid] == 0) frac = uniform_real_distribution<double>(0.15, 0.38)(rng);
        else frac = uniform_real_distribution<double>(0.65, 0.90)(rng);
      } else {
        frac = (path_deg[pid] == 0) ? 0.3 : 0.7;
      }
      pl.probe[s] = pick_probe_at_frac(geoms[pid], frac, used_probes);
      path_deg[pid]++;
    }
    ci.g.pools.push_back(pl);
  }
}

struct PanelConfig {
  double st_b, sc_b, st_l, sc_l, st_c, sc_c, late_ratio;
  int n_prefix_wins;
  double flip_lo, flip_hi, psw_lo, psw_hi, swap_lo, swap_hi;
  int q2_lo, q2_hi, q3_lo, q3_hi;
};

static const PanelConfig PANEL_CFGS[PANELS] = {
  // 0: Inversions
  {0.29, 1.18, 0.80, 1.18, 0.45, 1.18, 0.50, 2, 0.30, 0.48, 0.25, 0.45, 0.30, 0.70, 35, 70, 30, 70},
  // 1: Translocation relay
  {0.40, 0.78, 0.75, 0.78, 0.27, 0.78, 0.50, 1, 0.24, 0.44, 0.18, 0.38, 0.30, 0.70, 35, 70, 30, 70},
  // 2: Homolog cancellation
  {0.17, 1.45, 0.65, 1.45, 0.24, 1.45, 0.48, 6, 0.35, 0.50, 0.28, 0.48, 0.30, 0.70, 35, 70, 30, 70},
  // 3: Circles
  {0.22, 1.12, 0.24, 1.12, 0.72, 1.12, 0.50, 7, 0.28, 0.48, 0.22, 0.42, 0.30, 0.70, 35, 70, 30, 70},
  // 4: Multiple chromosomes
  {0.19, 1.02, 0.58, 1.02, 0.49, 1.02, 0.48, 3, 0.28, 0.48, 0.22, 0.44, 0.30, 0.70, 35, 70, 30, 70},
  // 5: Mixed
  {0.24, 0.96, 0.60, 0.96, 0.24, 0.96, 0.48, 4, 0.28, 0.48, 0.22, 0.44, 0.30, 0.70, 35, 70, 30, 70},
  // Inverted derivatives with successive proximal cuts
  {0.41, 1.32, 0.90, 1.32, 0.60, 1.32, 0.57, 2, 0.28, 0.45, 0.18, 0.35, 0.30, 0.70, 15, 24, 15, 25},
  // Aligned homologs with poorly resolved total copy counts
  {0.65, 0.95, 1.35, 0.95, 0.90, 0.95, 0.76, 3, 0.32, 0.50, 0.20, 0.39, 0.30, 0.70, 50, 75, 50, 75},
  // Multiple circles with nearly independent early and late phase
  {0.36, 1.50, 0.42, 1.50, 0.80, 1.50, 0.60, 3, 0.42, 0.50, 0.46, 0.50, 0.42, 0.58, 65, 80, 15, 30},
  // Mixed derivatives with lower precision in both late slots
  {0.28, 0.87, 0.62, 0.87, 0.32, 0.87, 1.35, 2, 0.23, 0.40, 0.15, 0.35, 0.26, 0.74, 18, 38, 65, 80},
};

void add_win(Genome& g, int chr, int lo, int hi, double st_e, double sc_e,
             double late_ratio, mt19937_64& rng) {
  if (lo > hi) return;
  auto jit = [&](double v) {
    return max(0.05, min(20.0, v * uniform_real_distribution<double>(0.88, 1.12)(rng)));
  };
  g.windows.push_back({chr, lo, hi, 0.0, 0.0, jit(st_e), jit(sc_e)});
  array<Window, 2> lw;
  for (int j = 0; j < 2; ++j)
    lw[j] = {chr, lo, hi, 0.0, 0.0, jit(st_e * late_ratio), jit(sc_e * late_ratio)};
  g.late.push_back(lw);
}

void add_prefix_wins(Genome& g, int chr, int p_lo, int p_hi, int n_wins,
                     double st, double sc, double lr, mt19937_64& rng) {
  if (n_wins <= 0 || p_hi <= p_lo) return;
  int step = max(1, (p_hi - p_lo + 1) / n_wins);
  for (int i = 0; i < n_wins; ++i) {
    int lo = p_lo + i * step;
    int hi = (i + 1 == n_wins) ? p_hi : (lo + step - 1);
    if (lo <= hi) add_win(g, chr, lo, hi, st, sc, lr, rng);
  }
}

CallInstance gen_inversions(mt19937_64& rng, const PanelConfig& cfg) {
  CallInstance ci;
  auto Ui = [&](int a, int b) { return uniform_int_distribution<int>(a, b)(rng); };
  auto Ud = [&](double a, double b) { return uniform_real_distribution<double>(a, b)(rng); };

  int len = Ui(24, 60) * 1000000;
  int c1 = (int)(len * Ud(0.28, 0.34));
  int c2 = c1 + Ui(2, 3) * 1000000;
  int chr_id = Ui(1, 22);
  ci.g.chromosomes.push_back({chr_id, len, c1, c2, Ud(cfg.flip_lo, cfg.flip_hi)});

  int a0 = c2 + (int)((len - c2) * Ud(0.22, 0.28));
  int b0 = a0 + (int)((len - c2) * Ud(0.24, 0.30));
  int d0 = b0 + (int)((len - c2) * Ud(0.20, 0.26));
  ci.g.intervals.push_back({chr_id, 0, 1, a0});
  ci.g.intervals.push_back({chr_id, 0, a0 + 1, b0});
  ci.g.intervals.push_back({chr_id, 0, b0 + 1, d0});
  ci.g.intervals.push_back({chr_id, 0, d0 + 1, len});

  bool dec_cent = (Ui(0, 1) == 1);
  if (dec_cent) {
    int p1 = (int)(c1 * Ud(0.32, 0.40));
    int q1 = (int)(c1 * Ud(0.68, 0.76));
    ci.g.intervals.push_back({chr_id, 1, 1, p1});
    ci.g.intervals.push_back({chr_id, 1, p1 + 1, q1});
    ci.g.intervals.push_back({chr_id, 1, q1 + 1, len});
    ci.joins.push_back({1, 3});
    ci.joins.push_back({4, 5});
    ci.joins.push_back({12, 10});
  } else {
    int a1 = c2 + (int)((len - c2) * Ud(0.24, 0.30));
    int b1 = a1 + (int)((len - c2) * Ud(0.24, 0.30));
    int d1 = b1 + (int)((len - c2) * Ud(0.20, 0.26));
    ci.g.intervals.push_back({chr_id, 1, 1, a1});
    ci.g.intervals.push_back({chr_id, 1, a1 + 1, b1});
    ci.g.intervals.push_back({chr_id, 1, b1 + 1, d1});
    ci.g.intervals.push_back({chr_id, 1, d1 + 1, len});
    ci.joins.push_back({1, 3});
    ci.joins.push_back({4, 5});
    ci.joins.push_back({9, 11});
    ci.joins.push_back({12, 13});
  }

  Genome tmp = ci.g;
  tmp.get_derivative_genome(ci.joins);
  auto geoms = extract_geometries(tmp);

  set<pair<int, int>> used_sites;
  vector<int> bridges, linears, circles;
  for (const auto& pg : geoms) {
    if (pg.cls == CLS_BRIDGE) {
      bridges.push_back(pg.pid);
      int ns = Ui(1, 2);
      for (int i = 0; i < ns; ++i) {
        double frac = (i + 0.5) / ns + Ud(-0.08, 0.08);
        Site st;
        if (pick_site_at_frac(pg, ci.g, frac, used_sites, Ud(0.4, 1.8), st)) ci.g.sites.push_back(st);
      }
    } else if (pg.cls == CLS_LINEAR) linears.push_back(pg.pid);
    else circles.push_back(pg.pid);
  }

  if (dec_cent) {
    add_win(ci.g, chr_id, 1, (int)(c1 * 0.32), cfg.st_l, cfg.sc_l, cfg.late_ratio, rng);
    add_win(ci.g, chr_id, (int)(c1 * 0.32) + 1, c1, cfg.st_b, cfg.sc_b, cfg.late_ratio, rng);
    add_prefix_wins(ci.g, chr_id, c1 + 1, c2, cfg.n_prefix_wins, cfg.st_b, cfg.sc_b, cfg.late_ratio, rng);
  } else {
    add_prefix_wins(ci.g, chr_id, 1, c1, cfg.n_prefix_wins, cfg.st_b, cfg.sc_b, cfg.late_ratio, rng);
  }
  add_win(ci.g, chr_id, c2 - 400000, a0 + 400000, cfg.st_b, cfg.sc_b, cfg.late_ratio, rng);
  add_win(ci.g, chr_id, a0 + 400001, b0, cfg.st_b, cfg.sc_b, cfg.late_ratio, rng);
  add_win(ci.g, chr_id, b0 + 1, d0, cfg.st_c, cfg.sc_c, cfg.late_ratio, rng);
  add_win(ci.g, chr_id, d0 + 1, len, cfg.st_l, cfg.sc_l, cfg.late_ratio, rng);

  ci.g.q2 = Ui(cfg.q2_lo, cfg.q2_hi);
  ci.g.q3 = Ui(cfg.q3_lo, cfg.q3_hi);
  ci.g.phase_switch = Ud(cfg.psw_lo, cfg.psw_hi);
  ci.g.swap_prior = Ud(cfg.swap_lo, cfg.swap_hi);

  vector<array<int, 3>> ptrs;
  ptrs.push_back({bridges[0], linears[0], circles[0]});
  ptrs.push_back({bridges[0], bridges[1], linears[1]});
  add_pools_with_structure(ci, geoms, ptrs, rng);
  return ci;
}

CallInstance gen_translocation_relay(mt19937_64& rng, const PanelConfig& cfg) {
  CallInstance ci;
  auto Ui = [&](int a, int b) { return uniform_int_distribution<int>(a, b)(rng); };
  auto Ud = [&](double a, double b) { return uniform_real_distribution<double>(a, b)(rng); };

  int ch1 = Ui(1, 11), ch2 = Ui(12, 22);
  int len1 = Ui(24, 55) * 1000000, len2 = Ui(24, 55) * 1000000;
  int c1a = (int)(len1 * 0.30), c1b = c1a + 2500000;
  int c2a = (int)(len2 * 0.30), c2b = c2a + 2500000;
  ci.g.chromosomes.push_back({ch1, len1, c1a, c1b, Ud(cfg.flip_lo, cfg.flip_hi)});
  ci.g.chromosomes.push_back({ch2, len2, c2a, c2b, Ud(cfg.flip_lo, cfg.flip_hi)});

  int a10 = c1b + (int)((len1 - c1b) * Ud(0.28, 0.36));
  int b10 = a10 + (int)((len1 - c1b) * Ud(0.28, 0.36));
  ci.g.intervals.push_back({ch1, 0, 1, a10});
  ci.g.intervals.push_back({ch1, 0, a10 + 1, b10});
  ci.g.intervals.push_back({ch1, 0, b10 + 1, len1});

  int a11 = c1b + (int)((len1 - c1b) * Ud(0.30, 0.40));
  int m11 = a11 + (len1 - a11) / 2;
  ci.g.intervals.push_back({ch1, 1, 1, a11});
  ci.g.intervals.push_back({ch1, 1, a11 + 1, m11});
  ci.g.intervals.push_back({ch1, 1, m11 + 1, len1});

  int a20 = c2b + (int)((len2 - c2b) * Ud(0.28, 0.36));
  int b20 = a20 + (int)((len2 - c2b) * Ud(0.28, 0.36));
  ci.g.intervals.push_back({ch2, 0, 1, a20});
  ci.g.intervals.push_back({ch2, 0, a20 + 1, b20});
  ci.g.intervals.push_back({ch2, 0, b20 + 1, len2});

  int a21 = c2b + (int)((len2 - c2b) * Ud(0.30, 0.40));
  int m21 = a21 + (len2 - a21) / 2;
  ci.g.intervals.push_back({ch2, 1, 1, a21});
  ci.g.intervals.push_back({ch2, 1, a21 + 1, m21});
  ci.g.intervals.push_back({ch2, 1, m21 + 1, len2});

  bool inv1 = (Ui(0, 1) == 1), inv2 = (Ui(0, 1) == 1);
  ci.joins.push_back({1, inv1 ? 15 : 14});
  ci.joins.push_back({13, inv2 ? 3 : 2});
  ci.joins.push_back({8, 9});
  ci.joins.push_back({20, 21});

  Genome tmp = ci.g;
  tmp.get_derivative_genome(ci.joins);
  auto geoms = extract_geometries(tmp);

  set<pair<int, int>> used_sites;
  vector<int> bridges, linears, circles;
  for (const auto& pg : geoms) {
    if (pg.cls == CLS_BRIDGE) {
      bridges.push_back(pg.pid);
      int ns = (pg.arm_segs.size() >= 2) ? 2 : Ui(1, 2);
      for (int i = 0; i < ns; ++i) {
        double frac = (i + 0.5) / ns + Ud(-0.08, 0.08);
        Site st;
        if (pick_site_at_frac(pg, ci.g, frac, used_sites, Ud(0.4, 1.8), st)) ci.g.sites.push_back(st);
      }
    } else if (pg.cls == CLS_LINEAR) linears.push_back(pg.pid);
    else circles.push_back(pg.pid);
  }

  add_prefix_wins(ci.g, ch1, 1, c1a, cfg.n_prefix_wins, cfg.st_b, cfg.sc_b, cfg.late_ratio, rng);
  add_win(ci.g, ch1, c1b - 300000, a10, cfg.st_b, cfg.sc_b, cfg.late_ratio, rng);
  add_win(ci.g, ch1, a10 + 1, min(b10, m11), cfg.st_c, cfg.sc_c, cfg.late_ratio, rng);
  add_win(ci.g, ch1, max(b10, m11) + 1, len1, cfg.st_l, cfg.sc_l, cfg.late_ratio, rng);

  add_prefix_wins(ci.g, ch2, 1, c2a, cfg.n_prefix_wins, cfg.st_b, cfg.sc_b, cfg.late_ratio, rng);
  add_win(ci.g, ch2, c2b - 300000, a20, cfg.st_b, cfg.sc_b, cfg.late_ratio, rng);
  add_win(ci.g, ch2, a20 + 1, min(b20, m21), cfg.st_c, cfg.sc_c, cfg.late_ratio, rng);
  add_win(ci.g, ch2, max(b20, m21) + 1, len2, cfg.st_l, cfg.sc_l, cfg.late_ratio, rng);

  ci.g.q2 = Ui(cfg.q2_lo, cfg.q2_hi);
  ci.g.q3 = Ui(cfg.q3_lo, cfg.q3_hi);
  ci.g.phase_switch = Ud(cfg.psw_lo, cfg.psw_hi);
  ci.g.swap_prior = Ud(cfg.swap_lo, cfg.swap_hi);

  vector<array<int, 3>> ptrs;
  ptrs.push_back({bridges[0], linears[0], circles[0]});
  ptrs.push_back({bridges[0], bridges[2], linears[2]});
  ptrs.push_back({bridges[1], bridges[3], linears[1]});
  add_pools_with_structure(ci, geoms, ptrs, rng);
  return ci;
}

CallInstance gen_homolog_cancel(mt19937_64& rng, const PanelConfig& cfg) {
  CallInstance ci;
  auto Ui = [&](int a, int b) { return uniform_int_distribution<int>(a, b)(rng); };
  auto Ud = [&](double a, double b) { return uniform_real_distribution<double>(a, b)(rng); };

  int len = Ui(25, 60) * 1000000;
  int c1 = (int)(len * 0.28), c2 = c1 + 2500000;
  int chr_id = Ui(1, 22);
  ci.g.chromosomes.push_back({chr_id, len, c1, c2, Ud(cfg.flip_lo, cfg.flip_hi)});

  int a = c2 + (int)((len - c2) * Ud(0.32, 0.38));
  int b = a + (int)((len - c2) * Ud(0.30, 0.36));
  int jit = Ui(-250000, 250000);
  ci.g.intervals.push_back({chr_id, 0, 1, a});
  ci.g.intervals.push_back({chr_id, 0, a + 1, b});
  ci.g.intervals.push_back({chr_id, 0, b + 1, len});
  ci.g.intervals.push_back({chr_id, 1, 1, a + jit});
  ci.g.intervals.push_back({chr_id, 1, a + jit + 1, b + jit});
  ci.g.intervals.push_back({chr_id, 1, b + jit + 1, len});

  ci.joins.push_back({2, 3});
  ci.joins.push_back({8, 9});

  Genome tmp = ci.g;
  tmp.get_derivative_genome(ci.joins);
  auto geoms = extract_geometries(tmp);

  set<pair<int, int>> used_sites;
  vector<int> bridges, linears, circles;
  for (const auto& pg : geoms) {
    if (pg.cls == CLS_BRIDGE) {
      bridges.push_back(pg.pid);
      int ns = 2;
      for (int i = 0; i < ns; ++i) {
        double frac = (i + 0.5) / ns + Ud(-0.07, 0.07);
        Site st;
        if (pick_site_at_frac(pg, ci.g, frac, used_sites, Ud(0.4, 1.8), st)) ci.g.sites.push_back(st);
      }
    } else if (pg.cls == CLS_LINEAR) linears.push_back(pg.pid);
    else circles.push_back(pg.pid);
  }

  add_prefix_wins(ci.g, chr_id, 1, c1, cfg.n_prefix_wins, cfg.st_b, cfg.sc_b, cfg.late_ratio, rng);
  int mid_arm = c2 + (a - c2) / 2;
  add_win(ci.g, chr_id, c2 - 500000, mid_arm, cfg.st_b, cfg.sc_b, cfg.late_ratio, rng);
  add_win(ci.g, chr_id, mid_arm + 1, min(a, a + jit), cfg.st_b, cfg.sc_b, cfg.late_ratio, rng);
  add_win(ci.g, chr_id, max(a, a + jit) + 1, min(b, b + jit), cfg.st_c, cfg.sc_c, cfg.late_ratio, rng);
  add_win(ci.g, chr_id, max(b, b + jit) + 1, len, cfg.st_l, cfg.sc_l, cfg.late_ratio, rng);

  ci.g.q2 = Ui(cfg.q2_lo, cfg.q2_hi);
  ci.g.q3 = Ui(cfg.q3_lo, cfg.q3_hi);
  ci.g.phase_switch = Ud(cfg.psw_lo, cfg.psw_hi);
  ci.g.swap_prior = Ud(cfg.swap_lo, cfg.swap_hi);

  vector<array<int, 3>> ptrs;
  ptrs.push_back({bridges[0], linears[0], circles[0]});
  ptrs.push_back({bridges[0], bridges[1], linears[1]});
  add_pools_with_structure(ci, geoms, ptrs, rng);
  return ci;
}

CallInstance gen_circles(mt19937_64& rng, const PanelConfig& cfg) {
  CallInstance ci;
  auto Ui = [&](int a, int b) { return uniform_int_distribution<int>(a, b)(rng); };
  auto Ud = [&](double a, double b) { return uniform_real_distribution<double>(a, b)(rng); };

  int len = Ui(30, 60) * 1000000;
  int c1 = (int)(len * 0.24), c2 = c1 + 2000000;
  int chr_id = Ui(1, 22);
  ci.g.chromosomes.push_back({chr_id, len, c1, c2, Ud(cfg.flip_lo, cfg.flip_hi)});

  int step = (len - c2) / 5;
  ci.g.intervals.push_back({chr_id, 0, 1, c2 + step});
  ci.g.intervals.push_back({chr_id, 0, c2 + step + 1, c2 + 2 * step});
  ci.g.intervals.push_back({chr_id, 0, c2 + 2 * step + 1, c2 + 3 * step});
  ci.g.intervals.push_back({chr_id, 0, c2 + 3 * step + 1, c2 + 4 * step});
  ci.g.intervals.push_back({chr_id, 0, c2 + 4 * step + 1, len});
  ci.g.intervals.push_back({chr_id, 1, 1, c2 + 2 * step});
  ci.g.intervals.push_back({chr_id, 1, c2 + 2 * step + 1, c2 + 4 * step});
  ci.g.intervals.push_back({chr_id, 1, c2 + 4 * step + 1, len});

  ci.joins.push_back({2, 3});
  ci.joins.push_back({4, 6});
  ci.joins.push_back({5, 7});
  ci.joins.push_back({12, 13});

  Genome tmp = ci.g;
  tmp.get_derivative_genome(ci.joins);
  auto geoms = extract_geometries(tmp);

  set<pair<int, int>> used_sites;
  vector<int> bridges, linears, circles;
  for (const auto& pg : geoms) {
    if (pg.cls == CLS_BRIDGE) {
      bridges.push_back(pg.pid);
      int ns = Ui(1, 2);
      for (int i = 0; i < ns; ++i) {
        double frac = (i + 0.5) / ns + Ud(-0.08, 0.08);
        Site st;
        if (pick_site_at_frac(pg, ci.g, frac, used_sites, Ud(0.4, 1.8), st)) ci.g.sites.push_back(st);
      }
    } else if (pg.cls == CLS_LINEAR) linears.push_back(pg.pid);
    else circles.push_back(pg.pid);
  }

  add_prefix_wins(ci.g, chr_id, 1, c1, cfg.n_prefix_wins, cfg.st_b, cfg.sc_b, cfg.late_ratio, rng);
  add_win(ci.g, chr_id, c2 - 400000, c2 + step, cfg.st_b, cfg.sc_b, cfg.late_ratio, rng);
  add_win(ci.g, chr_id, c2 + step + 1, c2 + 2 * step, cfg.st_c, cfg.sc_c, cfg.late_ratio, rng);
  add_win(ci.g, chr_id, c2 + 2 * step + 1, c2 + 3 * step, cfg.st_c, cfg.sc_c, cfg.late_ratio, rng);
  add_win(ci.g, chr_id, c2 + 3 * step + 1, c2 + 4 * step, cfg.st_c, cfg.sc_c, cfg.late_ratio, rng);
  add_win(ci.g, chr_id, c2 + 4 * step + 1, len, cfg.st_l, cfg.sc_l, cfg.late_ratio, rng);

  ci.g.q2 = Ui(cfg.q2_lo, cfg.q2_hi);
  ci.g.q3 = Ui(cfg.q3_lo, cfg.q3_hi);
  ci.g.phase_switch = Ud(cfg.psw_lo, cfg.psw_hi);
  ci.g.swap_prior = Ud(cfg.swap_lo, cfg.swap_hi);

  vector<array<int, 3>> ptrs;
  ptrs.push_back({circles[0], bridges[0], linears[0]});
  ptrs.push_back({circles[0], circles[1], bridges[1]});
  add_pools_with_structure(ci, geoms, ptrs, rng);
  return ci;
}

CallInstance gen_multi_chrom(mt19937_64& rng, const PanelConfig& cfg) {
  CallInstance ci;
  auto Ui = [&](int a, int b) { return uniform_int_distribution<int>(a, b)(rng); };
  auto Ud = [&](double a, double b) { return uniform_real_distribution<double>(a, b)(rng); };

  int nchr = 3;
  int base_id = Ui(1, 18);
  vector<int> cids = {base_id, base_id + 1, base_id + 2};
  for (int c = 0; c < nchr; ++c) {
    int len = Ui(24, 50) * 1000000;
    int c1 = (int)(len * 0.28), c2 = c1 + 2000000;
    ci.g.chromosomes.push_back({cids[c], len, c1, c2, Ud(cfg.flip_lo, cfg.flip_hi)});
    int a = c2 + (len - c2) / 3;
    int b = c2 + 2 * (len - c2) / 3;
    int iv_start = ci.g.intervals.size();
    if (c == 0 || c == 2) {
      ci.g.intervals.push_back({cids[c], 0, 1, a});
      ci.g.intervals.push_back({cids[c], 0, a + 1, b});
      ci.g.intervals.push_back({cids[c], 0, b + 1, len});
      ci.joins.push_back({2 * (iv_start + 1), 2 * (iv_start + 1) + 1});
      ci.g.intervals.push_back({cids[c], 1, 1, (c == 0) ? b : a});
      ci.g.intervals.push_back({cids[c], 1, ((c == 0) ? b : a) + 1, len});
    } else {
      ci.g.intervals.push_back({cids[c], 0, 1, a});
      ci.g.intervals.push_back({cids[c], 0, a + 1, len});
      ci.g.intervals.push_back({cids[c], 1, 1, a});
      ci.g.intervals.push_back({cids[c], 1, a + 1, b});
      ci.g.intervals.push_back({cids[c], 1, b + 1, len});
      ci.joins.push_back({2 * (iv_start + 3), 2 * (iv_start + 3) + 1});
    }
    add_prefix_wins(ci.g, cids[c], 1, c1, cfg.n_prefix_wins, cfg.st_b, cfg.sc_b, cfg.late_ratio, rng);
    add_win(ci.g, cids[c], c2 - 400000, a, cfg.st_b, cfg.sc_b, cfg.late_ratio, rng);
    add_win(ci.g, cids[c], a + 1, b, cfg.st_c, cfg.sc_c, cfg.late_ratio, rng);
    add_win(ci.g, cids[c], b + 1, len, cfg.st_l, cfg.sc_l, cfg.late_ratio, rng);
  }

  Genome tmp = ci.g;
  tmp.get_derivative_genome(ci.joins);
  auto geoms = extract_geometries(tmp);

  set<pair<int, int>> used_sites;
  vector<int> bridges, linears, circles;
  for (const auto& pg : geoms) {
    if (pg.cls == CLS_BRIDGE) {
      bridges.push_back(pg.pid);
      int ns = Ui(1, 2);
      for (int i = 0; i < ns; ++i) {
        double frac = (i + 0.5) / ns + Ud(-0.07, 0.07);
        Site st;
        if (pick_site_at_frac(pg, ci.g, frac, used_sites, Ud(0.4, 1.8), st)) ci.g.sites.push_back(st);
      }
    } else if (pg.cls == CLS_LINEAR) linears.push_back(pg.pid);
    else circles.push_back(pg.pid);
  }

  ci.g.q2 = Ui(cfg.q2_lo, cfg.q2_hi);
  ci.g.q3 = Ui(cfg.q3_lo, cfg.q3_hi);
  ci.g.phase_switch = Ud(cfg.psw_lo, cfg.psw_hi);
  ci.g.swap_prior = Ud(cfg.swap_lo, cfg.swap_hi);

  vector<array<int, 3>> ptrs;
  ptrs.push_back({bridges[0], linears[2], circles[0]});
  ptrs.push_back({bridges[2], linears[4], circles[1]});
  ptrs.push_back({bridges[4], linears[0], bridges[0]});
  ptrs.push_back({bridges[1], bridges[3], linears[1]});
  add_pools_with_structure(ci, geoms, ptrs, rng);
  return ci;
}

CallInstance gen_mixed(mt19937_64& rng, const PanelConfig& cfg) {
  CallInstance ci;
  auto Ui = [&](int a, int b) { return uniform_int_distribution<int>(a, b)(rng); };
  auto Ud = [&](double a, double b) { return uniform_real_distribution<double>(a, b)(rng); };

  int ch1 = Ui(1, 11), ch2 = Ui(12, 22);
  int len1 = Ui(25, 55) * 1000000, len2 = Ui(25, 55) * 1000000;
  int c1a = (int)(len1 * 0.28), c1b = c1a + 2000000;
  int c2a = (int)(len2 * 0.28), c2b = c2a + 2000000;
  ci.g.chromosomes.push_back({ch1, len1, c1a, c1b, Ud(cfg.flip_lo, cfg.flip_hi)});
  ci.g.chromosomes.push_back({ch2, len2, c2a, c2b, Ud(cfg.flip_lo, cfg.flip_hi)});

  int a1 = c1b + (len1 - c1b) / 3, b1 = c1b + 2 * (len1 - c1b) / 3;
  int a2 = c2b + (len2 - c2b) / 3, b2 = c2b + 2 * (len2 - c2b) / 3;
  ci.g.intervals.push_back({ch1, 0, 1, a1});
  ci.g.intervals.push_back({ch1, 0, a1 + 1, b1});
  ci.g.intervals.push_back({ch1, 0, b1 + 1, len1});
  ci.g.intervals.push_back({ch1, 1, 1, a1});
  ci.g.intervals.push_back({ch1, 1, a1 + 1, b1});
  ci.g.intervals.push_back({ch1, 1, b1 + 1, len1});
  ci.g.intervals.push_back({ch2, 0, 1, a2});
  ci.g.intervals.push_back({ch2, 0, a2 + 1, b2});
  ci.g.intervals.push_back({ch2, 0, b2 + 1, len2});
  ci.g.intervals.push_back({ch2, 1, 1, a2});
  ci.g.intervals.push_back({ch2, 1, a2 + 1, b2});
  ci.g.intervals.push_back({ch2, 1, b2 + 1, len2});

  ci.joins.push_back({1, 15});
  ci.joins.push_back({7, 9});
  ci.joins.push_back({2, 3});
  ci.joins.push_back({20, 21});

  Genome tmp = ci.g;
  tmp.get_derivative_genome(ci.joins);
  auto geoms = extract_geometries(tmp);

  set<pair<int, int>> used_sites;
  vector<int> bridges, linears, circles;
  for (const auto& pg : geoms) {
    if (pg.cls == CLS_BRIDGE) {
      bridges.push_back(pg.pid);
      int ns = Ui(1, 2);
      for (int i = 0; i < ns; ++i) {
        double frac = (i + 0.5) / ns + Ud(-0.07, 0.07);
        Site st;
        if (pick_site_at_frac(pg, ci.g, frac, used_sites, Ud(0.4, 1.8), st)) ci.g.sites.push_back(st);
      }
    } else if (pg.cls == CLS_LINEAR) linears.push_back(pg.pid);
    else circles.push_back(pg.pid);
  }

  add_prefix_wins(ci.g, ch1, 1, c1a, cfg.n_prefix_wins, cfg.st_b, cfg.sc_b, cfg.late_ratio, rng);
  add_win(ci.g, ch1, c1b - 400000, a1, cfg.st_b, cfg.sc_b, cfg.late_ratio, rng);
  add_win(ci.g, ch1, a1 + 1, b1, cfg.st_c, cfg.sc_c, cfg.late_ratio, rng);
  add_win(ci.g, ch1, b1 + 1, len1, cfg.st_l, cfg.sc_l, cfg.late_ratio, rng);
  add_prefix_wins(ci.g, ch2, 1, c2a, cfg.n_prefix_wins, cfg.st_b, cfg.sc_b, cfg.late_ratio, rng);
  add_win(ci.g, ch2, c2b - 400000, a2, cfg.st_b, cfg.sc_b, cfg.late_ratio, rng);
  add_win(ci.g, ch2, a2 + 1, b2, cfg.st_c, cfg.sc_c, cfg.late_ratio, rng);
  add_win(ci.g, ch2, b2 + 1, len2, cfg.st_l, cfg.sc_l, cfg.late_ratio, rng);

  ci.g.q2 = Ui(cfg.q2_lo, cfg.q2_hi);
  ci.g.q3 = Ui(cfg.q3_lo, cfg.q3_hi);
  ci.g.phase_switch = Ud(cfg.psw_lo, cfg.psw_hi);
  ci.g.swap_prior = Ud(cfg.swap_lo, cfg.swap_hi);

  vector<array<int, 3>> ptrs;
  ptrs.push_back({bridges[0], linears[0], circles[0]});
  ptrs.push_back({bridges[0], bridges[1], linears[1]});
  ptrs.push_back({bridges[2], bridges[3], linears[2]});
  add_pools_with_structure(ci, geoms, ptrs, rng);
  return ci;
}

// =========================================================================
// 10-call Unscored Boundary Panel covering every domain & mathematical edge case
// =========================================================================
vector<pair<CallInstance, bool>> build_boundary_skeletons(mt19937_64& rng) {
  vector<pair<CallInstance, bool>> out; // (call, require_equal_uv)

  // Boundary 0: Max chromosomes (C=7) and max pools (M=14), low-treewidth independent components
  {
    CallInstance ci;
    int ids[7] = {1, 4, 7, 11, 14, 18, 22};
    vector<array<int, 3>> ptrs;
    for (int c = 0; c < 7; ++c) {
      int len = 30000000;
      ci.g.chromosomes.push_back({ids[c], len, 8000000, 10000000, 0.25 + 0.03 * c});
      int base = ci.g.intervals.size();
      ci.g.intervals.push_back({ids[c], 0, 1, 18000000});
      ci.g.intervals.push_back({ids[c], 0, 18000001, 24000000});
      ci.g.intervals.push_back({ids[c], 0, 24000001, len});
      ci.joins.push_back({2 * (base + 1), 2 * (base + 1) + 1}); // circle
      ci.g.intervals.push_back({ids[c], 1, 1, 20000000});
      ci.g.intervals.push_back({ids[c], 1, 20000001, len});
      add_win(ci.g, ids[c], 10000001, 18000000, 0.35, 0.6, 0.5, rng);
      add_win(ci.g, ids[c], 18000001, 24000000, 0.35, 0.6, 0.5, rng);
    }
    Genome tmp = ci.g;
    tmp.get_derivative_genome(ci.joins);
    auto geoms = extract_geometries(tmp);
    set<pair<int, int>> used_s;
    vector<vector<int>> cb(7), cl(7), cc(7);
    unordered_map<int, int> id2c;
    for (int c = 0; c < 7; ++c) id2c[ids[c]] = c;
    for (const auto& pg : geoms) {
      int c = id2c[pg.arm_segs[0].chr];
      if (pg.cls == CLS_BRIDGE) {
        cb[c].push_back(pg.pid);
        Site st;
        pick_site_at_frac(pg, ci.g, 0.45, used_s, 1.0, st);
        ci.g.sites.push_back(st);
      } else if (pg.cls == CLS_LINEAR) cl[c].push_back(pg.pid);
      else cc[c].push_back(pg.pid);
    }
    for (int c = 0; c < 7; ++c) {
      ptrs.push_back({cb[c][0], cl[c][0], cc[c][0]});
      ptrs.push_back({cb[c][0], cb[c][1], cl[c][1]});
    }
    ci.g.q2 = 45; ci.g.q3 = 55; ci.g.phase_switch = 0.25; ci.g.swap_prior = 0.5;
    add_pools_with_structure(ci, geoms, ptrs, rng);
    out.push_back({std::move(ci), false});
  }

  // Boundary 1: 64-bit physical length overflow (> 2^31-1 bp after 3 long BFB cycles)
  {
    CallInstance ci;
    int len = 250000000;
    ci.g.chromosomes.push_back({1, len, 1000000, 2000000, 0.3});
    ci.g.chromosomes.push_back({2, len, 1000000, 2000000, 0.3});
    // Chr 1 h0: iv0=[1, 240M] (cent), iv1=[240M+1, 250M] (linear)
    ci.g.intervals.push_back({1, 0, 1, 240000000});
    ci.g.intervals.push_back({1, 0, 240000001, len});
    // Chr 1 h1: iv2=[1, 150M] (cent), iv3=[150M+1, 200M] (circle), iv4=[200M+1, 250M] (linear)
    ci.g.intervals.push_back({1, 1, 1, 150000000});
    ci.g.intervals.push_back({1, 1, 150000001, 200000000});
    ci.g.intervals.push_back({1, 1, 200000001, len});
    // Chr 2 h0: iv5=[1, 10M] (cent), iv6=[10M+1, 248M] (joined to iv0!), iv7=[248M+1, 250M] (linear)
    ci.g.intervals.push_back({2, 0, 1, 10000000});
    ci.g.intervals.push_back({2, 0, 10000001, 248000000});
    ci.g.intervals.push_back({2, 0, 248000001, len});
    // Chr 2 h1: iv8=[1, 120M], iv9=[120M+1, 250M]
    ci.g.intervals.push_back({2, 1, 1, 120000000});
    ci.g.intervals.push_back({2, 1, 120000001, len});
    // Join iv0(1) to iv6(12) -> arm length = 238M + 238M = 476M! After 3 long cycles with q2=15,q3=15 -> ~3.2B > INT_MAX!
    ci.joins.push_back({1, 12});
    ci.joins.push_back({6, 7}); // circle iv3
    Genome tmp = ci.g;
    tmp.get_derivative_genome(ci.joins);
    auto geoms = extract_geometries(tmp);
    set<pair<int, int>> used_s;
    vector<int> br, li, ci_p;
    for (const auto& pg : geoms) {
      if (pg.cls == CLS_BRIDGE) {
        br.push_back(pg.pid);
        Site st;
        pick_site_at_frac(pg, ci.g, 0.05, used_s, 1.5, st);
        ci.g.sites.push_back(st);
      } else if (pg.cls == CLS_LINEAR) li.push_back(pg.pid);
      else ci_p.push_back(pg.pid);
    }
    add_win(ci.g, 1, 2000001, 240000000, 0.3, 0.5, 0.5, rng);
    add_win(ci.g, 2, 10000001, 248000000, 0.3, 0.5, 0.5, rng);
    ci.g.q2 = 15; ci.g.q3 = 15; ci.g.phase_switch = 0.2; ci.g.swap_prior = 0.5;
    add_pools_with_structure(ci, geoms, {{br[0], li[0], ci_p[0]}, {br[0], br[1], li[1]}}, rng);
    out.push_back({std::move(ci), false});
  }

  // Boundary 2: Max intervals (N=200), max windows (W=200), 4 sites/bridge (K=56 <= 80)
  {
    CallInstance ci;
    int ids[7] = {2, 5, 8, 12, 15, 19, 21};
    // 7 chroms -> 14 homologs; split into 200 intervals total: 14*14 = 196 + 4 = 200!
    // On each homolog: chain first 10 intervals into bridge arm, next 2 into circle (on hap 0), rest chained into linear!
    for (int c = 0; c < 7; ++c) {
      int len = 140000000;
      ci.g.chromosomes.push_back({ids[c], len, 4000000, 6000000, 0.3});
      for (int h = 0; h < 2; ++h) {
        int cnt = (c < 2 && h == 0) ? 16 : 14;
        // Total = 2*16 + 12*14 = 32 + 168 = 200!
        int step = len / cnt;
        int base = ci.g.intervals.size();
        for (int i = 0; i < cnt; ++i) {
          int lo = i * step + 1;
          int hi = (i + 1 == cnt) ? len : (i + 1) * step;
          ci.g.intervals.push_back({ids[c], h, lo, hi});
        }
        // Bridge: chain iv[0..7] -> joins (2*i+1, 2*(i+1)) for i=0..6
        for (int i = 0; i < 7; ++i) ci.joins.push_back({2 * (base + i) + 1, 2 * (base + i + 1)});
        // Circle on iv[8] (self-loop) if h==0, else join iv[8..cnt-1] into linear
        if (h == 0) {
          ci.joins.push_back({2 * (base + 8), 2 * (base + 8) + 1});
          for (int i = 9; i + 1 < cnt; ++i) ci.joins.push_back({2 * (base + i) + 1, 2 * (base + i + 1)});
        } else {
          for (int i = 8; i + 1 < cnt; ++i) ci.joins.push_back({2 * (base + i) + 1, 2 * (base + i + 1)});
        }
      }
      // Windows: 28 per chr (plus 4 extra on chr 0) = 200 windows!
      int nw = (c == 0) ? 32 : 28;
      int wstep = len / nw;
      for (int i = 0; i < nw; ++i) {
        int lo = i * wstep + 1;
        int hi = (i + 1 == nw) ? len : (i + 1) * wstep;
        add_win(ci.g, ids[c], lo, hi, 0.5, 0.8, 0.5, rng);
      }
    }
    Genome tmp = ci.g;
    tmp.get_derivative_genome(ci.joins);
    auto geoms = extract_geometries(tmp);
    set<pair<int, int>> used_s;
    vector<vector<int>> cb(7), cl(7), cc(7);
    unordered_map<int, int> id2c;
    for (int c = 0; c < 7; ++c) id2c[ids[c]] = c;
    for (const auto& pg : geoms) {
      int c = id2c[pg.arm_segs[0].chr];
      if (pg.cls == CLS_BRIDGE) {
        cb[c].push_back(pg.pid);
        for (int s = 0; s < 4; ++s) {
          Site st;
          pick_site_at_frac(pg, ci.g, 0.15 + 0.22 * s, used_s, 0.5 + 0.4 * s, st);
          ci.g.sites.push_back(st);
        }
      } else if (pg.cls == CLS_LINEAR) cl[c].push_back(pg.pid);
      else cc[c].push_back(pg.pid);
    }
    vector<array<int, 3>> ptrs;
    for (int c = 0; c < 7; ++c) ptrs.push_back({cb[c][0], cl[c][0], cc[c][0]});
    ci.g.q2 = 50; ci.g.q3 = 40; ci.g.phase_switch = 0.2; ci.g.swap_prior = 0.5;
    add_pools_with_structure(ci, geoms, ptrs, rng);
    out.push_back({std::move(ci), false});
  }

  // Boundary 3: Proximal boundary cuts (b_1 = 0) on both increasing (after=last) & decreasing (after=first-1) bridges
  {
    CallInstance ci;
    ci.g.chromosomes.push_back({3, 20000000, 9000000, 10000000, 0.35});
    // Hap 0 (inc bridge): [1, 16M] (cent), [16M+1, 18M] (circle), [18M+1, 20M] (linear)
    ci.g.intervals.push_back({3, 0, 1, 16000000});
    ci.g.intervals.push_back({3, 0, 16000001, 18000000});
    ci.g.intervals.push_back({3, 0, 18000001, 20000000});
    // Hap 1 (dec bridge): [1, 3M] (linear), [3M+1, 20M] (cent, tel at 20M -> dec!)
    ci.g.intervals.push_back({3, 1, 1, 3000000});
    ci.g.intervals.push_back({3, 1, 3000001, 20000000});
    ci.joins.push_back({2, 3}); // circle iv1
    // Explicit proximal boundary sites!
    ci.g.sites.push_back({0, 10000000, 1.2}); // after == last -> b1 = 0 (inc!)
    ci.g.sites.push_back({0, 13000000, 0.8});
    ci.g.sites.push_back({4, 8999999, 1.2});  // after == first-1 -> b1 = 0 (dec!)
    ci.g.sites.push_back({4, 6000000, 0.8});
    add_win(ci.g, 3, 3000001, 8999999, 0.3, 0.5, 0.5, rng);
    add_win(ci.g, 3, 10000001, 16000000, 0.3, 0.5, 0.5, rng);
    add_win(ci.g, 3, 16000001, 20000000, 0.3, 0.5, 0.5, rng);
    ci.g.q2 = 50; ci.g.q3 = 50; ci.g.phase_switch = 0.3; ci.g.swap_prior = 0.4;
    Genome tmp = ci.g; tmp.get_derivative_genome(ci.joins);
    auto geoms = extract_geometries(tmp);
    vector<int> br, li, cc;
    for (auto& pg : geoms) {
      if (pg.cls == CLS_BRIDGE) br.push_back(pg.pid);
      else if (pg.cls == CLS_LINEAR) li.push_back(pg.pid);
      else cc.push_back(pg.pid);
    }
    add_pools_with_structure(ci, geoms, {{br[0], li[0], cc[0]}, {br[0], br[1], li[1]}}, rng);
    out.push_back({std::move(ci), false});
  }

  // Boundary 4: Exact fold-junction tie-break (|14M - 17M| == |20M - 17M| -> must pick 14M!)
  {
    CallInstance ci;
    ci.g.chromosomes.push_back({6, 30000000, 4000000, 6000000, 0.3});
    // Hap 0: arm [6000001, 20000000] -> L0 = 14,000,000! Site after=14000000 -> b1 = 8,000,000!
    // bit1=1 -> L1 = 20M, folds={14M}. q2=30 -> r2=6M (|14M-6M|=8M > 5M, no hit!).
    // bit2=1 -> L2 = 34M, folds={14M, 20M, 26M}. q3=50 -> r3=17M! Exact tie |14M-17M|=|20M-17M|=3M <= 8.5M!
    ci.g.intervals.push_back({6, 0, 1, 20000000});
    ci.g.intervals.push_back({6, 0, 20000001, 25000000});
    ci.g.intervals.push_back({6, 0, 25000001, 30000000});
    ci.g.intervals.push_back({6, 1, 1, 16000000}); // L0 = 10M
    ci.g.intervals.push_back({6, 1, 16000001, 30000000});
    ci.joins.push_back({2, 3}); // circle iv1
    ci.g.sites.push_back({0, 14000000, 1.5}); // b1 = 8,000,000 on L0=14,000,000
    ci.g.sites.push_back({3, 9000000, 1.0});  // b1 = 3,000,000 on L0=10,000,000
    add_win(ci.g, 6, 6000001, 14000000, 0.25, 0.5, 0.5, rng);
    add_win(ci.g, 6, 14000001, 20000000, 0.25, 0.5, 0.5, rng);
    add_win(ci.g, 6, 20000001, 30000000, 0.35, 0.5, 0.5, rng);
    ci.g.q2 = 30; ci.g.q3 = 50; ci.g.phase_switch = 0.2; ci.g.swap_prior = 0.5;
    Genome tmp = ci.g; tmp.get_derivative_genome(ci.joins);
    auto geoms = extract_geometries(tmp);
    vector<int> br, li, cc;
    for (auto& pg : geoms) {
      if (pg.cls == CLS_BRIDGE) br.push_back(pg.pid);
      else if (pg.cls == CLS_LINEAR) li.push_back(pg.pid);
      else cc.push_back(pg.pid);
    }
    add_pools_with_structure(ci, geoms, {{br[0], li[0], cc[0]}, {br[0], br[1], li[1]}}, rng);
    out.push_back({std::move(ci), false});
  }

  // Boundary 5: Zero-gap centromeric arm (last == hi increasing AND first == lo decreasing)
  {
    CallInstance ci;
    ci.g.chromosomes.push_back({9, 24000000, 10000000, 12000000, 0.35});
    // Hap 0: iv0=[1, 12000000] (last==hi!), iv1=[12000001, 17000000] (joined inverted (1,3)!),
    //        iv2=[17000001, 20000000] (circle), iv3=[20000001, 24000000] (linear)
    ci.g.intervals.push_back({9, 0, 1, 12000000});
    ci.g.intervals.push_back({9, 0, 12000001, 17000000});
    ci.g.intervals.push_back({9, 0, 17000001, 20000000});
    ci.g.intervals.push_back({9, 0, 20000001, 24000000});
    // Hap 1: iv4=[1, 4000000] (linear), iv5=[4000001, 9999999] (joined to iv6!), iv6=[10000000, 24000000] (first==lo!)
    ci.g.intervals.push_back({9, 1, 1, 4000000});
    ci.g.intervals.push_back({9, 1, 4000001, 9999999});
    ci.g.intervals.push_back({9, 1, 10000000, 24000000});
    ci.joins.push_back({1, 3});   // iv0(inc, 0 arm bases) -> iv1(dec)
    ci.joins.push_back({4, 5});   // circle iv2
    ci.joins.push_back({12, 10}); // iv6(dec, 0 arm bases) -> iv5(inc)
    ci.g.sites.push_back({1, 14500000, 1.0});
    ci.g.sites.push_back({5, 7000000, 1.0});
    add_win(ci.g, 9, 4000001, 9999999, 0.3, 0.6, 0.5, rng);
    add_win(ci.g, 9, 12000001, 17000000, 0.3, 0.6, 0.5, rng);
    add_win(ci.g, 9, 17000001, 24000000, 0.3, 0.6, 0.5, rng);
    ci.g.q2 = 45; ci.g.q3 = 60; ci.g.phase_switch = 0.25; ci.g.swap_prior = 0.5;
    Genome tmp = ci.g; tmp.get_derivative_genome(ci.joins);
    auto geoms = extract_geometries(tmp);
    vector<int> br, li, cc;
    for (auto& pg : geoms) {
      if (pg.cls == CLS_BRIDGE) br.push_back(pg.pid);
      else if (pg.cls == CLS_LINEAR) li.push_back(pg.pid);
      else cc.push_back(pg.pid);
    }
    add_pools_with_structure(ci, geoms, {{br[0], li[0], cc[0]}, {br[0], br[1], li[1]}}, rng);
    out.push_back({std::move(ci), false});
  }

  // Boundary 6: Multi-interval translocated inverted G1 circle + 0-telomere linear acentric
  {
    CallInstance ci;
    ci.g.chromosomes.push_back({10, 24000000, 5000000, 7000000, 0.3});
    ci.g.chromosomes.push_back({13, 24000000, 5000000, 7000000, 0.4});
    // Chr 10 h0: iv0=[1,11M] (bridge), iv1=[11M+1,15M] (circle part 1), iv2=[15M+1,19M] (0-tel linear!), iv3=[19M+1,24M] (1-tel linear)
    ci.g.intervals.push_back({10, 0, 1, 11000000});
    ci.g.intervals.push_back({10, 0, 11000001, 15000000});
    ci.g.intervals.push_back({10, 0, 15000001, 19000000});
    ci.g.intervals.push_back({10, 0, 19000001, 24000000});
    // Chr 10 h1: iv4=[1,14M], iv5=[14M+1,24M]
    ci.g.intervals.push_back({10, 1, 1, 14000000});
    ci.g.intervals.push_back({10, 1, 14000001, 24000000});
    // Chr 13 h0: iv6=[1,11M], iv7=[11M+1,16M] (circle part 2), iv8=[16M+1,24M]
    ci.g.intervals.push_back({13, 0, 1, 11000000});
    ci.g.intervals.push_back({13, 0, 11000001, 16000000});
    ci.g.intervals.push_back({13, 0, 16000001, 24000000});
    // Chr 13 h1: iv9=[1,12M], iv10=[12M+1,17M] (circle part 3), iv11=[17M+1,24M]
    ci.g.intervals.push_back({13, 1, 1, 12000000});
    ci.g.intervals.push_back({13, 1, 12000001, 17000000});
    ci.g.intervals.push_back({13, 1, 17000001, 24000000});
    // 3-interval translocated inverted circle: iv1(2,3) -> iv7(15,14) -> iv10(20,21) -> iv1(2)!
    ci.joins.push_back({3, 15});
    ci.joins.push_back({14, 20});
    ci.joins.push_back({21, 2});
    // iv2 (nodes 4,5) has NO junctions and NO telomeres -> 0-telomere linear acentric!
    Genome tmp = ci.g; tmp.get_derivative_genome(ci.joins);
    auto geoms = extract_geometries(tmp);
    set<pair<int, int>> used_s;
    vector<int> br, li, cc;
    for (auto& pg : geoms) {
      if (pg.cls == CLS_BRIDGE) {
        br.push_back(pg.pid);
        Site st; pick_site_at_frac(pg, ci.g, 0.5, used_s, 1.0, st);
        ci.g.sites.push_back(st);
      } else if (pg.cls == CLS_LINEAR) li.push_back(pg.pid);
      else cc.push_back(pg.pid);
    }
    add_win(ci.g, 10, 7000001, 19000000, 0.35, 0.6, 0.5, rng);
    add_win(ci.g, 13, 7000001, 17000000, 0.35, 0.6, 0.5, rng);
    ci.g.q2 = 40; ci.g.q3 = 65; ci.g.phase_switch = 0.25; ci.g.swap_prior = 0.5;
    add_pools_with_structure(ci, geoms, {{br[0], li[0], cc[0]}, {br[1], li[4], cc[0]}}, rng);
    out.push_back({std::move(ci), false});
  }

  // Boundary 7: Extreme covariate bounds (q2=15, q3=80 hitting mirrored fold 2L1-L0,
  // flip=0.1/0.5, psw=0.5, swap=0.8, st=0.05, sc=20.0, weights=0.1 and 2.0)
  {
    CallInstance ci;
    ci.g.chromosomes.push_back({16, 26000000, 4000000, 6000000, 0.1});
    ci.g.chromosomes.push_back({17, 26000000, 4000000, 6000000, 0.5});
    ci.g.intervals.push_back({16, 0, 1, 16000000}); // L0 = 10M
    ci.g.intervals.push_back({16, 0, 16000001, 21000000});
    ci.g.intervals.push_back({16, 0, 21000001, 26000000});
    ci.g.intervals.push_back({16, 1, 1, 16000000});
    ci.g.intervals.push_back({16, 1, 16000001, 26000000});
    ci.g.intervals.push_back({17, 0, 1, 16000000});
    ci.g.intervals.push_back({17, 0, 16000001, 26000000});
    ci.g.intervals.push_back({17, 1, 1, 16000000});
    ci.g.intervals.push_back({17, 1, 16000001, 26000000});
    ci.joins.push_back({2, 3});
    // b1 = 3M on L0=10M -> L1=17M, q2=15 -> r2=2.55M (no hit), L2=31.45M, folds={10M, 17M, 24M}.
    // q3=80 -> r3=25.16M -> hits mirrored fold 24M (|24M-25.16M|=1.16M <= 7.86M)!
    ci.g.sites.push_back({0, 9000000, 0.1});
    ci.g.sites.push_back({0, 12000000, 2.0});
    ci.g.sites.push_back({3, 11000000, 0.1});
    ci.g.sites.push_back({5, 11000000, 2.0});
    ci.g.sites.push_back({7, 11000000, 1.0});
    ci.g.windows.push_back({16, 6000001, 16000000, 0, 0, 0.05, 20.0});
    ci.g.late.push_back({Window{16, 6000001, 16000000, 0, 0, 0.05, 20.0},
                         Window{16, 6000001, 16000000, 0, 0, 20.0, 0.05}});
    ci.g.windows.push_back({17, 6000001, 26000000, 0, 0, 20.0, 0.05});
    ci.g.late.push_back({Window{17, 6000001, 26000000, 0, 0, 0.05, 0.05},
                         Window{17, 6000001, 26000000, 0, 0, 20.0, 20.0}});
    ci.g.q2 = 15; ci.g.q3 = 80; ci.g.phase_switch = 0.5; ci.g.swap_prior = 0.8;
    Genome tmp = ci.g; tmp.get_derivative_genome(ci.joins);
    auto geoms = extract_geometries(tmp);
    vector<int> br, li, cc;
    for (auto& pg : geoms) {
      if (pg.cls == CLS_BRIDGE) br.push_back(pg.pid);
      else if (pg.cls == CLS_LINEAR) li.push_back(pg.pid);
      else cc.push_back(pg.pid);
    }
    add_pools_with_structure(ci, geoms, {{br[0], li[0], cc[0]}, {br[1], br[2], li[1]}}, rng);
    out.push_back({std::move(ci), false});
  }

  // Boundary 8: All x_m == 0 (U_m == V_m for all pools -> a=0 conservation branch!) & q2=80, q3=15, psw=0.1, swap=0.2
  {
    CallInstance ci;
    ci.g.chromosomes.push_back({20, 20000000, 4000000, 6000000, 0.1});
    ci.g.intervals.push_back({20, 0, 1, 12000000});
    ci.g.intervals.push_back({20, 0, 12000001, 16000000});
    ci.g.intervals.push_back({20, 0, 16000001, 20000000});
    ci.g.intervals.push_back({20, 1, 1, 14000000});
    ci.g.intervals.push_back({20, 1, 14000001, 20000000});
    ci.joins.push_back({2, 3});
    ci.g.sites.push_back({0, 9000000, 1.0});
    ci.g.sites.push_back({3, 10000000, 1.0});
    add_win(ci.g, 20, 6000001, 12000000, 0.4, 0.8, 0.5, rng);
    add_win(ci.g, 20, 12000001, 20000000, 0.4, 0.8, 0.5, rng);
    ci.g.q2 = 80; ci.g.q3 = 15; ci.g.phase_switch = 0.1; ci.g.swap_prior = 0.2;
    Genome tmp = ci.g; tmp.get_derivative_genome(ci.joins);
    auto geoms = extract_geometries(tmp);
    vector<int> br, li, cc;
    for (auto& pg : geoms) {
      if (pg.cls == CLS_BRIDGE) br.push_back(pg.pid);
      else if (pg.cls == CLS_LINEAR) li.push_back(pg.pid);
      else cc.push_back(pg.pid);
    }
    add_pools_with_structure(ci, geoms, {{br[0], li[0], cc[0]}}, rng);
    out.push_back({std::move(ci), true}); // require U_m == V_m!
  }

  // Boundary 9: Tight 2-pool 2-probe bridge 4-cycle + 1-bp windows (lo == hi)
  {
    CallInstance ci;
    ci.g.chromosomes.push_back({22, 18000000, 4000000, 5000000, 0.4});
    ci.g.intervals.push_back({22, 0, 1, 10000000});
    ci.g.intervals.push_back({22, 0, 10000001, 14000000});
    ci.g.intervals.push_back({22, 0, 14000001, 18000000});
    ci.g.intervals.push_back({22, 1, 1, 10000000});
    ci.g.intervals.push_back({22, 1, 10000001, 14000000});
    ci.g.intervals.push_back({22, 1, 14000001, 18000000});
    ci.joins.push_back({2, 3});
    ci.joins.push_back({8, 9});
    ci.g.sites.push_back({0, 7000000, 0.9});
    ci.g.sites.push_back({0, 8800000, 1.1});
    ci.g.sites.push_back({3, 7500000, 1.0});
    // 1-bp windows at boundary bases!
    add_win(ci.g, 22, 5000000, 5000000, 0.3, 0.6, 0.5, rng);
    add_win(ci.g, 22, 5000001, 5000001, 0.3, 0.6, 0.5, rng);
    add_win(ci.g, 22, 8000000, 8000000, 0.3, 0.6, 0.5, rng);
    add_win(ci.g, 22, 12000000, 16000000, 0.3, 0.6, 0.5, rng);
    ci.g.q2 = 55; ci.g.q3 = 45; ci.g.phase_switch = 0.3; ci.g.swap_prior = 0.5;
    Genome tmp = ci.g; tmp.get_derivative_genome(ci.joins);
    auto geoms = extract_geometries(tmp);
    vector<int> br, li, cc;
    for (auto& pg : geoms) {
      if (pg.cls == CLS_BRIDGE) br.push_back(pg.pid);
      else if (pg.cls == CLS_LINEAR) li.push_back(pg.pid);
      else cc.push_back(pg.pid);
    }
    // Two pools sharing BOTH br[0] and cc[0] -> tight 4-cycle!
    add_pools_with_structure(ci, geoms, {{br[0], cc[0], li[0]}, {br[0], cc[0], br[1]}}, rng);
    out.push_back({std::move(ci), false});
  }

  return out;
}

struct ExecResult {
  bool ok = false;
  bool timed_out = false;
  int exit_code = -1;
  int term_sig = 0;
  double wall_sec = 0.0;
  string err;
};

ExecResult run_candidate(const string& exe_path, const string& cwd_path,
                         const string& in_path, const string& out_path,
                         const string& err_path, double timeout_sec) {
  ExecResult r;
  auto t0 = chrono::steady_clock::now();
  pid_t pid = fork();
  if (pid < 0) {
    r.err = "fork failed";
    return r;
  }
  if (pid == 0) {
    // Child process
    if (chdir(cwd_path.c_str()) != 0) _exit(126);
    int fd_in = open(in_path.c_str(), O_RDONLY);
    int fd_out = open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    int fd_err = open(err_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd_in < 0 || fd_out < 0 || fd_err < 0) _exit(126);
    dup2(fd_in, STDIN_FILENO);
    dup2(fd_out, STDOUT_FILENO);
    dup2(fd_err, STDERR_FILENO);
    close(fd_in); close(fd_out); close(fd_err);

    struct rlimit rl_as{RLIMIT_AS_BYTES, RLIMIT_AS_BYTES};
    setrlimit(RLIMIT_AS, &rl_as);
    struct rlimit rl_fs{RLIMIT_FSIZE_BYTES, RLIMIT_FSIZE_BYTES};
    setrlimit(RLIMIT_FSIZE, &rl_fs);

    char* argv[] = {const_cast<char*>(exe_path.c_str()), nullptr};
    execv(exe_path.c_str(), argv);
    _exit(127);
  }
  // Parent monitors with timeout
  int status = 0;
  while (true) {
    pid_t w = waitpid(pid, &status, WNOHANG);
    double elapsed = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    if (w == pid) {
      r.wall_sec = elapsed;
      if (WIFEXITED(status)) {
        r.exit_code = WEXITSTATUS(status);
        r.ok = (r.exit_code == 0);
        if (!r.ok) r.err = "non-zero exit code " + to_string(r.exit_code);
      } else if (WIFSIGNALED(status)) {
        r.term_sig = WTERMSIG(status);
        r.err = "terminated by signal " + to_string(r.term_sig);
      }
      return r;
    }
    if (elapsed > timeout_sec) {
      kill(pid, SIGKILL);
      waitpid(pid, &status, 0);
      r.wall_sec = elapsed;
      r.timed_out = true;
      r.err = "timed out after " + to_string(timeout_sec) + "s";
      return r;
    }
    usleep(5000); // 5ms poll
  }
}

bool files_byte_identical(const string& p1, const string& p2) {
  ifstream f1(p1, ios::binary), f2(p2, ios::binary);
  if (!f1 || !f2) return false;
  constexpr size_t BUF = 65536;
  vector<char> b1(BUF), b2(BUF);
  while (true) {
    f1.read(b1.data(), BUF);
    f2.read(b2.data(), BUF);
    streamsize n1 = f1.gcount(), n2 = f2.gcount();
    if (n1 != n2) return false;
    if (n1 == 0) return true;
    if (memcmp(b1.data(), b2.data(), n1) != 0) return false;
  }
}

struct PanelEvalResult {
  string name;
  int n_calls = 0;
  bool exec_ok = false;
  bool format_ok = false;
  bool conservation_ok = false;
  double wall_sec = 0.0;
  int cons_fail_count = 0;
  double max_cons_err = 0.0;
  double max_row_sum_err = 0.0;
  double losses[5] = {0, 0, 0, 0, 0};
  string err;
};

bool parse_double_strict(const string& tok, double& val) {
  if (tok.empty()) return false;
  char* endp = nullptr;
  errno = 0;
  val = strtod(tok.c_str(), &endp);
  if (endp != tok.c_str() + tok.size()) return false;
  if (!isfinite(val)) return false;
  return true;
}

PanelEvalResult evaluate_panel_output(
    const string& name,
    const vector<CallEvalData>& calls,
    const string& out_path,
    const ExecResult& er,
    bool scored) {
  PanelEvalResult pr;
  pr.name = name;
  pr.n_calls = calls.size();
  pr.exec_ok = er.ok;
  pr.wall_sec = er.wall_sec;
  if (!er.ok) {
    pr.err = er.err;
    return pr;
  }

  ifstream fin(out_path);
  if (!fin) {
    pr.err = "missing output file";
    return pr;
  }

  string line;
  pr.format_ok = true;
  pr.conservation_ok = true;
  static const double inv2t[3] = {0.5, 0.25, 0.125};

  for (size_t ci = 0; ci < calls.size(); ++ci) {
    const auto& ed = calls[ci];
    int n_rows = ed.P + ed.C;
    Probabilities pred(n_rows);
    for (int r = 0; r < n_rows; ++r) {
      if (!getline(fin, line)) {
        pr.format_ok = false;
        pr.err = "premature EOF at call " + to_string(ci) + " row " + to_string(r);
        return pr;
      }
      int expected_len = ed.row_sizes[r];
      pred[r].reserve(expected_len);
      // Tokenize whitespace strictly
      size_t pos = 0, L = line.size();
      double rsum = 0.0;
      while (pos < L) {
        while (pos < L && (line[pos] == ' ' || line[pos] == '\t' || line[pos] == '\r')) pos++;
        if (pos >= L) break;
        size_t start = pos;
        while (pos < L && line[pos] != ' ' && line[pos] != '\t' && line[pos] != '\r') pos++;
        double v = 0.0;
        if (!parse_double_strict(line.substr(start, pos - start), v) || v < 0.0 || v > 1.0) {
          pr.format_ok = false;
          pr.err = "invalid probability at call " + to_string(ci) + " row " + to_string(r);
          return pr;
        }
        pred[r].push_back(v);
        rsum += v;
      }
      if ((int)pred[r].size() != expected_len) {
        pr.format_ok = false;
        pr.err = "wrong row length at call " + to_string(ci) + " row " + to_string(r) +
                 " got " + to_string(pred[r].size()) + " expected " + to_string(expected_len);
        return pr;
      }
      double rerr = fabs(rsum - 1.0);
      pr.max_row_sum_err = max(pr.max_row_sum_err, rerr);
      if (rerr > ROW_SUM_TOL) {
        pr.format_ok = false;
        pr.err = "row sum error " + to_string(rerr) + " at call " + to_string(ci) + " row " + to_string(r);
        return pr;
      }
    }

    // Conservation check (applies to every call including boundary!)
    int M = ed.M;
    vector<double> x(M), y(M), z(M);
    double call_cerr = 0.0;
    for (int m = 0; m < M; ++m) {
      double s1 = 0.0, s2 = 0.0, s3 = 0.0;
      for (int slot = 0; slot < 3; ++slot) {
        auto [pid, lpi] = ed.pool_paths[m][slot];
        const auto& pm = ed.pmodels[pid];
        int npr = pm.probes.size();
        for (int s = 0; s < pm.n_states; ++s) {
          double p = pred[pid][s];
          auto cnt = pm.probe_c[s * npr + lpi];
          s1 += p * cnt[0];
          s2 += p * cnt[1];
          s3 += p * cnt[2];
        }
      }
      double E = ed.pool_obs[m][0];
      double U = ed.pool_obs[m][1];
      double V = ed.pool_obs[m][2];
      x[m] = V - U;
      y[m] = 2.0 * s1 - s2 - U;
      z[m] = s3 - V;
      call_cerr = max(call_cerr, fabs(s1 - E));
    }
    double num = 0.0, den = 0.0;
    for (int m = 0; m < M; ++m) {
      num += x[m] * (y[m] - z[m]);
      den += x[m] * x[m];
    }
    double a = 0.0;
    if (den > 0.0) {
      a = num / (2.0 * den);
      a = max(0.0, min(1.0, a));
    }
    for (int m = 0; m < M; ++m) {
      call_cerr = max(call_cerr, fabs(y[m] - a * x[m]));
      call_cerr = max(call_cerr, fabs(z[m] + a * x[m]));
    }
    pr.max_cons_err = max(pr.max_cons_err, call_cerr);
    if (call_cerr > CONS_TOL) {
      pr.conservation_ok = false;
      pr.cons_fail_count++;
    }

    if (scored) {
      double mb = 0.0, ml = 0.0, mc = 0.0;
      int nb = 0, nl = 0, nc = 0;
      for (int pid = 0; pid < ed.P; ++pid) {
        int ts = ed.true_path_state[pid];
        double brier = 0.0;
        for (int s = 0; s < ed.pmodels[pid].n_states; ++s) {
          double d = pred[pid][s] - (s == ts ? 1.0 : 0.0);
          brier += d * d;
        }
        if (ed.pmodels[pid].cls == CLS_BRIDGE) { mb += brier; nb++; }
        else if (ed.pmodels[pid].cls == CLS_LINEAR) { ml += brier; nl++; }
        else { mc += brier; nc++; }
      }
      double mp = 0.0;
      for (int c = 0; c < ed.C; ++c) {
        int tp = ed.true_chr_phase[c];
        double brier = 0.0;
        for (int s = 0; s < 4; ++s) {
          double d = pred[ed.P + c][s] - (s == tp ? 1.0 : 0.0);
          brier += d * d;
        }
        mp += brier;
      }
      double dm = 0.0;
      for (int w = 0; w < ed.W; ++w) {
        double dhat[3][2];
        for (int t = 0; t < 3; ++t) {
          dhat[t][0] = ed.base_win_d[w][0];
          dhat[t][1] = ed.base_win_d[w][1];
        }
        for (auto [pid, lwi] : ed.win_paths[w]) {
          const auto& pm = ed.pmodels[pid];
          int nw = pm.win_ids.size();
          for (int s = 0; s < pm.n_states; ++s) {
            double p = pred[pid][s];
            const auto& arr = pm.win_d[s * nw + lwi];
            for (int t = 0; t < 3; ++t) {
              dhat[t][0] += p * arr[t][0];
              dhat[t][1] += p * arr[t][1];
            }
          }
        }
        for (int t = 0; t < 3; ++t) {
          for (int h = 0; h < 2; ++h) {
            double diff = (dhat[t][h] - ed.win_true_d[w][t][h]) * inv2t[t];
            dm += diff * diff;
          }
        }
      }
      pr.losses[0] += mb / nb;
      pr.losses[1] += ml / nl;
      pr.losses[2] += mc / nc;
      pr.losses[3] += mp / ed.C;
      pr.losses[4] += dm / (6.0 * ed.W);
    }
  }

  // Verify NO extra stdout lines!
  if (getline(fin, line)) {
    pr.format_ok = false;
    pr.err = "extra trailing stdout lines";
    return pr;
  }

  if (scored && !calls.empty()) {
    for (int k = 0; k < 5; ++k) pr.losses[k] /= (double)calls.size();
  }
  return pr;
}

string json_escape(const string& s) {
  string out;
  for (char c : s) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else out += c;
  }
  return out;
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    cerr << "Usage: grader <exe_path> <run_dir> <results_json> <reward_txt>\n";
    return 1;
  }
  string exe_path = argv[1];
  string run_dir = argv[2];
  string results_path = argv[3];
  string reward_path = argv[4];

  string cwd_dir = run_dir + "/cwd";
  mkdir(run_dir.c_str(), 0700);
  mkdir(cwd_dir.c_str(), 0700);

  struct CheckCase {
    string id;
    string family;
    bool pass;
    string detail;
  };
  vector<CheckCase> cases;

  // 1. Boundary panel (10 unscored calls)
  PanelEvalResult boundary_res;
  {
    mt19937_64 rng(0x02AE758B00000000ULL);
    auto skels = build_boundary_skeletons(rng);
    vector<CallEvalData> evals;
    evals.reserve(skels.size());
    string in_p = run_dir + "/boundary.in";
    string out_p = run_dir + "/boundary.out";
    string err_p = run_dir + "/boundary.err";
    {
      ofstream fout(in_p);
      fout << skels.size() << '\n';
      for (auto& [ci, req_eq] : skels) {
        evals.push_back(build_and_simulate(ci, rng, req_eq));
        write_call(fout, ci);
      }
    }
    auto er = run_candidate(exe_path, cwd_dir, in_p, out_p, err_p, PANEL_WALL_LIMIT_SEC);
    boundary_res = evaluate_panel_output("boundary", evals, out_p, er, false);
    unlink(in_p.c_str()); unlink(out_p.c_str()); unlink(err_p.c_str());

    cases.push_back({"boundary_exec_format", "boundary",
                     boundary_res.exec_ok && boundary_res.format_ok,
                     boundary_res.err.empty() ? "OK" : boundary_res.err});
    cases.push_back({"boundary_conservation", "boundary",
                     boundary_res.exec_ok && boundary_res.format_ok && boundary_res.conservation_ok,
                     "max_err=" + to_string(boundary_res.max_cons_err) +
                     " fails=" + to_string(boundary_res.cons_fail_count)});
  }

  // 2. Ten scored panels + repeat check on translocation_relay
  PanelEvalResult scored_res[PANELS];
  bool relay_repeat_ok = false;
  double relay_repeat_sec = 0.0;
  string relay_repeat_detail;

  using Generator = CallInstance (*)(mt19937_64&, const PanelConfig&);
  static constexpr Generator generators[PANELS] = {
    gen_inversions, gen_translocation_relay, gen_homolog_cancel, gen_circles,
    gen_multi_chrom, gen_mixed, gen_inversions, gen_homolog_cancel,
    gen_circles, gen_mixed
  };

  for (int p = 0; p < PANELS; ++p) {
    string pname = SCOPE_KEYS[p + 1];
    mt19937_64 rng(0x02AE758B00000001ULL + p);
    vector<CallEvalData> evals;
    evals.reserve(SCORED_CALLS[p]);
    string in_p = run_dir + "/" + pname + ".in";
    string out_p = run_dir + "/" + pname + ".out";
    string err_p = run_dir + "/" + pname + ".err";
    {
      ofstream fout(in_p);
      fout << SCORED_CALLS[p] << '\n';
      for (int i = 0; i < SCORED_CALLS[p]; ++i) {
        auto ci = generators[p](rng, PANEL_CFGS[p]);
        evals.push_back(build_and_simulate(ci, rng, false));
        write_call(fout, ci);
      }
    }
    auto er = run_candidate(exe_path, cwd_dir, in_p, out_p, err_p, PANEL_WALL_LIMIT_SEC);
    scored_res[p] = evaluate_panel_output(pname, evals, out_p, er, true);

    cases.push_back({pname + "_exec_format", pname,
                     scored_res[p].exec_ok && scored_res[p].format_ok,
                     scored_res[p].err.empty() ? "OK" : scored_res[p].err});
    cases.push_back({pname + "_conservation", pname,
                     scored_res[p].exec_ok && scored_res[p].format_ok && scored_res[p].conservation_ok,
                     "max_err=" + to_string(scored_res[p].max_cons_err) +
                     " fails=" + to_string(scored_res[p].cons_fail_count)});

    for (int k = 0; k < 5; ++k) {
      bool pass = scored_res[p].exec_ok && scored_res[p].format_ok &&
                  (scored_res[p].losses[k] <= CEILINGS[p + 1][k]);
      ostringstream oss;
      oss << fixed << setprecision(7) << scored_res[p].losses[k]
          << " <= " << CEILINGS[p + 1][k];
      cases.push_back({pname + "_" + METRIC_KEYS[k], pname, pass, oss.str()});
    }

    // Repeatability check on translocation_relay (p == 1)
    if (p == 1) {
      string out2_p = run_dir + "/" + pname + "_rep.out";
      string err2_p = run_dir + "/" + pname + "_rep.err";
      auto er2 = run_candidate(exe_path, cwd_dir, in_p, out2_p, err2_p, PANEL_WALL_LIMIT_SEC);
      relay_repeat_sec = er2.wall_sec;
      if (scored_res[p].exec_ok && er2.ok && files_byte_identical(out_p, out2_p)) {
        relay_repeat_ok = true;
        relay_repeat_detail = "byte-identical";
      } else {
        relay_repeat_ok = false;
        relay_repeat_detail = !er2.ok ? ("repeat run failed: " + er2.err) : "stdout mismatch";
      }
      unlink(out2_p.c_str()); unlink(err2_p.c_str());
      cases.push_back({"translocation_relay_repeatability", "determinism",
                       relay_repeat_ok, relay_repeat_detail});
    }

    unlink(in_p.c_str()); unlink(out_p.c_str()); unlink(err_p.c_str());
  }

  // 3. Pooled averages & ceilings
  bool all_panels_valid = true;
  double pooled[5] = {0, 0, 0, 0, 0};
  for (int p = 0; p < PANELS; ++p) {
    if (!scored_res[p].exec_ok || !scored_res[p].format_ok) all_panels_valid = false;
    for (int k = 0; k < 5; ++k) pooled[k] += scored_res[p].losses[k] / PANELS;
  }
  for (int k = 0; k < 5; ++k) {
    bool pass = all_panels_valid && (pooled[k] <= CEILINGS[0][k]);
    ostringstream oss;
    oss << fixed << setprecision(7) << pooled[k] << " <= " << CEILINGS[0][k];
    cases.push_back({string("pooled_") + METRIC_KEYS[k], "pooled", pass, oss.str()});
  }

  int total_cnt = cases.size(), pass_cnt = 0, fail_cnt = 0;
  map<string, pair<int, int>> fam_counts; // (pass, fail)
  for (const auto& c : cases) {
    if (c.pass) { pass_cnt++; fam_counts[c.family].first++; }
    else { fail_cnt++; fam_counts[c.family].second++; }
  }
  bool overall_pass = (fail_cnt == 0);

  // Write results.json
  {
    ofstream jf(results_path);
    jf << fixed << setprecision(12);
    jf << "{\n";
    jf << "  \"counts\": {\"total\": " << total_cnt << ", \"pass\": " << pass_cnt
       << ", \"fail\": " << fail_cnt << "},\n";
    jf << "  \"families\": {\n";
    size_t fi = 0;
    for (const auto& [fam, pf] : fam_counts) {
      jf << "    \"" << fam << "\": {\"pass\": " << pf.first << ", \"fail\": " << pf.second << "}"
         << (++fi < fam_counts.size() ? "," : "") << "\n";
    }
    jf << "  },\n";
    jf << "  \"timings_sec\": {\n";
    jf << "    \"boundary\": " << setprecision(3) << boundary_res.wall_sec << ",\n";
    for (int p = 0; p < PANELS; ++p) {
      jf << "    \"" << SCOPE_KEYS[p + 1] << "\": " << scored_res[p].wall_sec << ",\n";
    }
    jf << "    \"translocation_relay_repeat\": " << relay_repeat_sec << "\n";
    jf << "  },\n";
    jf << "  \"metrics\": {\n";
    jf << setprecision(12);
    for (int sc = 0; sc <= PANELS; ++sc) {
      jf << "    \"" << SCOPE_KEYS[sc] << "\": {";
      const double* vals = (sc == 0) ? pooled : scored_res[sc - 1].losses;
      for (int k = 0; k < 5; ++k) {
        jf << "\"" << METRIC_KEYS[k] << "\": " << vals[k]
           << ", \"" << METRIC_KEYS[k] << "_ceiling\": " << CEILINGS[sc][k]
           << (k < 4 ? ", " : "");
      }
      jf << "}" << (sc < PANELS ? "," : "") << "\n";
    }
    jf << "  },\n";
    jf << "  \"cases\": [\n";
    for (size_t i = 0; i < cases.size(); ++i) {
      jf << "    {\"id\": \"" << cases[i].id << "\", \"family\": \"" << cases[i].family
         << "\", \"pass\": " << (cases[i].pass ? "true" : "false")
         << ", \"detail\": \"" << json_escape(cases[i].detail) << "\"}"
         << (i + 1 < cases.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
  }

  // Write reward.txt
  {
    ofstream rf(reward_path);
    rf << (overall_pass ? "1.0\n" : "0.0\n");
  }

  return 0;
}
