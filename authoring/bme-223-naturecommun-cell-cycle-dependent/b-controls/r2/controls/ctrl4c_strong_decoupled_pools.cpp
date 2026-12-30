#include <bits/stdc++.h>
#include "path.hpp"

namespace r2 {

struct Seg {
  int iv;
  int chr;
  int hap;
  int64_t lo;
  int64_t hi;
  int dir; // +1 inc, -1 dec
  int64_t len() const { return hi - lo + 1; }
};

struct Arm {
  vector<Seg> segs;
  int64_t len = 0;
  vector<int64_t> folds;
  bool healed = false;
};

inline void split_segs(const vector<Seg>& src, int64_t b, vector<Seg>& U, vector<Seg>& V) {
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

inline Arm evolve_arm(const Arm& cur, int64_t b, int bit, bool hit_fold) {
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

inline pair<int64_t, bool> choose_rupture(const Arm& cur, int q_pct) {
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

struct AcentricTable {
  vector<array<int, 3>> states;
  vector<double> priors;
};

inline double binom_pmf(int n, int k) {
  if (k < 0 || k > n) return 0.0;
  double num = 1.0;
  for (int i = 1; i <= k; ++i) num = num * (n - k + i) / i;
  return ldexp(num, -n);
}

inline AcentricTable build_acentric_table(int u) {
  AcentricTable tbl;
  int m0 = 2 / u; // 1 for linear (u=2), 2 for circle (u=1)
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

inline const AcentricTable& linear_table() {
  static AcentricTable t = build_acentric_table(2);
  return t;
}

inline const AcentricTable& circle_table() {
  static AcentricTable t = build_acentric_table(1);
  return t;
}

enum PathClass { CLS_BRIDGE = 0, CLS_LINEAR = 1, CLS_CIRCLE = 2 };

struct PathModel {
  int pid;
  PathClass cls;
  int n_states;
  vector<double> priors;
  // For each state s and each window w overlapping this path:
  // store contribution to d(t, h) (already divided by win_len).
  vector<int> win_ids; // sorted unique window indices where this path has variable contribution
  // flat array: [s * win_ids.size() + wi][t][h]
  vector<array<array<double, 2>, 3>> win_d;
  // Constant contribution (from bridge prefix) to every window:
  vector<pair<int, array<double, 2>>> const_win_d; // (w, [h0, h1]) identical for t=1,2,3

  // Probes belonging to this path: list of (pool_id, probe_slot)
  vector<pair<int, int>> probes;
  // For each state s and each probe idx pi: copy count in A_1, A_2, A_3
  vector<array<int, 3>> probe_c; // [s * probes.size() + pi]
};

inline int64_t overlap_len(int64_t a, int64_t b, int64_t c, int64_t d) {
  int64_t lo = max(a, c), hi = min(b, d);
  return hi >= lo ? (hi - lo + 1) : 0;
}

struct ParsedGenome {
  int C, P, W, M;
  unordered_map<int, int> chr_to_idx;
  vector<PathModel> pmodels;
  // Constant base contribution per window (from bridge prefixes): [w][h]
  vector<array<double, 2>> base_win_d;
  // For each window w: list of (pid, local_wi)
  vector<vector<pair<int, int>>> win_paths;
  // For each pool m: array of (pid, local_pi)
  vector<array<pair<int, int>, 3>> pool_paths;
};

inline ParsedGenome parse_genome(const Genome& g) {
  ParsedGenome pg;
  pg.C = g.chromosomes.size();
  pg.P = g.paths.size();
  pg.W = g.windows.size();
  pg.M = g.pools.size();
  for (int c = 0; c < pg.C; ++c) pg.chr_to_idx[g.chromosomes[c].id] = c;
  pg.pmodels.resize(pg.P);
  pg.base_win_d.assign(pg.W, {0.0, 0.0});
  pg.win_paths.resize(pg.W);
  pg.pool_paths.resize(pg.M);

  // Pre-collect probes per path
  vector<vector<tuple<int, int, int, int>>> path_probes(pg.P); // (pool_id, slot, iv, pos)
  for (int m = 0; m < pg.M; ++m) {
    for (int s = 0; s < 3; ++s) {
      int iv = g.pools[m].probe[s].interval;
      int pos = g.pools[m].probe[s].pos;
      int pid = g.bp[2 * iv].path_ID;
      int lpi = path_probes[pid].size();
      path_probes[pid].push_back({m, s, iv, pos});
      pg.pool_paths[m][s] = {pid, lpi};
    }
  }

  // Pre-collect sites per path in original input order
  vector<vector<Site>> path_sites(pg.P);
  for (const auto& st : g.sites) {
    int pid = g.bp[2 * st.interval].path_ID;
    path_sites[pid].push_back(st);
  }

  // Pre-group windows by chr
  vector<vector<int>> chr_wins(pg.C);
  for (int w = 0; w < pg.W; ++w) {
    chr_wins[pg.chr_to_idx[g.windows[w].chr]].push_back(w);
  }

  for (int pid = 0; pid < pg.P; ++pid) {
    const auto& p = g.paths[pid];
    auto& pm = pg.pmodels[pid];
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
      const auto& in = g.intervals[iv];
      dir_ivs.push_back({iv, in.chr, in.hap, in.lo, in.hi, dir});
    }

    if (p.is_circle && p.n_centromere == 0) {
      pm.cls = CLS_CIRCLE;
      const auto& tbl = circle_table();
      pm.n_states = tbl.states.size();
      pm.priors = tbl.priors;
      // Window overlaps
      map<int, array<double, 2>> ov;
      for (const auto& seg : dir_ivs) {
        int cidx = pg.chr_to_idx[seg.chr];
        for (int w : chr_wins[cidx]) {
          int64_t o = overlap_len(seg.lo, seg.hi, g.windows[w].lo, g.windows[w].hi);
          if (o > 0) ov[w][seg.hap] += (double)o / (double)(g.windows[w].hi - g.windows[w].lo + 1);
        }
      }
      for (auto& [w, frac] : ov) {
        int wi = pm.win_ids.size();
        pm.win_ids.push_back(w);
        pg.win_paths[w].push_back({pid, wi});
      }
      int nw = pm.win_ids.size();
      pm.win_d.assign(pm.n_states * nw, {});
      for (int s = 0; s < pm.n_states; ++s) {
        for (int wi = 0; wi < nw; ++wi) {
          int w = pm.win_ids[wi];
          auto frac = ov[w];
          for (int t = 0; t < 3; ++t) {
            pm.win_d[s * nw + wi][t][0] = frac[0] * tbl.states[s][t];
            pm.win_d[s * nw + wi][t][1] = frac[1] * tbl.states[s][t];
          }
        }
      }
      pm.probe_c.assign(pm.n_states * npr, {});
      for (int s = 0; s < pm.n_states; ++s) {
        for (int pi = 0; pi < npr; ++pi) pm.probe_c[s * npr + pi] = tbl.states[s];
      }
    } else if (!p.is_circle && p.n_centromere == 0) {
      pm.cls = CLS_LINEAR;
      const auto& tbl = linear_table();
      pm.n_states = tbl.states.size();
      pm.priors = tbl.priors;
      map<int, array<double, 2>> ov;
      for (const auto& seg : dir_ivs) {
        int cidx = pg.chr_to_idx[seg.chr];
        for (int w : chr_wins[cidx]) {
          int64_t o = overlap_len(seg.lo, seg.hi, g.windows[w].lo, g.windows[w].hi);
          if (o > 0) ov[w][seg.hap] += (double)o / (double)(g.windows[w].hi - g.windows[w].lo + 1);
        }
      }
      for (auto& [w, frac] : ov) {
        int wi = pm.win_ids.size();
        pm.win_ids.push_back(w);
        pg.win_paths[w].push_back({pid, wi});
      }
      int nw = pm.win_ids.size();
      pm.win_d.assign(pm.n_states * nw, {});
      for (int s = 0; s < pm.n_states; ++s) {
        for (int wi = 0; wi < nw; ++wi) {
          int w = pm.win_ids[wi];
          auto frac = ov[w];
          for (int t = 0; t < 3; ++t) {
            pm.win_d[s * nw + wi][t][0] = frac[0] * tbl.states[s][t];
            pm.win_d[s * nw + wi][t][1] = frac[1] * tbl.states[s][t];
          }
        }
      }
      pm.probe_c.assign(pm.n_states * npr, {});
      for (int s = 0; s < pm.n_states; ++s) {
        for (int pi = 0; pi < npr; ++pi) pm.probe_c[s * npr + pi] = tbl.states[s];
      }
    } else {
      // Bridge
      pm.cls = CLS_BRIDGE;
      int r_cent = -1;
      for (int r = 0; r < n_iv; ++r) {
        int cidx = pg.chr_to_idx[dir_ivs[r].chr];
        const auto& ch = g.chromosomes[cidx];
        if (dir_ivs[r].lo <= ch.first && dir_ivs[r].hi >= ch.last) {
          r_cent = r;
          break;
        }
      }
      assert(r_cent >= 0);
      // Split into prefix segs and initial arm R0
      vector<Seg> prefix_segs;
      Arm R0;
      for (int r = 0; r < r_cent; ++r) prefix_segs.push_back(dir_ivs[r]);
      {
        const auto& cs = dir_ivs[r_cent];
        int cidx = pg.chr_to_idx[cs.chr];
        const auto& ch = g.chromosomes[cidx];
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
      // Prefix constant contributions
      for (const auto& seg : prefix_segs) {
        int cidx = pg.chr_to_idx[seg.chr];
        for (int w : chr_wins[cidx]) {
          int64_t o = overlap_len(seg.lo, seg.hi, g.windows[w].lo, g.windows[w].hi);
          if (o > 0) {
            pg.base_win_d[w][seg.hap] += (double)o / (double)(g.windows[w].hi - g.windows[w].lo + 1);
          }
        }
      }
      // Arm overlapping windows
      set<int> arm_wins;
      for (const auto& seg : R0.segs) {
        int cidx = pg.chr_to_idx[seg.chr];
        for (int w : chr_wins[cidx]) {
          if (overlap_len(seg.lo, seg.hi, g.windows[w].lo, g.windows[w].hi) > 0) {
            arm_wins.insert(w);
          }
        }
      }
      for (int w : arm_wins) {
        int wi = pm.win_ids.size();
        pm.win_ids.push_back(w);
        pg.win_paths[w].push_back({pid, wi});
      }
      int nw = pm.win_ids.size();

      const auto& sites = path_sites[pid];
      int k = sites.size();
      assert(k >= 1);
      double wsum = 0.0;
      for (const auto& st : sites) wsum += st.weight;
      pm.n_states = 8 * k;
      pm.priors.resize(pm.n_states);
      pm.win_d.assign(pm.n_states * nw, {});
      pm.probe_c.assign(pm.n_states * npr, {});

      // Helper to find b1 for a site
      auto site_offset = [&](const Site& st) -> int64_t {
        int64_t pref = 0;
        const auto& cs = dir_ivs[r_cent];
        int cidx = pg.chr_to_idx[cs.chr];
        const auto& ch = g.chromosomes[cidx];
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
        assert(false && "site not on bridge arm");
        return 0;
      };

      auto accumulate_arm = [&](const Arm& arm, int s, int t) {
        for (const auto& seg : arm.segs) {
          for (int wi = 0; wi < nw; ++wi) {
            int w = pm.win_ids[wi];
            if (g.windows[w].chr != seg.chr) continue;
            int64_t o = overlap_len(seg.lo, seg.hi, g.windows[w].lo, g.windows[w].hi);
            if (o > 0) {
              pm.win_d[s * nw + wi][t][seg.hap] +=
                  (double)o / (double)(g.windows[w].hi - g.windows[w].lo + 1);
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
          auto [b2, hit2] = choose_rupture(a1, g.q2);
          for (int bit2 = 0; bit2 < 2; ++bit2) {
            Arm a2 = evolve_arm(a1, b2, bit2, hit2);
            auto [b3, hit3] = choose_rupture(a2, g.q3);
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
  return pg;
}

inline double gauss_ll(double obs, double mean, double sd) {
  double z = (obs - mean) / sd;
  return -0.5 * z * z;
}

// Sparse factor over variable IDs (0..P-1 = paths, P..P+C-1 = chromosomes)
struct SparseFactor {
  vector<int> vars;
  // Each entry: (key_tuple packed into uint64_t, log_weight)
  // For simplicity, store keys as vector<uint8_t> flattened or vector<uint32_t>
  int arity;
  vector<int> dims;
  vector<uint64_t> keys; // packed 6 bits per var (max state <= 35 < 64, max arity <= 10!)
  vector<double> lws;
};

// Exact variable elimination for a connected component with sparse factors
// Returns log Z (or -inf if impossible) and fills marg[v][state] for all v in comp_vars
inline double solve_component_exact(
    const vector<int>& comp_vars,
    const vector<int>& var_dim,
    const vector<vector<double>>& unary_lw, // indexed by global var
    const vector<SparseFactor>& factors,
    vector<vector<double>>& out_marg) {
  // Use exact Junction Tree or repeated variable elimination?
  // Wait: if we want exact marginals for ALL variables in the component,
  // Junction Tree (Hugin / Shenoy-Shafer) or exact sparse elimination with message passing on a tree decomposition
  // computes ALL marginals in ONE pass!
  // Let's implement clean, exact sparse Junction Tree / Clique Tree!
  int n = comp_vars.size();
  unordered_map<int, int> g2l;
  for (int i = 0; i < n; ++i) g2l[comp_vars[i]] = i;

  // Build adjacency for min-fill elimination ordering
  vector<vector<bool>> adj(n, vector<bool>(n, false));
  for (const auto& f : factors) {
    for (size_t i = 0; i < f.vars.size(); ++i) {
      int u = g2l[f.vars[i]];
      for (size_t j = i + 1; j < f.vars.size(); ++j) {
        int v = g2l[f.vars[j]];
        adj[u][v] = adj[v][u] = true;
      }
    }
  }

  // Min-fill elimination to build cliques
  vector<bool> elim(n, false);
  vector<vector<int>> cliques;
  vector<int> elim_order;
  for (int step = 0; step < n; ++step) {
    int best_u = -1;
    long long best_cost = LLONG_MAX;
    for (int u = 0; u < n; ++u) {
      if (elim[u]) continue;
      vector<int> nbrs;
      for (int v = 0; v < n; ++v) if (!elim[v] && adj[u][v]) nbrs.push_back(v);
      int fill = 0;
      for (size_t i = 0; i < nbrs.size(); ++i)
        for (size_t j = i + 1; j < nbrs.size(); ++j)
          if (!adj[nbrs[i]][nbrs[j]]) fill++;
      long long prod = var_dim[comp_vars[u]];
      for (int v : nbrs) prod = min(prod * var_dim[comp_vars[v]], (long long)1e15);
      long long cost = (long long)fill * 1000000LL + prod;
      if (cost < best_cost) {
        best_cost = cost;
        best_u = u;
      }
    }
    elim[best_u] = true;
    elim_order.push_back(best_u);
    vector<int> clq = {best_u};
    vector<int> nbrs;
    for (int v = 0; v < n; ++v) if (!elim[v] && adj[best_u][v]) { nbrs.push_back(v); clq.push_back(v); }
    for (size_t i = 0; i < nbrs.size(); ++i)
      for (size_t j = i + 1; j < nbrs.size(); ++j)
        adj[nbrs[i]][nbrs[j]] = adj[nbrs[j]][nbrs[i]] = true;
    sort(clq.begin(), clq.end());
    cliques.push_back(clq);
  }

  // Remove non-maximal cliques
  vector<vector<int>> max_clq;
  for (size_t i = 0; i < cliques.size(); ++i) {
    bool sub = false;
    for (size_t j = 0; j < cliques.size(); ++j) {
      if (i == j) continue;
      if (cliques[j].size() > cliques[i].size() ||
          (cliques[j].size() == cliques[i].size() && j < i)) {
        if (includes(cliques[j].begin(), cliques[j].end(),
                     cliques[i].begin(), cliques[i].end())) {
          sub = true;
          break;
        }
      }
    }
    if (!sub) max_clq.push_back(cliques[i]);
  }
  int K = max_clq.size();

  // Build maximum spanning tree over cliques (weight = separator size)
  struct Edge { int u, v, w; };
  vector<Edge> edges;
  for (int i = 0; i < K; ++i) {
    for (int j = i + 1; j < K; ++j) {
      int inter = 0;
      size_t a = 0, b = 0;
      while (a < max_clq[i].size() && b < max_clq[j].size()) {
        if (max_clq[i][a] == max_clq[j][b]) { inter++; a++; b++; }
        else if (max_clq[i][a] < max_clq[j][b]) a++;
        else b++;
      }
      if (inter > 0) edges.push_back({i, j, inter});
    }
  }
  sort(edges.begin(), edges.end(), [](const Edge& a, const Edge& b) { return a.w > b.w; });
  vector<int> dsu(K);
  iota(dsu.begin(), dsu.end(), 0);
  auto find_dsu = [&](int x) {
    while (dsu[x] != x) x = dsu[x] = dsu[dsu[x]];
    return x;
  };
  vector<vector<int>> tree_adj(K);
  for (auto& e : edges) {
    int ru = find_dsu(e.u), rv = find_dsu(e.v);
    if (ru != rv) {
      dsu[ru] = rv;
      tree_adj[e.u].push_back(e.v);
      tree_adj[e.v].push_back(e.u);
    }
  }

  // Assign each unary and multi-var factor to a clique containing its scope
  vector<vector<int>> clq_unaries(K);
  for (int i = 0; i < n; ++i) {
    for (int c = 0; c < K; ++c) {
      if (binary_search(max_clq[c].begin(), max_clq[c].end(), i)) {
        clq_unaries[c].push_back(i);
        break;
      }
    }
  }
  vector<vector<int>> clq_factors(K);
  for (size_t fi = 0; fi < factors.size(); ++fi) {
    vector<int> scope;
    for (int gv : factors[fi].vars) scope.push_back(g2l[gv]);
    sort(scope.begin(), scope.end());
    int chosen = -1;
    for (int c = 0; c < K; ++c) {
      if (includes(max_clq[c].begin(), max_clq[c].end(), scope.begin(), scope.end())) {
        chosen = c;
        break;
      }
    }
    assert(chosen >= 0);
    clq_factors[chosen].push_back(fi);
  }

  // Build dense-or-sparse potential per clique?
  // Wait: sparse table representation (unordered_map<uint64_t, double> or sorted vector<pair<uint64_t, double>>)
  // where each entry represents a valid assignment to max_clq[c]!
  // Let's build each clique's sparse potential by starting from its sparse pool/hard factors first,
  // then expanding remaining variables in the clique!
  using Pot = vector<pair<uint64_t, double>>; // sorted by key, log-weight
  auto logadd = [](double a, double b) -> double {
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    if (a < b) swap(a, b);
    return a + log1p(exp(b - a));
  };

  auto build_clique_pot = [&](int c) -> Pot {
    const auto& cvars = max_clq[c];
    int m = cvars.size();
    assert(m <= 10); // 6 bits per var -> 60 bits <= 64
    // Order factors by sparsity (fewest keys first)
    vector<int> flist = clq_factors[c];
    sort(flist.begin(), flist.end(), [&](int a, int b) {
      return factors[a].keys.size() < factors[b].keys.size();
    });

    // Incremental join over local bitmask of bound positions in cvars
    vector<pair<uint64_t, double>> cur = {{0ULL, 0.0}};
    uint32_t bound_mask = 0;

    // Helper: join a SparseFactor
    for (int fi : flist) {
      const auto& f = factors[fi];
      int fa = f.vars.size();
      vector<int> pos_in_c(fa);
      for (int i = 0; i < fa; ++i) {
        int lv = g2l[f.vars[i]];
        pos_in_c[i] = lower_bound(cvars.begin(), cvars.end(), lv) - cvars.begin();
      }
      // Identify shared vs new positions
      vector<int> shared_f, shared_c, new_f, new_c;
      for (int i = 0; i < fa; ++i) {
        if (bound_mask & (1u << pos_in_c[i])) {
          shared_f.push_back(i);
          shared_c.push_back(pos_in_c[i]);
        } else {
          new_f.push_back(i);
          new_c.push_back(pos_in_c[i]);
        }
      }
      // Group factor entries by shared key
      unordered_map<uint64_t, vector<pair<uint64_t, double>>> fidx;
      fidx.reserve(f.keys.size() * 2 + 1);
      for (size_t k = 0; k < f.keys.size(); ++k) {
        uint64_t fk = f.keys[k];
        uint64_t sk = 0, nk = 0;
        for (size_t j = 0; j < shared_f.size(); ++j) {
          uint64_t val = (fk >> (6 * shared_f[j])) & 63ULL;
          sk |= (val << (6 * j));
        }
        for (size_t j = 0; j < new_f.size(); ++j) {
          uint64_t val = (fk >> (6 * new_f[j])) & 63ULL;
          nk |= (val << (6 * new_c[j]));
        }
        fidx[sk].push_back({nk, f.lws[k]});
      }
      vector<pair<uint64_t, double>> nxt;
      for (const auto& [ck, clw] : cur) {
        uint64_t sk = 0;
        for (size_t j = 0; j < shared_c.size(); ++j) {
          uint64_t val = (ck >> (6 * shared_c[j])) & 63ULL;
          sk |= (val << (6 * j));
        }
        auto it = fidx.find(sk);
        if (it == fidx.end()) continue;
        for (const auto& [nk, flw] : it->second) {
          nxt.push_back({ck | nk, clw + flw});
        }
      }
      cur.swap(nxt);
      for (int p : new_c) bound_mask |= (1u << p);
      if (cur.empty()) return {};
    }

    // Expand any unbound variables in cvars
    for (int p = 0; p < m; ++p) {
      if (bound_mask & (1u << p)) continue;
      int gv = comp_vars[cvars[p]];
      int d = var_dim[gv];
      vector<pair<uint64_t, double>> nxt;
      nxt.reserve(cur.size() * d);
      for (const auto& [ck, clw] : cur) {
        for (int s = 0; s < d; ++s) {
          nxt.push_back({ck | ((uint64_t)s << (6 * p)), clw});
        }
      }
      cur.swap(nxt);
      bound_mask |= (1u << p);
    }

    // Add assigned unary log-weights
    for (int lv : clq_unaries[c]) {
      int p = lower_bound(cvars.begin(), cvars.end(), lv) - cvars.begin();
      int gv = comp_vars[lv];
      vector<pair<uint64_t, double>> nxt;
      nxt.reserve(cur.size());
      for (auto& [ck, clw] : cur) {
        int s = (ck >> (6 * p)) & 63ULL;
        double ulw = unary_lw[gv][s];
        if (ulw > -INFINITY) nxt.push_back({ck, clw + ulw});
      }
      cur.swap(nxt);
    }
    return cur;
  };

  vector<Pot> pots(K);
  for (int c = 0; c < K; ++c) {
    pots[c] = build_clique_pot(c);
    if (pots[c].empty()) return -INFINITY;
  }

  // Root tree at 0; build parent/order
  vector<int> parent(K, -1), order;
  order.push_back(0);
  for (size_t i = 0; i < order.size(); ++i) {
    int u = order[i];
    for (int v : tree_adj[u]) {
      if (v == parent[u]) continue;
      parent[v] = u;
      order.push_back(v);
    }
  }

  // Helper: compute separator positions between clique a and clique b
  auto get_sep = [&](int a, int b) {
    vector<int> pos_a, pos_b;
    size_t i = 0, j = 0;
    while (i < max_clq[a].size() && j < max_clq[b].size()) {
      if (max_clq[a][i] == max_clq[b][j]) {
        pos_a.push_back(i);
        pos_b.push_back(j);
        i++; j++;
      } else if (max_clq[a][i] < max_clq[b][j]) i++;
      else j++;
    }
    return make_pair(pos_a, pos_b);
  };

  // Marginalize pot over sep_pos -> map<sep_key, log_sum>
  auto marginalize_to_sep = [&](const Pot& pot, const vector<int>& sep_pos) {
    unordered_map<uint64_t, double> msg;
    msg.reserve(pot.size() + 1);
    for (const auto& [k, lw] : pot) {
      uint64_t sk = 0;
      for (size_t j = 0; j < sep_pos.size(); ++j) {
        sk |= (((k >> (6 * sep_pos[j])) & 63ULL) << (6 * j));
      }
      auto it = msg.find(sk);
      if (it == msg.end()) msg.emplace(sk, lw);
      else it->second = logadd(it->second, lw);
    }
    return msg;
  };

  // Multiply msg into pot (on sep_pos)
  auto multiply_msg = [&](Pot& pot, const vector<int>& sep_pos,
                          const unordered_map<uint64_t, double>& msg) {
    Pot nxt;
    nxt.reserve(pot.size());
    for (const auto& [k, lw] : pot) {
      uint64_t sk = 0;
      for (size_t j = 0; j < sep_pos.size(); ++j) {
        sk |= (((k >> (6 * sep_pos[j])) & 63ULL) << (6 * j));
      }
      auto it = msg.find(sk);
      if (it != msg.end()) nxt.push_back({k, lw + it->second});
    }
    pot.swap(nxt);
  };

  // Upward pass (collect to root 0), saving upward messages for downward pass (Shenoy-Shafer)
  // Actually Hugin style: save upward msg u->p; downward pass divides by upward msg!
  vector<unordered_map<uint64_t, double>> up_msg(K);
  for (int idx = K - 1; idx >= 1; --idx) {
    int u = order[idx];
    int p = parent[u];
    auto [pos_u, pos_p] = get_sep(u, p);
    up_msg[u] = marginalize_to_sep(pots[u], pos_u);
    multiply_msg(pots[p], pos_p, up_msg[u]);
    if (pots[p].empty()) return -INFINITY;
  }

  // Compute log Z from root 0
  double logZ = -INFINITY;
  for (const auto& [k, lw] : pots[0]) logZ = logadd(logZ, lw);
  if (logZ == -INFINITY) return -INFINITY;

  // Downward pass (distribute from root 0)
  for (int idx = 1; idx < K; ++idx) {
    int u = order[idx];
    int p = parent[u];
    auto [pos_u, pos_p] = get_sep(u, p);
    auto p_marg = marginalize_to_sep(pots[p], pos_p);
    // ratio = p_marg / up_msg[u]
    unordered_map<uint64_t, double> down_msg;
    down_msg.reserve(p_marg.size() + 1);
    for (const auto& [sk, plw] : p_marg) {
      auto it = up_msg[u].find(sk);
      if (it != up_msg[u].end() && it->second > -INFINITY) {
        down_msg.emplace(sk, plw - it->second);
      }
    }
    multiply_msg(pots[u], pos_u, down_msg);
  }

  // Extract marginals for every variable in comp_vars
  vector<bool> done(n, false);
  for (int c = 0; c < K; ++c) {
    for (size_t pos = 0; pos < max_clq[c].size(); ++pos) {
      int lv = max_clq[c][pos];
      if (done[lv]) continue;
      done[lv] = true;
      int gv = comp_vars[lv];
      int d = var_dim[gv];
      out_marg[gv].assign(d, 0.0);
      vector<double> lsum(d, -INFINITY);
      for (const auto& [k, lw] : pots[c]) {
        int s = (k >> (6 * pos)) & 63ULL;
        lsum[s] = logadd(lsum[s], lw);
      }
      double z = -INFINITY;
      for (int s = 0; s < d; ++s) z = logadd(z, lsum[s]);
      for (int s = 0; s < d; ++s) {
        out_marg[gv][s] = (lsum[s] > -INFINITY) ? exp(lsum[s] - z) : 0.0;
      }
    }
  }
  return logZ;
}

// Exact Bayesian solver strictly from CONTRACT.md
inline Probabilities infer_exact(const Genome& g) {
  ParsedGenome pg = parse_genome(g);
  int P = pg.P, C = pg.C, W = pg.W, M = pg.M;
  int Nvars = P + C;

  // Compress identical states per path (identical win_d and probe_c)
  vector<vector<vector<int>>> p_classes(P);
  vector<vector<double>> p_class_prior(P);
  for (int pid = 0; pid < P; ++pid) {
    const auto& pm = pg.pmodels[pid];
    int nw = pm.win_ids.size();
    int npr = pm.probes.size();
    for (int s = 0; s < pm.n_states; ++s) {
      int found = -1;
      for (size_t ci = 0; ci < p_classes[pid].size(); ++ci) {
        int rep = p_classes[pid][ci][0];
        bool same = true;
        for (int pi = 0; pi < npr && same; ++pi) {
          if (pm.probe_c[s * npr + pi] != pm.probe_c[rep * npr + pi]) same = false;
        }
        for (int wi = 0; wi < nw && same; ++wi) {
          for (int t = 0; t < 3 && same; ++t) {
            for (int h = 0; h < 2 && same; ++h) {
              if (fabs(pm.win_d[s * nw + wi][t][h] - pm.win_d[rep * nw + wi][t][h]) > 1e-13)
                same = false;
            }
          }
        }
        if (same) { found = ci; break; }
      }
      if (found >= 0) {
        p_classes[pid][found].push_back(s);
        p_class_prior[pid][found] += pm.priors[s];
      } else {
        p_classes[pid].push_back({s});
        p_class_prior[pid].push_back(pm.priors[s]);
      }
    }
  }

  // Chromosome priors
  vector<array<double, 4>> chr_prior(C);
  for (int c = 0; c < C; ++c) {
    double f = g.chromosomes[c].flip;
    double ps = g.phase_switch;
    chr_prior[c][0] = (1.0 - f) * (1.0 - ps); // e=0, l=0
    chr_prior[c][1] = (1.0 - f) * ps;         // e=0, l=1
    chr_prior[c][2] = f * ps;                 // e=1, l=0
    chr_prior[c][3] = f * (1.0 - ps);         // e=1, l=1
  }

  auto solve_given_H = [&](int H, vector<vector<double>>& marg_out) -> double {
    // 1. Build pool valid triples & prune domains
    vector<vector<int>> active_classes(P);
    for (int pid = 0; pid < P; ++pid) {
      active_classes[pid].resize(p_classes[pid].size());
      iota(active_classes[pid].begin(), active_classes[pid].end(), 0);
    }

    struct RawPool {
      array<int, 3> pids;
      vector<array<int, 3>> triples; // indices into p_classes[pid]
    };
    vector<RawPool> rpools(M);
    for (int m = 0; m < M; ++m) {
      int T1 = g.pools[m].early;
      int B2_req = g.pools[m].slot[H];
      int T2 = 2 * T1 - B2_req;
      int T3 = g.pools[m].slot[1 - H];
      if (T2 < 0) return -INFINITY;
      int p0 = pg.pool_paths[m][0].first, l0 = pg.pool_paths[m][0].second;
      int p1 = pg.pool_paths[m][1].first, l1 = pg.pool_paths[m][1].second;
      int p2 = pg.pool_paths[m][2].first, l2 = pg.pool_paths[m][2].second;
      rpools[m].pids = {p0, p1, p2};

      const auto& pm0 = pg.pmodels[p0];
      const auto& pm1 = pg.pmodels[p1];
      const auto& pm2 = pg.pmodels[p2];
      int npr0 = pm0.probes.size(), npr1 = pm1.probes.size(), npr2 = pm2.probes.size();

      // Index p2 by (c1, c2, c3)
      unordered_map<int, vector<int>> p2_idx;
      for (size_t c2 = 0; c2 < p_classes[p2].size(); ++c2) {
        int rep = p_classes[p2][c2][0];
        auto cnt = pm2.probe_c[rep * npr2 + l2];
        int key = (cnt[0] << 10) | (cnt[1] << 5) | cnt[2];
        p2_idx[key].push_back(c2);
      }
      for (size_t c0 = 0; c0 < p_classes[p0].size(); ++c0) {
        auto cnt0 = pm0.probe_c[p_classes[p0][c0][0] * npr0 + l0];
        if (cnt0[0] > T1 || cnt0[1] > T2 || cnt0[2] > T3) continue;
        for (size_t c1 = 0; c1 < p_classes[p1].size(); ++c1) {
          auto cnt1 = pm1.probe_c[p_classes[p1][c1][0] * npr1 + l1];
          int r1 = T1 - cnt0[0] - cnt1[0];
          int r2 = T2 - cnt0[1] - cnt1[1];
          int r3 = T3 - cnt0[2] - cnt1[2];
          if (r1 < 0 || r2 < 0 || r3 < 0 || r1 > 8 || r2 > 8 || r3 > 8) continue;
          auto it = p2_idx.find((r1 << 10) | (r2 << 5) | r3);
          if (it == p2_idx.end()) continue;
          for (int c2 : it->second) {
            rpools[m].triples.push_back({(int)c0, (int)c1, c2});
          }
        }
      }
      if (rpools[m].triples.empty()) return -INFINITY;
    }

    // Arc consistency pruning across pools
    vector<vector<bool>> allowed(P);
    for (int pid = 0; pid < P; ++pid) allowed[pid].assign(p_classes[pid].size(), true);
    bool changed = true;
    while (changed) {
      changed = false;
      for (int m = 0; m < M; ++m) {
        vector<array<int, 3>> kept;
        array<vector<bool>, 3> seen;
        for (int s = 0; s < 3; ++s) seen[s].assign(p_classes[rpools[m].pids[s]].size(), false);
        for (auto& tr : rpools[m].triples) {
          if (allowed[rpools[m].pids[0]][tr[0]] &&
              allowed[rpools[m].pids[1]][tr[1]] &&
              allowed[rpools[m].pids[2]][tr[2]]) {
            kept.push_back(tr);
            for (int s = 0; s < 3; ++s) seen[s][tr[s]] = true;
          }
        }
        rpools[m].triples.swap(kept);
        if (rpools[m].triples.empty()) return -INFINITY;
        for (int s = 0; s < 3; ++s) {
          int pid = rpools[m].pids[s];
          for (size_t ci = 0; ci < allowed[pid].size(); ++ci) {
            if (allowed[pid][ci] && !seen[s][ci]) {
              allowed[pid][ci] = false;
              changed = true;
            }
          }
        }
      }
    }

    // Remap allowed classes to compact 0..dim-1
    vector<int> var_dim(Nvars, 0);
    vector<vector<int>> compact_to_cls(P);
    vector<vector<int>> cls_to_compact(P);
    vector<vector<double>> unary_lw(Nvars);
    for (int pid = 0; pid < P; ++pid) {
      cls_to_compact[pid].assign(p_classes[pid].size(), -1);
      for (size_t ci = 0; ci < p_classes[pid].size(); ++ci) {
        if (allowed[pid][ci]) {
          cls_to_compact[pid][ci] = compact_to_cls[pid].size();
          compact_to_cls[pid].push_back(ci);
          unary_lw[pid].push_back(log(p_class_prior[pid][ci]));
        }
      }
      var_dim[pid] = compact_to_cls[pid].size();
      if (var_dim[pid] == 0) return -INFINITY;
    }
    for (int c = 0; c < C; ++c) {
      var_dim[P + c] = 4;
      unary_lw[P + c].resize(4);
      for (int s = 0; s < 4; ++s) unary_lw[P + c][s] = log(chr_prior[c][s]);
    }

    // Build factors
    vector<SparseFactor> all_factors;
    // Pool factors
    for (int m = 0; m < M; ++m) {
      SparseFactor f;
      f.vars = {rpools[m].pids[0], rpools[m].pids[1], rpools[m].pids[2]};
      f.arity = 3;
      f.dims = {var_dim[f.vars[0]], var_dim[f.vars[1]], var_dim[f.vars[2]]};
      for (auto& tr : rpools[m].triples) {
        uint64_t c0 = cls_to_compact[f.vars[0]][tr[0]];
        uint64_t c1 = cls_to_compact[f.vars[1]][tr[1]];
        uint64_t c2 = cls_to_compact[f.vars[2]][tr[2]];
        f.keys.push_back(c0 | (c1 << 6) | (c2 << 12));
        f.lws.push_back(0.0);
      }
      all_factors.push_back(std::move(f));
    }

    // Group windows by scope (chr_var + sorted overlapping path vars)
    map<vector<int>, vector<int>> scope_wins;
    for (int w = 0; w < W; ++w) {
      int cidx = pg.chr_to_idx[g.windows[w].chr];
      vector<int> sc;
      sc.push_back(P + cidx);
      for (auto [pid, lwi] : pg.win_paths[w]) sc.push_back(pid);
      sort(sc.begin(), sc.end());
      scope_wins[sc].push_back(w);
    }

    double const_ll = 0.0;
    for (auto& [sc, wlist] : scope_wins) {
      if (sc.size() == 1) {
        // Only chromosome phase (no variable paths!) -> add directly to unary_lw[sc[0]]
        int cv = sc[0];
        for (int w : wlist) {
          double d10 = pg.base_win_d[w][0], d11 = pg.base_win_d[w][1];
          double x = d10 - 1.0, y = d11 - 1.0;
          const auto& we = g.windows[w];
          const auto& wb2 = g.late[w][H];
          const auto& wa3 = g.late[w][1 - H];
          double ab_tot = log((1.0 + d10 + d11) / 3.0);
          double ab_dif = (d10 - d11) / (1.0 + d10 + d11);
          for (int ph = 0; ph < 4; ++ph) {
            int e = ph >> 1, l = ph & 1;
            double se = e ? -1.0 : 1.0;
            double sl = l ? -1.0 : 1.0;
            double ll = gauss_ll(we.total, x + y, we.st)
                      + gauss_ll(we.contrast, se * (x - y), we.sc)
                      + gauss_ll(wb2.total, ab_tot, wb2.st)
                      + gauss_ll(wb2.contrast, sl * ab_dif, wb2.sc)
                      + gauss_ll(wa3.total, ab_tot, wa3.st)
                      + gauss_ll(wa3.contrast, sl * ab_dif, wa3.sc);
            unary_lw[cv][ph] += ll;
          }
        }
        continue;
      }
      // Multi-var window factor
      SparseFactor f;
      f.vars = sc;
      f.arity = sc.size();
      int total_comb = 1;
      for (int gv : sc) {
        f.dims.push_back(var_dim[gv]);
        total_comb *= var_dim[gv];
      }
      // Find chr position in sc (always last because P+cidx >= P > pid)
      int chr_pos = f.arity - 1;
      // Precompute local_wi for each path in sc for each window in wlist
      int nw_g = wlist.size();
      vector<vector<int>> w_lwi(nw_g, vector<int>(f.arity - 1, -1));
      for (int wi = 0; wi < nw_g; ++wi) {
        int w = wlist[wi];
        for (auto [pid, lwi] : pg.win_paths[w]) {
          int pos = lower_bound(sc.begin(), sc.end(), pid) - sc.begin();
          w_lwi[wi][pos] = lwi;
        }
      }

      f.keys.reserve(total_comb);
      f.lws.reserve(total_comb);
      vector<int> idx(f.arity, 0);
      // Enumerate path assignments first, then 4 phases
      int path_comb = total_comb / 4;
      for (int pc = 0; pc < path_comb; ++pc) {
        int tmp = pc;
        uint64_t base_key = 0;
        for (int i = 0; i < chr_pos; ++i) {
          idx[i] = tmp % f.dims[i];
          tmp /= f.dims[i];
          base_key |= ((uint64_t)idx[i] << (6 * i));
        }
        double ph_ll[4] = {0.0, 0.0, 0.0, 0.0};
        for (int wi = 0; wi < nw_g; ++wi) {
          int w = wlist[wi];
          double d[3][2];
          for (int t = 0; t < 3; ++t) {
            d[t][0] = pg.base_win_d[w][0];
            d[t][1] = pg.base_win_d[w][1];
          }
          for (int i = 0; i < chr_pos; ++i) {
            int pid = sc[i];
            int cls_id = compact_to_cls[pid][idx[i]];
            int rep = p_classes[pid][cls_id][0];
            const auto& pm = pg.pmodels[pid];
            int nw_p = pm.win_ids.size();
            const auto& arr = pm.win_d[rep * nw_p + w_lwi[wi][i]];
            for (int t = 0; t < 3; ++t) {
              d[t][0] += arr[t][0];
              d[t][1] += arr[t][1];
            }
          }
          double x = d[0][0] - 1.0, y = d[0][1] - 1.0;
          double a2 = 2.0 * d[0][0] - d[1][0], b2 = 2.0 * d[0][1] - d[1][1];
          double a3 = d[2][0], b3 = d[2][1];
          const auto& we = g.windows[w];
          const auto& wb2 = g.late[w][H];
          const auto& wa3 = g.late[w][1 - H];
          double ll_tot = gauss_ll(we.total, x + y, we.st)
                        + gauss_ll(wb2.total, log((1.0 + a2 + b2) / 3.0), wb2.st)
                        + gauss_ll(wa3.total, log((1.0 + a3 + b3) / 3.0), wa3.st);
          double ec_pos = x - y;
          double c2_pos = (a2 - b2) / (1.0 + a2 + b2);
          double c3_pos = (a3 - b3) / (1.0 + a3 + b3);
          double lle0 = gauss_ll(we.contrast, ec_pos, we.sc);
          double lle1 = gauss_ll(we.contrast, -ec_pos, we.sc);
          double lll0 = gauss_ll(wb2.contrast, c2_pos, wb2.sc) + gauss_ll(wa3.contrast, c3_pos, wa3.sc);
          double lll1 = gauss_ll(wb2.contrast, -c2_pos, wb2.sc) + gauss_ll(wa3.contrast, -c3_pos, wa3.sc);
          ph_ll[0] += ll_tot + lle0 + lll0;
          ph_ll[1] += ll_tot + lle0 + lll1;
          ph_ll[2] += ll_tot + lle1 + lll0;
          ph_ll[3] += ll_tot + lle1 + lll1;
        }
        for (int ph = 0; ph < 4; ++ph) {
          f.keys.push_back(base_key | ((uint64_t)ph << (6 * chr_pos)));
          f.lws.push_back(ph_ll[ph]);
        }
      }
      all_factors.push_back(std::move(f));
    }

    // Connected components of factor graph
    vector<vector<int>> adj(Nvars);
    for (const auto& f : all_factors) {
      for (size_t i = 0; i < f.vars.size(); ++i)
        for (size_t j = i + 1; j < f.vars.size(); ++j) {
          adj[f.vars[i]].push_back(f.vars[j]);
          adj[f.vars[j]].push_back(f.vars[i]);
        }
    }
    vector<int> comp_id(Nvars, -1);
    int n_comp = 0;
    vector<vector<int>> comps;
    for (int v = 0; v < Nvars; ++v) {
      if (comp_id[v] >= 0) continue;
      vector<int> q = {v};
      comp_id[v] = n_comp;
      for (size_t i = 0; i < q.size(); ++i) {
        for (int nb : adj[q[i]]) {
          if (comp_id[nb] < 0) {
            comp_id[nb] = n_comp;
            q.push_back(nb);
          }
        }
      }
      comps.push_back(q);
      n_comp++;
    }

    vector<vector<SparseFactor>> comp_factors(n_comp);
    for (auto& f : all_factors) {
      int cid = comp_id[f.vars[0]];
      comp_factors[cid].push_back(std::move(f));
    }

    vector<vector<double>> comp_marg(Nvars);
    double total_logZ = const_ll;
    for (int cid = 0; cid < n_comp; ++cid) {
      double lz = solve_component_exact(comps[cid], var_dim, unary_lw, comp_factors[cid], comp_marg);
      if (lz == -INFINITY) return -INFINITY;
      total_logZ += lz;
    }

    // Expand compact marginals back to original states
    marg_out.resize(Nvars);
    for (int pid = 0; pid < P; ++pid) {
      const auto& pm = pg.pmodels[pid];
      marg_out[pid].assign(pm.n_states, 0.0);
      for (int ci_c = 0; ci_c < var_dim[pid]; ++ci_c) {
        int cls_id = compact_to_cls[pid][ci_c];
        double prob = comp_marg[pid][ci_c];
        double cpri = p_class_prior[pid][cls_id];
        for (int s : p_classes[pid][cls_id]) {
          marg_out[pid][s] = prob * (pm.priors[s] / cpri);
        }
      }
    }
    for (int c = 0; c < C; ++c) {
      marg_out[P + c] = comp_marg[P + c];
    }
    return total_logZ;
  };

  vector<vector<double>> m0, m1;
  double lz0 = solve_given_H(0, m0);
  double lz1 = solve_given_H(1, m1);

  double lw0 = (lz0 > -INFINITY) ? (log(1.0 - g.swap_prior) + lz0) : -INFINITY;
  double lw1 = (lz1 > -INFINITY) ? (log(g.swap_prior) + lz1) : -INFINITY;

  double w0 = 0.0, w1 = 0.0;
  if (lw0 == -INFINITY && lw1 == -INFINITY) {
    assert(false && "Impossible call");
  } else if (lw0 == -INFINITY) {
    w1 = 1.0;
  } else if (lw1 == -INFINITY) {
    w0 = 1.0;
  } else {
    double mx = max(lw0, lw1);
    double e0 = exp(lw0 - mx), e1 = exp(lw1 - mx);
    w0 = e0 / (e0 + e1);
    w1 = e1 / (e0 + e1);
  }

  Probabilities res(Nvars);
  for (int v = 0; v < Nvars; ++v) {
    int sz = (w0 > 0.0) ? m0[v].size() : m1[v].size();
    res[v].assign(sz, 0.0);
    if (w0 > 0.0) for (int i = 0; i < sz; ++i) res[v][i] += w0 * m0[v][i];
    if (w1 > 0.0) for (int i = 0; i < sz; ++i) res[v][i] += w1 * m1[v][i];
  }
  return res;
}

// Conservation check strictly from CONTRACT.md
inline bool check_conservation(const Genome& g, const ParsedGenome& pg,
                               const Probabilities& out, double& max_err) {
  int M = pg.M;
  vector<double> x(M), y(M), z(M), s1(M, 0.0), s2(M, 0.0), s3(M, 0.0);
  max_err = 0.0;
  for (int m = 0; m < M; ++m) {
    for (int slot = 0; slot < 3; ++slot) {
      auto [pid, lpi] = pg.pool_paths[m][slot];
      const auto& pm = pg.pmodels[pid];
      int npr = pm.probes.size();
      for (int s = 0; s < pm.n_states; ++s) {
        double p = out[pid][s];
        auto cnt = pm.probe_c[s * npr + lpi];
        s1[m] += p * cnt[0];
        s2[m] += p * cnt[1];
        s3[m] += p * cnt[2];
      }
    }
    double E = g.pools[m].early;
    double U = g.pools[m].slot[0];
    double V = g.pools[m].slot[1];
    x[m] = V - U;
    y[m] = 2.0 * s1[m] - s2[m] - U;
    z[m] = s3[m] - V;
    max_err = max(max_err, fabs(s1[m] - E));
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
    max_err = max(max_err, fabs(y[m] - a * x[m]));
    max_err = max(max_err, fabs(z[m] + a * x[m]));
  }
  return max_err <= 1e-6;
}

} // namespace r2

Probabilities infer(const Genome& g) {
  // Step 1: exact posterior from noisy windows alone (decoupled from exact pools!)
  Genome gw = g;
  gw.pools.clear();
  auto pw = r2::infer_exact(gw);
  auto pg = r2::parse_genome(g);
  // Step 2: independently condition each pool on its exact counts using pw as prior
  Probabilities out = pw;
  vector<int> seen_cnt(pg.P, 0);
  vector<vector<double>> acc(pg.P);
  for (int pid = 0; pid < pg.P; ++pid) acc[pid].assign(pg.pmodels[pid].n_states, 0.0);
  for (int m = 0; m < pg.M; ++m) {
    int p0 = pg.pool_paths[m][0].first, l0 = pg.pool_paths[m][0].second;
    int p1 = pg.pool_paths[m][1].first, l1 = pg.pool_paths[m][1].second;
    int p2 = pg.pool_paths[m][2].first, l2 = pg.pool_paths[m][2].second;
    const auto& pm0 = pg.pmodels[p0]; const auto& pm1 = pg.pmodels[p1]; const auto& pm2 = pg.pmodels[p2];
    vector<double> m0(pm0.n_states, 0), m1(pm1.n_states, 0), m2(pm2.n_states, 0);
    double Z = 0.0;
    for (int H = 0; H < 2; ++H) {
      double ph = H ? g.swap_prior : (1.0 - g.swap_prior);
      int T1 = g.pools[m].early, T2 = 2*T1 - g.pools[m].slot[H], T3 = g.pools[m].slot[1-H];
      if (T2 < 0) continue;
      for (int s0 = 0; s0 < pm0.n_states; ++s0) {
        auto c0 = pm0.probe_c[s0 * pm0.probes.size() + l0];
        if (c0[0] > T1 || c0[1] > T2 || c0[2] > T3) continue;
        for (int s1 = 0; s1 < pm1.n_states; ++s1) {
          auto c1 = pm1.probe_c[s1 * pm1.probes.size() + l1];
          int r1 = T1 - c0[0] - c1[0], r2 = T2 - c0[1] - c1[1], r3 = T3 - c0[2] - c1[2];
          if (r1 < 0 || r2 < 0 || r3 < 0) continue;
          for (int s2 = 0; s2 < pm2.n_states; ++s2) {
            auto c2 = pm2.probe_c[s2 * pm2.probes.size() + l2];
            if (c2[0] == r1 && c2[1] == r2 && c2[2] == r3) {
              double w = ph * pw[p0][s0] * pw[p1][s1] * pw[p2][s2];
              m0[s0] += w; m1[s1] += w; m2[s2] += w; Z += w;
            }
          }
        }
      }
    }
    if (Z > 0) {
      for (int s = 0; s < pm0.n_states; ++s) acc[p0][s] += m0[s] / Z;
      for (int s = 0; s < pm1.n_states; ++s) acc[p1][s] += m1[s] / Z;
      for (int s = 0; s < pm2.n_states; ++s) acc[p2][s] += m2[s] / Z;
      seen_cnt[p0]++; seen_cnt[p1]++; seen_cnt[p2]++;
    }
  }
  for (int pid = 0; pid < pg.P; ++pid) {
    if (seen_cnt[pid] > 0) {
      for (size_t s = 0; s < acc[pid].size(); ++s) out[pid][s] = acc[pid][s] / seen_cnt[pid];
    }
  }
  return out;
}
