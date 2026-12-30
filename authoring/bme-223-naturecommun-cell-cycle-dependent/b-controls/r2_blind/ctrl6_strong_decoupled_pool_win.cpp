#define MODE_DECOUPLED_POOL_WIN
// Shared configurable strong-baseline engine for Round 2 wrong controls (Controls 3, 4, 5, 6, 7)
// Compile with one of:
//   -DMODE_R1_WIN_ONLY         (Control 3: Round 1 winning strategy — exact windows+phases+H, no pools, no healing)
//   -DMODE_NO_HEALING          (Control 4: Strong Round 2 exact JT + pools + H + phases, omits fold-rupture/healing)
//   -DMODE_NO_PHASE_SWITCH     (Control 5: Strong Round 2 exact JT + pools + healing + H, assumes l == e)
//   -DMODE_DECOUPLED_POOL_WIN  (Control 6: Strong Round 2 exact forward model + exact window JT * exact pool factor, decoupled)
//   -DMODE_PER_COMP_H          (Control 7: Strong Round 2 exact JT + healing + pools + phases, independent H per component)
#include "path.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace ctrl_impl {

struct Seg { int iv; int64_t lo, hi; int dir; int64_t len() const { return hi - lo + 1; } };
struct ArmState { vector<Seg> segs; int64_t L = 0; vector<int64_t> folds; bool healed = false; };

static pair<vector<Seg>, vector<Seg>> split_arm(const vector<Seg>& segs, int64_t b) {
  vector<Seg> U, V;
  int64_t rem = b;
  for (const auto& s : segs) {
    int64_t len = s.len();
    if (rem <= 0) V.push_back(s);
    else if (len <= rem) { U.push_back(s); rem -= len; }
    else {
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
  vector<Seg> out; out.reserve(segs.size());
  for (int i = (int)segs.size() - 1; i >= 0; --i) { Seg s = segs[i]; s.dir = -s.dir; out.push_back(s); }
  return out;
}

static ArmState step_bridge(const ArmState& cur, int t, int64_t b1, int q_t, int bit, bool use_healing) {
  if ((use_healing && cur.healed) || cur.L == 0) return cur;
  int64_t b = 0;
  bool hit_fold = false;
  if (t == 1) {
    b = b1;
  } else {
    int64_t r = (cur.L * (int64_t)q_t) / 100;
    if (use_healing) {
      int64_t rad = cur.L / 4;
      int64_t best_d = numeric_limits<int64_t>::max(), best_j = -1;
      for (int64_t j : cur.folds) {
        int64_t d = llabs(j - r);
        if (d <= rad && (d < best_d || (d == best_d && j < best_j))) { best_d = d; best_j = j; }
      }
      if (best_j >= 0) { b = best_j; hit_fold = true; }
      else b = r;
    } else {
      b = r;
    }
  }
  auto [U, V] = split_arm(cur.segs, b);
  ArmState nxt;
  nxt.healed = use_healing && hit_fold;
  if (bit == 0) {
    nxt.segs = move(U); nxt.L = b;
    if (use_healing) for (int64_t j : cur.folds) if (j < b) nxt.folds.push_back(j);
  } else {
    nxt.segs = cur.segs;
    auto rv = reverse_arm(V);
    nxt.segs.insert(nxt.segs.end(), rv.begin(), rv.end());
    nxt.L = 2 * cur.L - b;
    if (use_healing) {
      for (int64_t j : cur.folds) nxt.folds.push_back(j);
      if (b < cur.L) nxt.folds.push_back(cur.L);
      for (int64_t j : cur.folds) if (j > b) nxt.folds.push_back(2 * cur.L - j);
      sort(nxt.folds.begin(), nxt.folds.end());
    }
  }
  return nxt;
}

struct AcentricState { int n1, n2, n3; double prob; };
static double binom_pmf(int n, int k) {
  if (k < 0 || k > n) return 0.0;
  double c = 1.0; for (int i = 1; i <= k; ++i) c = c * (n - k + i) / i;
  return ldexp(c, -n);
}
static vector<AcentricState> build_acentric_states(int u) {
  vector<AcentricState> out;
  int mk1 = 2 / u;
  for (int k1 = 0; k1 <= mk1; ++k1) {
    double p1 = binom_pmf(mk1, k1);
    for (int k2 = 0; k2 <= 2 * k1; ++k2) {
      double p2 = binom_pmf(2 * k1, k2);
      for (int k3 = 0; k3 <= 2 * k2; ++k3)
        out.push_back({k1 * u, k2 * u, k3 * u, p1 * p2 * binom_pmf(2 * k2, k3)});
    }
  }
  return out;
}

struct PathModel {
  int cls = -1, n_states = 0;
  vector<double> prior;
  vector<int> win_ids, probe_ids;
  vector<double> win_contrib;
  vector<array<int, 3>> probe_cnt;
};

static PathModel build_path_model(const Genome& g, int pid, const vector<int>& chr_to_idx,
                                  const vector<vector<int>>& iv_to_wins,
                                  const vector<vector<int>>& iv_to_probes, bool use_healing) {
  const path& p = g.paths[pid];
  PathModel pm;
  int m_iv = (int)p.nodes.size() / 2;
  vector<pair<int, int>> iv_dirs;
  for (int r = 0; r < m_iv; ++r) { int u = p.nodes[2*r]; int iv = u/2; iv_dirs.push_back({iv, (u==2*iv)?+1:-1}); }
  vector<int> wset, pset;
  for (auto [iv, dir] : iv_dirs) {
    for (int w : iv_to_wins[iv]) wset.push_back(w);
    for (int pr : iv_to_probes[iv]) pset.push_back(pr);
  }
  sort(wset.begin(), wset.end()); wset.erase(unique(wset.begin(), wset.end()), wset.end());
  sort(pset.begin(), pset.end()); pset.erase(unique(pset.begin(), pset.end()), pset.end());
  pm.win_ids = wset; pm.probe_ids = pset;
  auto get_w = [&](int w){ return (int)(lower_bound(wset.begin(), wset.end(), w) - wset.begin()); };
  auto get_p = [&](int pr){ return (int)(lower_bound(pset.begin(), pset.end(), pr) - pset.begin()); };

  if (!p.is_circle && p.n_centromere == 1) {
    pm.cls = 0;
    int r_cent = -1;
    for (int r = 0; r < m_iv; ++r) {
      int iv = iv_dirs[r].first; const auto& in = g.intervals[iv]; const auto& ch = g.chromosomes[chr_to_idx[in.chr]];
      if (in.lo <= ch.first && in.hi >= ch.last) { r_cent = r; break; }
    }
    vector<Seg> prefix, arm0;
    vector<int64_t> arm_off(g.intervals.size(), -1);
    vector<int> iv_dir_map(g.intervals.size(), 0);
    int64_t acc = 0;
    for (int r = 0; r < m_iv; ++r) {
      auto [iv, dir] = iv_dirs[r]; iv_dir_map[iv] = dir; const auto& in = g.intervals[iv];
      if (r < r_cent) prefix.push_back({iv, in.lo, in.hi, dir});
      else if (r == r_cent) {
        const auto& ch = g.chromosomes[chr_to_idx[in.chr]]; arm_off[iv] = 0;
        if (dir > 0) { prefix.push_back({iv, in.lo, ch.last, +1}); if (in.hi > ch.last) { arm0.push_back({iv, ch.last+1, in.hi, +1}); acc += in.hi - ch.last; } }
        else { prefix.push_back({iv, ch.first, in.hi, -1}); if (in.lo < ch.first) { arm0.push_back({iv, in.lo, ch.first-1, -1}); acc += ch.first - in.lo; } }
      } else { arm_off[iv] = acc; arm0.push_back({iv, in.lo, in.hi, dir}); acc += (int64_t)in.hi - in.lo + 1; }
    }
    vector<pair<int64_t, double>> br_sites; double wsum = 0;
    for (const auto& s : g.sites) if (g.bp[2*s.interval].path_ID == pid) {
      int iv = s.interval, dir = iv_dir_map[iv]; const auto& in = g.intervals[iv];
      int64_t b1 = arm_off[iv];
      if (iv == iv_dirs[r_cent].first) {
        const auto& ch = g.chromosomes[chr_to_idx[in.chr]];
        b1 += (dir > 0) ? ((int64_t)s.after - ch.last) : ((int64_t)(ch.first - 1) - s.after);
      } else {
        b1 += (dir > 0) ? ((int64_t)s.after - in.lo + 1) : ((int64_t)in.hi - s.after);
      }
      br_sites.push_back({b1, s.weight}); wsum += s.weight;
    }
    int k = (int)br_sites.size();
    pm.n_states = 8 * k; pm.prior.resize(pm.n_states);
    pm.win_contrib.assign(wset.size() * pm.n_states * 6, 0.0);
    pm.probe_cnt.assign(pset.size() * pm.n_states, {0, 0, 0});
    vector<array<double, 2>> pref_win(wset.size(), {0.0, 0.0});
    for (const auto& seg : prefix) {
      const auto& in = g.intervals[seg.iv];
      for (int w : iv_to_wins[seg.iv]) {
        const auto& win = g.windows[w];
        int64_t ov = min<int64_t>(win.hi, seg.hi) - max<int64_t>(win.lo, seg.lo) + 1;
        if (ov > 0) pref_win[get_w(w)][in.hap] += (double)ov / (double)(win.hi - win.lo + 1);
      }
    }
    ArmState init{arm0, acc, {}, false};
    auto accum = [&](int st, int t, const vector<Seg>& segs) {
      for (int wi = 0; wi < (int)wset.size(); ++wi) {
        pm.win_contrib[(wi*pm.n_states+st)*6 + t*2 + 0] += pref_win[wi][0];
        pm.win_contrib[(wi*pm.n_states+st)*6 + t*2 + 1] += pref_win[wi][1];
      }
      for (const auto& seg : segs) {
        const auto& in = g.intervals[seg.iv];
        for (int w : iv_to_wins[seg.iv]) {
          const auto& win = g.windows[w];
          int64_t ov = min<int64_t>(win.hi, seg.hi) - max<int64_t>(win.lo, seg.lo) + 1;
          if (ov > 0) pm.win_contrib[(get_w(w)*pm.n_states+st)*6 + t*2 + in.hap] += (double)ov / (double)(win.hi - win.lo + 1);
        }
        for (int pr : iv_to_probes[seg.iv]) {
          int pos = g.pools[pr/3].probe[pr%3].pos;
          if (seg.lo <= pos && pos <= seg.hi) pm.probe_cnt[get_p(pr)*pm.n_states+st][t] += 1;
        }
      }
    };
    for (int i = 0; i < k; ++i) {
      double wp = (br_sites[i].second / wsum) * 0.125;
      for (int b1 = 0; b1 < 2; ++b1) {
        ArmState s1 = step_bridge(init, 1, br_sites[i].first, 0, b1, use_healing);
        for (int b2 = 0; b2 < 2; ++b2) {
          ArmState s2 = step_bridge(s1, 2, 0, g.q2, b2, use_healing);
          for (int b3 = 0; b3 < 2; ++b3) {
            ArmState s3 = step_bridge(s2, 3, 0, g.q3, b3, use_healing);
            int st = 8*i + 4*b1 + 2*b2 + b3;
            pm.prior[st] = wp;
            accum(st, 0, s1.segs); accum(st, 1, s2.segs); accum(st, 2, s3.segs);
          }
        }
      }
    }
  } else {
    pm.cls = p.is_circle ? 2 : 1;
    static const auto lin = build_acentric_states(2);
    static const auto cir = build_acentric_states(1);
    const auto& states = p.is_circle ? cir : lin;
    pm.n_states = (int)states.size(); pm.prior.resize(pm.n_states);
    pm.win_contrib.assign(wset.size() * pm.n_states * 6, 0.0);
    pm.probe_cnt.assign(pset.size() * pm.n_states, {0, 0, 0});
    vector<array<double, 2>> base_win(wset.size(), {0.0, 0.0});
    for (auto [iv, dir] : iv_dirs) {
      const auto& in = g.intervals[iv];
      for (int w : iv_to_wins[iv]) {
        const auto& win = g.windows[w];
        int64_t ov = min<int64_t>(win.hi, in.hi) - max<int64_t>(win.lo, in.lo) + 1;
        if (ov > 0) base_win[get_w(w)][in.hap] += (double)ov / (double)(win.hi - win.lo + 1);
      }
    }
    for (int st = 0; st < pm.n_states; ++st) {
      pm.prior[st] = states[st].prob;
      int ns[3] = {states[st].n1, states[st].n2, states[st].n3};
      for (int wi = 0; wi < (int)wset.size(); ++wi)
        for (int t = 0; t < 3; ++t) {
          pm.win_contrib[(wi*pm.n_states+st)*6 + t*2 + 0] = base_win[wi][0] * ns[t];
          pm.win_contrib[(wi*pm.n_states+st)*6 + t*2 + 1] = base_win[wi][1] * ns[t];
        }
      for (int pi = 0; pi < (int)pset.size(); ++pi) pm.probe_cnt[pi*pm.n_states+st] = {ns[0], ns[1], ns[2]};
    }
  }
  return pm;
}

static double logsumexp(double a, double b) {
  if (a == -INFINITY) return b;
  if (b == -INFINITY) return a;
  if (a < b) swap(a, b);
  return a + log1p(exp(b - a));
}

static Probabilities solve_jt(const Genome& g, bool use_healing, bool use_pools,
                              bool use_phase_switch, bool per_comp_H) {
  int C = (int)g.chromosomes.size(), P = (int)g.paths.size(), W = (int)g.windows.size();
  int M = use_pools ? (int)g.pools.size() : 0;
  vector<int> chr_to_idx(23, -1);
  for (int c = 0; c < C; ++c) chr_to_idx[g.chromosomes[c].id] = c;
  vector<vector<int>> iv_to_wins(g.intervals.size()), iv_to_probes(g.intervals.size());
  for (int w = 0; w < W; ++w)
    for (int iv = 0; iv < (int)g.intervals.size(); ++iv)
      if (g.intervals[iv].chr == g.windows[w].chr && g.intervals[iv].lo <= g.windows[w].hi && g.windows[w].lo <= g.intervals[iv].hi)
        iv_to_wins[iv].push_back(w);
  for (int m = 0; m < M; ++m)
    for (int r = 0; r < 3; ++r) iv_to_probes[g.pools[m].probe[r].interval].push_back(m*3+r);

  vector<PathModel> pms(P);
  for (int p = 0; p < P; ++p) pms[p] = build_path_model(g, p, chr_to_idx, iv_to_wins, iv_to_probes, use_healing);

  vector<vector<pair<int, int>>> win_paths(W);
  vector<array<double, 6>> win_const(W, {0,0,0,0,0,0});
  for (int p = 0; p < P; ++p) {
    for (int wi = 0; wi < (int)pms[p].win_ids.size(); ++wi) {
      int w = pms[p].win_ids[wi];
      bool varies = false;
      for (int st = 1; st < pms[p].n_states && !varies; ++st)
        for (int k = 0; k < 6; ++k)
          if (fabs(pms[p].win_contrib[(wi*pms[p].n_states+st)*6+k] - pms[p].win_contrib[(wi*pms[p].n_states)*6+k]) > 1e-15) varies = true;
      if (varies) win_paths[w].push_back({p, wi});
      else for (int k = 0; k < 6; ++k) win_const[w][k] += pms[p].win_contrib[(wi*pms[p].n_states)*6+k];
    }
  }

  struct PoolRef { array<int, 3> pid, pi; };
  vector<PoolRef> prefs(M);
  for (int m = 0; m < M; ++m)
    for (int r = 0; r < 3; ++r) {
      int iv = g.pools[m].probe[r].interval; int pid = g.bp[2*iv].path_ID;
      prefs[m].pid[r] = pid;
      const auto& pset = pms[pid].probe_ids;
      prefs[m].pi[r] = (int)(lower_bound(pset.begin(), pset.end(), m*3+r) - pset.begin());
    }

  int NV = P + C;
  vector<int> full_dom(NV);
  for (int p = 0; p < P; ++p) full_dom[p] = pms[p].n_states;
  for (int c = 0; c < C; ++c) full_dom[P + c] = 4;
  vector<vector<double>> phase_prior(C, vector<double>(4));
  for (int c = 0; c < C; ++c) {
    double f = g.chromosomes[c].flip;
    double sw = use_phase_switch ? g.phase_switch : 0.0;
    phase_prior[c] = {(1-f)*(1-sw), (1-f)*sw, f*sw, f*(1-sw)};
  }

  // Build connected components independent of H
  vector<vector<int>> adj(NV);
  auto add_clq = [&](const vector<int>& vs) {
    for (size_t i = 0; i < vs.size(); ++i)
      for (size_t j = i + 1; j < vs.size(); ++j) { adj[vs[i]].push_back(vs[j]); adj[vs[j]].push_back(vs[i]); }
  };
  for (int m = 0; m < M; ++m) add_clq({prefs[m].pid[0], prefs[m].pid[1], prefs[m].pid[2]});
  vector<vector<int>> win_scopes(W);
  for (int w = 0; w < W; ++w) {
    vector<int> vs = {P + chr_to_idx[g.windows[w].chr]};
    for (auto [p, wi] : win_paths[w]) vs.push_back(p);
    sort(vs.begin(), vs.end()); win_scopes[w] = vs; add_clq(vs);
  }
  vector<int> comp_id(NV, -1); int n_comp = 0; vector<vector<int>> comps;
  for (int v = 0; v < NV; ++v) {
    if (comp_id[v] >= 0) continue;
    int cid = n_comp++; vector<int> q = {v}; comp_id[v] = cid;
    for (size_t qi = 0; qi < q.size(); ++qi)
      for (int nb : adj[q[qi]]) if (comp_id[nb] < 0) { comp_id[nb] = cid; q.push_back(nb); }
    sort(q.begin(), q.end()); comps.push_back(move(q));
  }
  vector<vector<int>> comp_pools(n_comp), comp_wins(n_comp);
  for (int m = 0; m < M; ++m) comp_pools[comp_id[prefs[m].pid[0]]].push_back(m);
  for (int w = 0; w < W; ++w) comp_wins[comp_id[win_scopes[w][0]]].push_back(w);

  // Per component, per H: logZ_comp[cid][H] and marginals
  vector<array<double, 2>> comp_logZ(n_comp, {-INFINITY, -INFINITY});
  vector<vector<double>> margH[2];
  for (int H = 0; H < 2; ++H) {
    margH[H].resize(NV);
    for (int v = 0; v < NV; ++v) margH[H][v].assign(full_dom[v], 0.0);

    for (int cid = 0; cid < n_comp; ++cid) {
      const auto& cvars = comps[cid]; int K = (int)cvars.size();
      vector<int> g2l(NV, -1); for (int i = 0; i < K; ++i) g2l[cvars[i]] = i;
      vector<vector<int>> alive(K);
      for (int i = 0; i < K; ++i) { alive[i].resize(full_dom[cvars[i]]); iota(alive[i].begin(), alive[i].end(), 0); }

      bool feas = true;
      vector<vector<array<int, 3>>> ptriples(comp_pools[cid].size());
      for (size_t mi = 0; mi < comp_pools[cid].size(); ++mi) {
        int m = comp_pools[cid][mi];
        int E = g.pools[m].early, B2 = g.pools[m].slot[H], A3 = g.pools[m].slot[1 - H];
        int p0 = prefs[m].pid[0], p1 = prefs[m].pid[1], p2 = prefs[m].pid[2];
        int i0 = prefs[m].pi[0], i1 = prefs[m].pi[1], i2 = prefs[m].pi[2];
        for (int s0 = 0; s0 < pms[p0].n_states; ++s0) {
          auto a0 = pms[p0].probe_cnt[i0*pms[p0].n_states+s0];
          int e0 = a0[0], b0 = 2*a0[0]-a0[1], c0 = a0[2];
          if (e0 > E || b0 > B2 || c0 > A3) continue;
          for (int s1 = 0; s1 < pms[p1].n_states; ++s1) {
            auto a1 = pms[p1].probe_cnt[i1*pms[p1].n_states+s1];
            int e01 = e0+a1[0], b01 = b0+(2*a1[0]-a1[1]), c01 = c0+a1[2];
            if (e01 > E || b01 > B2 || c01 > A3) continue;
            int re = E-e01, rb = B2-b01, rc = A3-c01;
            for (int s2 = 0; s2 < pms[p2].n_states; ++s2) {
              auto a2 = pms[p2].probe_cnt[i2*pms[p2].n_states+s2];
              if (a2[0]==re && (2*a2[0]-a2[1])==rb && a2[2]==rc) ptriples[mi].push_back({s0,s1,s2});
            }
          }
        }
        if (ptriples[mi].empty()) { feas = false; break; }
      }
      if (!feas) continue;

      // AC-3
      bool chg = true;
      while (chg && feas) {
        chg = false;
        for (size_t mi = 0; mi < comp_pools[cid].size(); ++mi) {
          int m = comp_pools[cid][mi];
          vector<vector<char>> ok(3), seen(3);
          for (int r = 0; r < 3; ++r) {
            int lv = g2l[prefs[m].pid[r]];
            ok[r].assign(full_dom[cvars[lv]], 0); seen[r].assign(full_dom[cvars[lv]], 0);
            for (int s : alive[lv]) ok[r][s] = 1;
          }
          vector<array<int, 3>> kept;
          for (const auto& tr : ptriples[mi]) if (ok[0][tr[0]] && ok[1][tr[1]] && ok[2][tr[2]]) {
            kept.push_back(tr); seen[0][tr[0]] = seen[1][tr[1]] = seen[2][tr[2]] = 1;
          }
          ptriples[mi].swap(kept);
          if (ptriples[mi].empty()) { feas = false; break; }
          for (int r = 0; r < 3; ++r) {
            int lv = g2l[prefs[m].pid[r]];
            vector<int> na; for (int s : alive[lv]) if (seen[r][s]) na.push_back(s);
            if (na.size() != alive[lv].size()) { alive[lv].swap(na); chg = true; }
          }
        }
      }
      if (!feas) continue;

      vector<vector<int>> o2a(K); vector<int> adom(K);
      for (int i = 0; i < K; ++i) {
        adom[i] = (int)alive[i].size(); o2a[i].assign(full_dom[cvars[i]], -1);
        for (int j = 0; j < adom[i]; ++j) o2a[i][alive[i][j]] = j;
      }

      // Min-fill junction tree
      vector<vector<char>> ladj(K, vector<char>(K, 0));
      auto add_lc = [&](const vector<int>& vs) {
        for (size_t i = 0; i < vs.size(); ++i) for (size_t j = i+1; j < vs.size(); ++j) ladj[vs[i]][vs[j]] = ladj[vs[j]][vs[i]] = 1;
      };
      for (int m : comp_pools[cid]) add_lc({g2l[prefs[m].pid[0]], g2l[prefs[m].pid[1]], g2l[prefs[m].pid[2]]});
      for (int w : comp_wins[cid]) { vector<int> vs; for (int gv : win_scopes[w]) vs.push_back(g2l[gv]); add_lc(vs); }
      auto gadj = ladj; vector<bool> elim(K, false); vector<vector<int>> clqs;
      for (int st = 0; st < K; ++st) {
        int best = -1; double bc = 1e300;
        for (int u = 0; u < K; ++u) if (!elim[u]) {
          vector<int> nbs; double ls = log((double)adom[u]); int fill = 0;
          for (int v = 0; v < K; ++v) if (gadj[u][v]) { nbs.push_back(v); ls += log((double)adom[v]); }
          for (size_t i = 0; i < nbs.size(); ++i) for (size_t j = i+1; j < nbs.size(); ++j) if (!gadj[nbs[i]][nbs[j]]) fill++;
          double c = fill * 100.0 + ls; if (c < bc) { bc = c; best = u; }
        }
        vector<int> c = {best}; for (int v = 0; v < K; ++v) if (gadj[best][v]) c.push_back(v);
        sort(c.begin(), c.end());
        for (size_t i = 0; i < c.size(); ++i) for (size_t j = i+1; j < c.size(); ++j) if (c[i]!=best && c[j]!=best) gadj[c[i]][c[j]] = gadj[c[j]][c[i]] = 1;
        for (int v = 0; v < K; ++v) gadj[v][best] = gadj[best][v] = 0;
        elim[best] = true; clqs.push_back(move(c));
      }
      vector<vector<int>> mclq;
      for (size_t i = 0; i < clqs.size(); ++i) {
        bool sub = false;
        for (size_t j = 0; j < clqs.size(); ++j) if (i != j && clqs[j].size() >= clqs[i].size() && includes(clqs[j].begin(), clqs[j].end(), clqs[i].begin(), clqs[i].end())) {
          if (clqs[j].size() > clqs[i].size() || j < i) { sub = true; break; }
        }
        if (!sub) mclq.push_back(clqs[i]);
      }
      int NC = (int)mclq.size();
      vector<vector<pair<int, vector<int>>>> jt(NC);
      if (NC > 1) {
        struct E { int w, u, v; vector<int> sep; }; vector<E> es;
        for (int i = 0; i < NC; ++i) for (int j = i+1; j < NC; ++j) {
          vector<int> sep; set_intersection(mclq[i].begin(), mclq[i].end(), mclq[j].begin(), mclq[j].end(), back_inserter(sep));
          if (!sep.empty()) es.push_back({(int)sep.size(), i, j, move(sep)});
        }
        sort(es.begin(), es.end(), [](const E& a, const E& b){ return a.w > b.w; });
        vector<int> dsu(NC); iota(dsu.begin(), dsu.end(), 0);
        auto fn = [&](auto&& s, int x) -> int { return dsu[x]==x?x:dsu[x]=s(s,dsu[x]); };
        for (auto& e : es) { int ru = fn(fn,e.u), rv = fn(fn,e.v); if (ru!=rv) { dsu[ru]=rv; jt[e.u].push_back({e.v,e.sep}); jt[e.v].push_back({e.u,e.sep}); } }
      }
      vector<vector<int>> cp_pr(NC), cp_w(NC);
      for (int lv = 0; lv < K; ++lv) for (int ci = 0; ci < NC; ++ci) if (binary_search(mclq[ci].begin(), mclq[ci].end(), lv)) { cp_pr[ci].push_back(lv); break; }
      for (int w : comp_wins[cid]) {
        vector<int> sc; for (int gv : win_scopes[w]) sc.push_back(g2l[gv]); sort(sc.begin(), sc.end());
        for (int ci = 0; ci < NC; ++ci) if (includes(mclq[ci].begin(), mclq[ci].end(), sc.begin(), sc.end())) { cp_w[ci].push_back(w); break; }
      }

      struct ST { vector<int> vars, dims; vector<uint64_t> str; vector<pair<uint64_t, double>> ent; };
      vector<ST> pot(NC);
      bool ok_c = true;
      for (int ci = 0; ci < NC; ++ci) {
        auto& st = pot[ci]; st.vars = mclq[ci]; int D = (int)st.vars.size();
        st.dims.resize(D); st.str.resize(D); uint64_t s = 1;
        for (int i = D-1; i >= 0; --i) { st.dims[i] = adom[st.vars[i]]; st.str[i] = s; s *= st.dims[i]; }
        vector<int> pos(K, -1); for (int i = 0; i < D; ++i) pos[st.vars[i]] = i;
        struct CP { array<int, 3> p; vector<array<int, 3>> tr; };
        vector<CP> cps;
        for (size_t mi = 0; mi < comp_pools[cid].size(); ++mi) {
          int m = comp_pools[cid][mi];
          int a = g2l[prefs[m].pid[0]], b = g2l[prefs[m].pid[1]], c = g2l[prefs[m].pid[2]];
          if (pos[a]>=0 && pos[b]>=0 && pos[c]>=0) {
            CP cp; cp.p = {pos[a], pos[b], pos[c]};
            for (const auto& t : ptriples[mi]) cp.tr.push_back({o2a[a][t[0]], o2a[b][t[1]], o2a[c][t[2]]});
            cps.push_back(move(cp));
          }
        }
        struct WE { int w, pp; vector<tuple<int,int,int>> pi; };
        vector<WE> wes;
        for (int w : cp_w[ci]) {
          WE we; we.w = w; we.pp = pos[g2l[P + chr_to_idx[g.windows[w].chr]]];
          for (auto [pid, wi] : win_paths[w]) we.pi.push_back({pos[g2l[pid]], pid, wi});
          wes.push_back(move(we));
        }
        vector<pair<int, int>> pvs; for (int lv : cp_pr[ci]) pvs.push_back({pos[lv], cvars[lv]});
        vector<int> asgn(D, -1);
        auto leaf = [&]() {
          double lw = 0.0;
          for (auto [p_i, gv] : pvs) {
            int os = alive[st.vars[p_i]][asgn[p_i]];
            double pr = (gv < P) ? pms[gv].prior[os] : phase_prior[gv - P][os];
            if (pr <= 0.0) return;
            lw += log(pr);
          }
          for (const auto& we : wes) {
            int w = we.w; int ph = alive[st.vars[we.pp]][asgn[we.pp]];
            double se = (ph>>1)?-1.0:1.0, sl = (ph&1)?-1.0:1.0;
            double d[3][2] = {{win_const[w][0],win_const[w][1]},{win_const[w][2],win_const[w][3]},{win_const[w][4],win_const[w][5]}};
            for (auto [p_i, pid, wi] : we.pi) {
              int os = alive[st.vars[p_i]][asgn[p_i]];
              const double* ptr = &pms[pid].win_contrib[(wi*pms[pid].n_states+os)*6];
              d[0][0]+=ptr[0]; d[0][1]+=ptr[1]; d[1][0]+=ptr[2]; d[1][1]+=ptr[3]; d[2][0]+=ptr[4]; d[2][1]+=ptr[5];
            }
            const auto& ew = g.windows[w];
            double x = d[0][0]-1.0, y = d[0][1]-1.0;
            double rt = (ew.total-(x+y))/ew.st, rc = (ew.contrast-se*(x-y))/ew.sc;
            lw -= 0.5*(rt*rt+rc*rc);
            double b2a = 2*d[0][0]-d[1][0], b2b = 2*d[0][1]-d[1][1], den1 = 1+b2a+b2b;
            const auto& lb = g.late[w][H];
            double rt1 = (lb.total-log(den1/3.0))/lb.st, rc1 = (lb.contrast-sl*(b2a-b2b)/den1)/lb.sc;
            lw -= 0.5*(rt1*rt1+rc1*rc1);
            double a3a = d[2][0], a3b = d[2][1], den2 = 1+a3a+a3b;
            const auto& la = g.late[w][1-H];
            double rt2 = (la.total-log(den2/3.0))/la.st, rc2 = (la.contrast-sl*(a3a-a3b)/den2)/la.sc;
            lw -= 0.5*(rt2*rt2+rc2*rc2);
          }
          uint64_t key = 0; for (int i = 0; i < D; ++i) key += (uint64_t)asgn[i] * st.str[i];
          st.ent.push_back({key, lw});
        };
        auto dfsv = [&](auto&& self, int idx) -> void {
          while (idx < D && asgn[idx] >= 0) ++idx;
          if (idx == D) { leaf(); return; }
          for (int v = 0; v < st.dims[idx]; ++v) { asgn[idx] = v; self(self, idx+1); }
          asgn[idx] = -1;
        };
        auto dfsp = [&](auto&& self, int pi) -> void {
          if (pi == (int)cps.size()) { dfsv(dfsv, 0); return; }
          const auto& cp = cps[pi]; int p0=cp.p[0], p1=cp.p[1], p2=cp.p[2];
          int o0=asgn[p0], o1=asgn[p1], o2=asgn[p2];
          for (const auto& t : cp.tr) {
            if ((o0>=0 && o0!=t[0]) || (o1>=0 && o1!=t[1]) || (o2>=0 && o2!=t[2])) continue;
            asgn[p0]=t[0]; asgn[p1]=t[1]; asgn[p2]=t[2]; self(self, pi+1);
          }
          asgn[p0]=o0; asgn[p1]=o1; asgn[p2]=o2;
        };
        dfsp(dfsp, 0);
        sort(st.ent.begin(), st.ent.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
        if (st.ent.empty()) { ok_c = false; break; }
      }
      if (!ok_c) continue;

      auto marg = [&](const ST& src, const vector<int>& tv) -> ST {
        ST out; out.vars = tv; int TD = (int)tv.size(); out.dims.resize(TD); out.str.resize(TD);
        uint64_t s = 1; for (int i = TD-1; i >= 0; --i) { out.dims[i] = adom[tv[i]]; out.str[i] = s; s *= out.dims[i]; }
        int SD = (int)src.vars.size(); vector<int> mp(SD, -1);
        for (int i = 0; i < SD; ++i) { auto it = lower_bound(tv.begin(), tv.end(), src.vars[i]); if (it != tv.end() && *it == src.vars[i]) mp[i] = (int)(it - tv.begin()); }
        vector<pair<uint64_t, double>> tmp; tmp.reserve(src.ent.size());
        for (const auto& [k, lw] : src.ent) {
          uint64_t tk = 0, r = k;
          for (int i = 0; i < SD; ++i) { uint64_t v = r / src.str[i]; r %= src.str[i]; if (mp[i] >= 0) tk += v * out.str[mp[i]]; }
          tmp.push_back({tk, lw});
        }
        sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
        for (size_t i = 0; i < tmp.size(); ) {
          uint64_t k = tmp[i].first; double acc = tmp[i].second; size_t j = i+1;
          while (j < tmp.size() && tmp[j].first == k) { acc = logsumexp(acc, tmp[j].second); ++j; }
          out.ent.push_back({k, acc}); i = j;
        }
        return out;
      };
      auto mul = [&](ST& dst, const ST& msg) -> bool {
        if (msg.ent.empty()) { dst.ent.clear(); return false; }
        int SD = (int)dst.vars.size(); vector<int> mp(SD, -1);
        for (int i = 0; i < SD; ++i) { auto it = lower_bound(msg.vars.begin(), msg.vars.end(), dst.vars[i]); if (it != msg.vars.end() && *it == dst.vars[i]) mp[i] = (int)(it - msg.vars.begin()); }
        vector<pair<uint64_t, double>> kept; kept.reserve(dst.ent.size());
        for (const auto& [k, lw] : dst.ent) {
          uint64_t mk = 0, r = k;
          for (int i = 0; i < SD; ++i) { uint64_t v = r / dst.str[i]; r %= dst.str[i]; if (mp[i] >= 0) mk += v * msg.str[mp[i]]; }
          auto it = lower_bound(msg.ent.begin(), msg.ent.end(), make_pair(mk, -INFINITY), [](const auto& a, const auto& b){ return a.first < b.first; });
          if (it != msg.ent.end() && it->first == mk) kept.push_back({k, lw + it->second});
        }
        dst.ent.swap(kept); return !dst.ent.empty();
      };

      vector<int> par(NC, -1), ord = {0}; vector<vector<int>> sep_p(NC);
      for (size_t oi = 0; oi < ord.size(); ++oi) {
        int u = ord[oi];
        for (const auto& [v, sep] : jt[u]) if (v != par[u]) { par[v] = u; sep_p[v] = sep; ord.push_back(v); }
      }
      vector<ST> up(NC), dn(NC), bel(NC);
      for (int oi = NC-1; oi >= 1; --oi) {
        int u = ord[oi]; ST b = pot[u];
        for (const auto& [v, sep] : jt[u]) if (v != par[u]) if (!mul(b, up[v])) { ok_c = false; break; }
        if (!ok_c) break;
        up[u] = marg(b, sep_p[u]); if (up[u].ent.empty()) { ok_c = false; break; }
      }
      if (!ok_c) continue;
      for (int oi = 0; oi < NC; ++oi) {
        int u = ord[oi]; bel[u] = pot[u];
        if (par[u] >= 0 && !mul(bel[u], dn[u])) { ok_c = false; break; }
        for (const auto& [v, sep] : jt[u]) if (v != par[u]) if (!mul(bel[u], up[v])) { ok_c = false; break; }
        if (!ok_c) break;
        for (const auto& [v, sep] : jt[u]) if (v != par[u]) {
          ST tmp = pot[u]; if (par[u] >= 0) mul(tmp, dn[u]);
          for (const auto& [v2, sep2] : jt[u]) if (v2 != par[u] && v2 != v) mul(tmp, up[v2]);
          dn[v] = marg(tmp, sep); if (dn[v].ent.empty()) { ok_c = false; break; }
        }
        if (!ok_c) break;
      }
      if (!ok_c) continue;
      double cz = -INFINITY; for (const auto& [k, lw] : bel[0].ent) cz = logsumexp(cz, lw);
      if (cz == -INFINITY) continue;
      comp_logZ[cid][H] = cz;
      for (int lv = 0; lv < K; ++lv) {
        int gv = cvars[lv], ci = 0;
        for (int c = 0; c < NC; ++c) if (binary_search(mclq[c].begin(), mclq[c].end(), lv)) { ci = c; break; }
        auto m = marg(bel[ci], {lv});
        double mz = -INFINITY; for (const auto& [k, lw] : m.ent) mz = logsumexp(mz, lw);
        for (const auto& [k, lw] : m.ent) margH[H][gv][alive[lv][(int)k]] = exp(lw - mz);
      }
    }
  }

  Probabilities out(NV);
  if (!per_comp_H) {
    double logZ[2] = {log(1.0 - g.swap_prior), log(g.swap_prior)};
    for (int H = 0; H < 2; ++H) {
      for (int cid = 0; cid < n_comp; ++cid) {
        if (comp_logZ[cid][H] == -INFINITY) { logZ[H] = -INFINITY; break; }
        logZ[H] += comp_logZ[cid][H];
      }
    }
    if (logZ[0] == -INFINITY && logZ[1] == -INFINITY) {
      // Fallback when wrong model (e.g. no-healing) has zero pool support: use window-only!
      if (use_pools) return solve_jt(g, use_healing, false, use_phase_switch, false);
      for (int v = 0; v < NV; ++v) out[v].assign(full_dom[v], 1.0 / full_dom[v]);
      return out;
    }
    double lZ = logsumexp(logZ[0], logZ[1]);
    double w0 = (logZ[0] == -INFINITY) ? 0.0 : exp(logZ[0] - lZ);
    double w1 = (logZ[1] == -INFINITY) ? 0.0 : exp(logZ[1] - lZ);
    for (int v = 0; v < NV; ++v) {
      out[v].resize(full_dom[v]); double s = 0;
      for (int i = 0; i < full_dom[v]; ++i) { out[v][i] = w0 * margH[0][v][i] + w1 * margH[1][v][i]; s += out[v][i]; }
      if (s > 0) for (double& x : out[v]) x /= s;
    }
  } else {
    // Independent H per connected component!
    for (int cid = 0; cid < n_comp; ++cid) {
      double z0 = (comp_logZ[cid][0] == -INFINITY) ? -INFINITY : comp_logZ[cid][0] + log(1.0 - g.swap_prior);
      double z1 = (comp_logZ[cid][1] == -INFINITY) ? -INFINITY : comp_logZ[cid][1] + log(g.swap_prior);
      double lZ = logsumexp(z0, z1);
      double w0 = (z0 == -INFINITY) ? 0.0 : exp(z0 - lZ);
      double w1 = (z1 == -INFINITY) ? 0.0 : exp(z1 - lZ);
      for (int gv : comps[cid]) {
        out[gv].resize(full_dom[gv]); double s = 0;
        for (int i = 0; i < full_dom[gv]; ++i) { out[gv][i] = w0 * margH[0][gv][i] + w1 * margH[1][gv][i]; s += out[gv][i]; }
        if (s > 0) for (double& x : out[gv]) x /= s;
      }
    }
  }
  return out;
}

// Control 6: Decoupled exact-window + exact-pool-per-pool (computes exact window posterior AND exact per-pool posterior separately, then multiplies & normalizes!)
static Probabilities solve_decoupled_win_pool(const Genome& g) {
  auto win_post = solve_jt(g, true, false, true, false);
  // Now compute exact pool posterior ignoring windows (just pool + prior + H), then combine!
  int C = (int)g.chromosomes.size(), P = (int)g.paths.size(), M = (int)g.pools.size();
  vector<int> chr_to_idx(23, -1); for (int c = 0; c < C; ++c) chr_to_idx[g.chromosomes[c].id] = c;
  vector<vector<int>> empty_w(g.intervals.size()), iv_to_probes(g.intervals.size());
  for (int m = 0; m < M; ++m) for (int r = 0; r < 3; ++r) iv_to_probes[g.pools[m].probe[r].interval].push_back(m*3+r);
  vector<PathModel> pms(P);
  for (int p = 0; p < P; ++p) pms[p] = build_path_model(g, p, chr_to_idx, empty_w, iv_to_probes, true);

  // Per-pool exact posterior reweighting win_post marginals independently for each pool!
  auto out = win_post;
  for (int m = 0; m < M; ++m) {
    int p0 = g.bp[2*g.pools[m].probe[0].interval].path_ID;
    int p1 = g.bp[2*g.pools[m].probe[1].interval].path_ID;
    int p2 = g.bp[2*g.pools[m].probe[2].interval].path_ID;
    auto gp = [&](int pid, int pr){ const auto& ps = pms[pid].probe_ids; return (int)(lower_bound(ps.begin(), ps.end(), pr) - ps.begin()); };
    int i0 = gp(p0, m*3+0), i1 = gp(p1, m*3+1), i2 = gp(p2, m*3+2);
    vector<double> m0(pms[p0].n_states, 0), m1(pms[p1].n_states, 0), m2(pms[p2].n_states, 0);
    double Z = 0;
    for (int H = 0; H < 2; ++H) {
      double pH = H ? g.swap_prior : (1.0 - g.swap_prior);
      int E = g.pools[m].early, B2 = g.pools[m].slot[H], A3 = g.pools[m].slot[1-H];
      for (int s0 = 0; s0 < pms[p0].n_states; ++s0) {
        if (win_post[p0][s0] <= 0) continue;
        auto a0 = pms[p0].probe_cnt[i0*pms[p0].n_states+s0];
        if (a0[0]>E || (2*a0[0]-a0[1])>B2 || a0[2]>A3) continue;
        for (int s1 = 0; s1 < pms[p1].n_states; ++s1) {
          if (win_post[p1][s1] <= 0) continue;
          auto a1 = pms[p1].probe_cnt[i1*pms[p1].n_states+s1];
          int re = E - a0[0] - a1[0];
          int rb = B2 - (2*a0[0]-a0[1]) - (2*a1[0]-a1[1]);
          int rc = A3 - a0[2] - a1[2];
          if (re < 0 || rb < 0 || rc < 0) continue;
          for (int s2 = 0; s2 < pms[p2].n_states; ++s2) {
            if (win_post[p2][s2] <= 0) continue;
            auto a2 = pms[p2].probe_cnt[i2*pms[p2].n_states+s2];
            if (a2[0]==re && (2*a2[0]-a2[1])==rb && a2[2]==rc) {
              double w = pH * win_post[p0][s0] * win_post[p1][s1] * win_post[p2][s2];
              m0[s0] += w; m1[s1] += w; m2[s2] += w; Z += w;
            }
          }
        }
      }
    }
    if (Z > 0) {
      for (double& x : m0) x /= Z;
      for (double& x : m1) x /= Z;
      for (double& x : m2) x /= Z;
      out[p0] = m0; out[p1] = m1; out[p2] = m2;
    }
  }
  return out;
}

} // namespace ctrl_impl

Probabilities infer(const Genome& g) {
#if defined(MODE_R1_WIN_ONLY)
  return ctrl_impl::solve_jt(g, false, false, true, false);
#elif defined(MODE_NO_HEALING)
  return ctrl_impl::solve_jt(g, false, true, true, false);
#elif defined(MODE_NO_PHASE_SWITCH)
  return ctrl_impl::solve_jt(g, true, true, false, false);
#elif defined(MODE_DECOUPLED_POOL_WIN)
  return ctrl_impl::solve_decoupled_win_pool(g);
#elif defined(MODE_PER_COMP_H)
  return ctrl_impl::solve_jt(g, true, true, true, true);
#else
  return {};
#endif
}
