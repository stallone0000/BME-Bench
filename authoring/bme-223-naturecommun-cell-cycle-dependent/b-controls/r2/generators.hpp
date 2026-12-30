#pragma once
#include "engine.hpp"

namespace r2 {

struct Truth {
  vector<int> path_state;
  vector<int> chr_phase;
  int H;
  vector<array<array<double, 2>, 3>> win_true_d;
};

struct CallInstance {
  Genome g;
  vector<pair<int, int>> joins;
  Truth truth;
};

inline void write_call(ostream& os, const CallInstance& ci) {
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
  for (const auto& [u, v] : ci.joins) {
    os << u << ' ' << v << '\n';
  }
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

struct PanelMetrics {
  double bridge = 0, linear = 0, circle = 0, phase = 0, dosage = 0;
  int n_calls = 0;
  int cons_fail = 0;
  double max_cons_err = 0;
  void add(const Genome& g, const ParsedGenome& pg, const Truth& tr, const Probabilities& pred) {
    double mb = 0, ml = 0, mc = 0;
    int nb = 0, nl = 0, nc = 0;
    for (int pid = 0; pid < pg.P; ++pid) {
      int true_s = tr.path_state[pid];
      double brier = 0.0;
      for (size_t s = 0; s < pred[pid].size(); ++s) {
        double d = pred[pid][s] - ((int)s == true_s ? 1.0 : 0.0);
        brier += d * d;
      }
      if (pg.pmodels[pid].cls == CLS_BRIDGE) { mb += brier; nb++; }
      else if (pg.pmodels[pid].cls == CLS_LINEAR) { ml += brier; nl++; }
      else { mc += brier; nc++; }
    }
    double mp = 0;
    for (int c = 0; c < pg.C; ++c) {
      int true_ph = tr.chr_phase[c];
      double brier = 0.0;
      for (int s = 0; s < 4; ++s) {
        double d = pred[pg.P + c][s] - (s == true_ph ? 1.0 : 0.0);
        brier += d * d;
      }
      mp += brier;
    }
    double dm = 0.0;
    static const double inv2t[3] = {0.5, 0.25, 0.125};
    for (int w = 0; w < pg.W; ++w) {
      double dhat[3][2];
      for (int t = 0; t < 3; ++t) {
        dhat[t][0] = pg.base_win_d[w][0];
        dhat[t][1] = pg.base_win_d[w][1];
      }
      for (auto [pid, lwi] : pg.win_paths[w]) {
        const auto& pm = pg.pmodels[pid];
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
          double diff = (dhat[t][h] - tr.win_true_d[w][t][h]) * inv2t[t];
          dm += diff * diff;
        }
      }
    }
    bridge += mb / nb;
    linear += ml / nl;
    circle += mc / nc;
    phase += mp / pg.C;
    dosage += dm / (6.0 * pg.W);
    n_calls++;
    double cerr = 0.0;
    if (!check_conservation(g, pg, pred, cerr)) cons_fail++;
    max_cons_err = max(max_cons_err, cerr);
  }
  void finalize() {
    if (n_calls > 0) {
      bridge /= n_calls; linear /= n_calls; circle /= n_calls; phase /= n_calls; dosage /= n_calls;
    }
  }
};

inline int sample_disc(mt19937_64& rng, const vector<double>& probs) {
  double u = uniform_real_distribution<double>(0.0, 1.0)(rng);
  double acc = 0.0;
  for (size_t i = 0; i < probs.size(); ++i) {
    acc += probs[i];
    if (u <= acc || i + 1 == probs.size()) return (int)i;
  }
  return (int)probs.size() - 1;
}

inline void simulate_observations(CallInstance& ci, mt19937_64& rng) {
  ci.g.get_derivative_genome(ci.joins);
  ParsedGenome pg = parse_genome(ci.g);

  ci.truth.path_state.resize(pg.P);
  for (int pid = 0; pid < pg.P; ++pid) {
    ci.truth.path_state[pid] = sample_disc(rng, pg.pmodels[pid].priors);
  }
  ci.truth.chr_phase.resize(pg.C);
  for (int c = 0; c < pg.C; ++c) {
    double f = ci.g.chromosomes[c].flip;
    double ps = ci.g.phase_switch;
    int e = (uniform_real_distribution<double>(0.0, 1.0)(rng) < f) ? 1 : 0;
    int sw = (uniform_real_distribution<double>(0.0, 1.0)(rng) < ps) ? 1 : 0;
    int l = e ^ sw;
    ci.truth.chr_phase[c] = 2 * e + l;
  }
  ci.truth.H = (uniform_real_distribution<double>(0.0, 1.0)(rng) < ci.g.swap_prior) ? 1 : 0;

  normal_distribution<double> N01(0.0, 1.0);
  ci.truth.win_true_d.resize(pg.W);
  for (int w = 0; w < pg.W; ++w) {
    for (int t = 0; t < 3; ++t) {
      ci.truth.win_true_d[w][t][0] = pg.base_win_d[w][0];
      ci.truth.win_true_d[w][t][1] = pg.base_win_d[w][1];
    }
    for (auto [pid, lwi] : pg.win_paths[w]) {
      int s = ci.truth.path_state[pid];
      const auto& pm = pg.pmodels[pid];
      int nw = pm.win_ids.size();
      const auto& arr = pm.win_d[s * nw + lwi];
      for (int t = 0; t < 3; ++t) {
        ci.truth.win_true_d[w][t][0] += arr[t][0];
        ci.truth.win_true_d[w][t][1] += arr[t][1];
      }
    }
    int cidx = pg.chr_to_idx[ci.g.windows[w].chr];
    int ph = ci.truth.chr_phase[cidx];
    double se = (ph >> 1) ? -1.0 : 1.0;
    double sl = (ph & 1) ? -1.0 : 1.0;

    auto& we = ci.g.windows[w];
    double x = ci.truth.win_true_d[w][0][0] - 1.0;
    double y = ci.truth.win_true_d[w][0][1] - 1.0;
    we.total = (x + y) + we.st * N01(rng);
    we.contrast = se * (x - y) + we.sc * N01(rng);

    double a2 = 2.0 * ci.truth.win_true_d[w][0][0] - ci.truth.win_true_d[w][1][0];
    double b2 = 2.0 * ci.truth.win_true_d[w][0][1] - ci.truth.win_true_d[w][1][1];
    double a3 = ci.truth.win_true_d[w][2][0];
    double b3 = ci.truth.win_true_d[w][2][1];

    int H = ci.truth.H;
    auto& wb2 = ci.g.late[w][H];
    wb2.chr = we.chr; wb2.lo = we.lo; wb2.hi = we.hi;
    wb2.total = log((1.0 + a2 + b2) / 3.0) + wb2.st * N01(rng);
    wb2.contrast = sl * (a2 - b2) / (1.0 + a2 + b2) + wb2.sc * N01(rng);

    auto& wa3 = ci.g.late[w][1 - H];
    wa3.chr = we.chr; wa3.lo = we.lo; wa3.hi = we.hi;
    wa3.total = log((1.0 + a3 + b3) / 3.0) + wa3.st * N01(rng);
    wa3.contrast = sl * (a3 - b3) / (1.0 + a3 + b3) + wa3.sc * N01(rng);
  }

  for (int m = 0; m < pg.M; ++m) {
    int S1 = 0, S2 = 0, S3 = 0;
    for (int slot = 0; slot < 3; ++slot) {
      auto [pid, lpi] = pg.pool_paths[m][slot];
      int s = ci.truth.path_state[pid];
      const auto& pm = pg.pmodels[pid];
      int npr = pm.probes.size();
      auto cnt = pm.probe_c[s * npr + lpi];
      S1 += cnt[0]; S2 += cnt[1]; S3 += cnt[2];
    }
    int H = ci.truth.H;
    ci.g.pools[m].early = S1;
    ci.g.pools[m].slot[H] = 2 * S1 - S2;
    ci.g.pools[m].slot[1 - H] = S3;
  }
}

struct PathGeometry {
  int pid;
  PathClass cls;
  vector<Seg> arm_segs;
  int64_t arm_len = 0;
  int r_cent = -1, cent_iv = -1, cent_dir = 1, cent_first = 0, cent_last = 0;
};

inline vector<PathGeometry> extract_geometries(const Genome& g) {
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
          if (segs[r].dir == +1 && ch.last < segs[r].hi) {
            pg.arm_segs.push_back({segs[r].iv, segs[r].chr, segs[r].hap, ch.last + 1, segs[r].hi, +1});
          } else if (segs[r].dir == -1 && ch.first > segs[r].lo) {
            pg.arm_segs.push_back({segs[r].iv, segs[r].chr, segs[r].hap, segs[r].lo, ch.first - 1, -1});
          }
          break;
        }
      }
      for (int r = pg.r_cent + 1; r < m; ++r) pg.arm_segs.push_back(segs[r]);
    }
    for (const auto& s : pg.arm_segs) pg.arm_len += s.len();
  }
  return res;
}

inline Probe pick_probe_at_frac(const PathGeometry& pg, double frac, set<pair<int, int>>& used) {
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

inline bool pick_site_at_frac(const PathGeometry& pg, const Genome& g, double frac,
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

inline void add_pools_with_structure(
    CallInstance& ci, const vector<PathGeometry>& geoms,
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
  double st_b, sc_b; // bridge window early sd (late = 0.52 * early)
  double st_l, sc_l; // linear window early sd
  double st_c, sc_c; // circle window early sd
  double late_ratio; // late_sd / early_sd
  int n_prefix_wins; // prefix windows per chromosome (whole-chromosome tiling)
  double flip_lo, flip_hi;
  double psw_lo, psw_hi;
  double swap_lo, swap_hi;
  int q2_lo, q2_hi, q3_lo, q3_hi;
};

inline void add_win(Genome& g, int chr, int lo, int hi, double st_e, double sc_e,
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

inline void add_prefix_wins(Genome& g, int chr, int p_lo, int p_hi, int n_wins,
                            double st, double sc, double lr, mt19937_64& rng) {
  if (n_wins <= 0 || p_hi <= p_lo) return;
  int step = max(1, (p_hi - p_lo + 1) / n_wins);
  for (int i = 0; i < n_wins; ++i) {
    int lo = p_lo + i * step;
    int hi = (i + 1 == n_wins) ? p_hi : (lo + step - 1);
    if (lo <= hi) add_win(g, chr, lo, hi, st, sc, lr, rng);
  }
}

// =========================================================================
// Panel 0: Inversions
// =========================================================================
inline CallInstance gen_inversions(mt19937_64& rng, const PanelConfig& cfg) {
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
  ci.g.intervals.push_back({chr_id, 0, 1, a0});        // iv0: 0,1 (cent, tel 0)
  ci.g.intervals.push_back({chr_id, 0, a0 + 1, b0});   // iv1: 2,3
  ci.g.intervals.push_back({chr_id, 0, b0 + 1, d0});   // iv2: 4,5 (circle)
  ci.g.intervals.push_back({chr_id, 0, d0 + 1, len});  // iv3: 6,7 (linear, tel 7)

  bool dec_cent = (Ui(0, 1) == 1);
  if (dec_cent) {
    int p1 = (int)(c1 * Ud(0.32, 0.40));
    int q1 = (int)(c1 * Ud(0.68, 0.76));
    ci.g.intervals.push_back({chr_id, 1, 1, p1});        // iv4: 8,9 (linear, tel 8)
    ci.g.intervals.push_back({chr_id, 1, p1 + 1, q1});   // iv5: 10,11 (inverted ext)
    ci.g.intervals.push_back({chr_id, 1, q1 + 1, len});  // iv6: 12,13 (cent, tel 13, dec)
    ci.joins.push_back({1, 3});   // iv0(inc)->iv1(dec)
    ci.joins.push_back({4, 5});   // iv2 circle
    ci.joins.push_back({12, 10}); // iv6(dec)->iv5(inc)
  } else {
    int a1 = c2 + (int)((len - c2) * Ud(0.24, 0.30));
    int b1 = a1 + (int)((len - c2) * Ud(0.24, 0.30));
    int d1 = b1 + (int)((len - c2) * Ud(0.20, 0.26));
    ci.g.intervals.push_back({chr_id, 1, 1, a1});        // iv4: 8,9
    ci.g.intervals.push_back({chr_id, 1, a1 + 1, b1});   // iv5: 10,11
    ci.g.intervals.push_back({chr_id, 1, b1 + 1, d1});   // iv6: 12,13 (circle 2)
    ci.g.intervals.push_back({chr_id, 1, d1 + 1, len});  // iv7: 14,15 (linear)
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
  // 1-2 sites per bridge in Circles panel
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

  simulate_observations(ci, rng);
  return ci;
}

// =========================================================================
// Panel 1: Translocation relay
// =========================================================================
inline CallInstance gen_translocation_relay(mt19937_64& rng, const PanelConfig& cfg) {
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
  ci.g.intervals.push_back({ch1, 0, 1, a10});       // iv0: 0,1
  ci.g.intervals.push_back({ch1, 0, a10 + 1, b10}); // iv1: 2,3
  ci.g.intervals.push_back({ch1, 0, b10 + 1, len1});// iv2: 4,5 (tel 5)

  int a11 = c1b + (int)((len1 - c1b) * Ud(0.30, 0.40));
  int m11 = a11 + (len1 - a11) / 2;
  ci.g.intervals.push_back({ch1, 1, 1, a11});       // iv3: 6,7
  ci.g.intervals.push_back({ch1, 1, a11 + 1, m11}); // iv4: 8,9 (circle 0)
  ci.g.intervals.push_back({ch1, 1, m11 + 1, len1});// iv5: 10,11 (tel 11)

  int a20 = c2b + (int)((len2 - c2b) * Ud(0.28, 0.36));
  int b20 = a20 + (int)((len2 - c2b) * Ud(0.28, 0.36));
  ci.g.intervals.push_back({ch2, 0, 1, a20});       // iv6: 12,13
  ci.g.intervals.push_back({ch2, 0, a20 + 1, b20}); // iv7: 14,15
  ci.g.intervals.push_back({ch2, 0, b20 + 1, len2});// iv8: 16,17 (tel 17)

  int a21 = c2b + (int)((len2 - c2b) * Ud(0.30, 0.40));
  int m21 = a21 + (len2 - a21) / 2;
  ci.g.intervals.push_back({ch2, 1, 1, a21});       // iv9: 18,19
  ci.g.intervals.push_back({ch2, 1, a21 + 1, m21}); // iv10: 20,21 (circle 1)
  ci.g.intervals.push_back({ch2, 1, m21 + 1, len2});// iv11: 22,23 (tel 23)

  // Translocation relay: bridge 0 (chr1 h0 -> chr2 h0), bridge 2 (chr2 h0 -> chr1 h0)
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

  // 3 cross-chromosome pools coupling translocated bridges + circle 0 + linears (circle 1 unpooled -> realistic circle ambiguity!)
  vector<array<int, 3>> ptrs;
  ptrs.push_back({bridges[0], linears[0], circles[0]});
  ptrs.push_back({bridges[0], bridges[2], linears[2]});
  ptrs.push_back({bridges[1], bridges[3], linears[1]});
  add_pools_with_structure(ci, geoms, ptrs, rng);

  simulate_observations(ci, rng);
  return ci;
}

// =========================================================================
// Panel 2: Homolog cancellation
// =========================================================================
inline CallInstance gen_homolog_cancel(mt19937_64& rng, const PanelConfig& cfg) {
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

  // 2 pools forming a cycle with homolog-canceling windows (circles[0] pooled, circles[1] unpooled -> rich cancellation!)
  vector<array<int, 3>> ptrs;
  ptrs.push_back({bridges[0], linears[0], circles[0]});
  ptrs.push_back({bridges[0], bridges[1], linears[1]});
  add_pools_with_structure(ci, geoms, ptrs, rng);

  simulate_observations(ci, rng);
  return ci;
}

// =========================================================================
// Panel 3: Circles
// =========================================================================
inline CallInstance gen_circles(mt19937_64& rng, const PanelConfig& cfg) {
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
  // 1-2 sites per bridge in Circles panel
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

  simulate_observations(ci, rng);
  return ci;
}

// =========================================================================
// Panel 4: Multiple chromosomes
// =========================================================================
inline CallInstance gen_multi_chrom(mt19937_64& rng, const PanelConfig& cfg) {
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
    if (c == 0) {
      ci.g.intervals.push_back({cids[c], 0, 1, a});
      ci.g.intervals.push_back({cids[c], 0, a + 1, b});
      ci.g.intervals.push_back({cids[c], 0, b + 1, len});
      ci.joins.push_back({2 * (iv_start + 1), 2 * (iv_start + 1) + 1});
      ci.g.intervals.push_back({cids[c], 1, 1, b});
      ci.g.intervals.push_back({cids[c], 1, b + 1, len});
    } else if (c == 1) {
      ci.g.intervals.push_back({cids[c], 0, 1, a});
      ci.g.intervals.push_back({cids[c], 0, a + 1, len});
      ci.g.intervals.push_back({cids[c], 1, 1, a});
      ci.g.intervals.push_back({cids[c], 1, a + 1, b});
      ci.g.intervals.push_back({cids[c], 1, b + 1, len});
      ci.joins.push_back({2 * (iv_start + 3), 2 * (iv_start + 3) + 1});
    } else {
      ci.g.intervals.push_back({cids[c], 0, 1, a});
      ci.g.intervals.push_back({cids[c], 0, a + 1, b});
      ci.g.intervals.push_back({cids[c], 0, b + 1, len});
      ci.joins.push_back({2 * (iv_start + 1), 2 * (iv_start + 1) + 1});
      ci.g.intervals.push_back({cids[c], 1, 1, a});
      ci.g.intervals.push_back({cids[c], 1, a + 1, len});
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

  // 4 cross-chromosome pools coupling all 3 chromosomes (circles[2] unpooled)
  vector<array<int, 3>> ptrs;
  ptrs.push_back({bridges[0], linears[2], circles[0]});
  ptrs.push_back({bridges[2], linears[4], circles[1]});
  ptrs.push_back({bridges[4], linears[0], bridges[0]});
  ptrs.push_back({bridges[1], bridges[3], linears[1]});
  add_pools_with_structure(ci, geoms, ptrs, rng);

  simulate_observations(ci, rng);
  return ci;
}

// =========================================================================
// Panel 5: Mixed
// =========================================================================
inline CallInstance gen_mixed(mt19937_64& rng, const PanelConfig& cfg) {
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
  ci.g.intervals.push_back({ch1, 0, 1, a1});       // iv0: 0,1
  ci.g.intervals.push_back({ch1, 0, a1 + 1, b1});  // iv1: 2,3 (circle 0)
  ci.g.intervals.push_back({ch1, 0, b1 + 1, len1});// iv2: 4,5
  ci.g.intervals.push_back({ch1, 1, 1, a1});       // iv3: 6,7
  ci.g.intervals.push_back({ch1, 1, a1 + 1, b1});  // iv4: 8,9
  ci.g.intervals.push_back({ch1, 1, b1 + 1, len1});// iv5: 10,11
  ci.g.intervals.push_back({ch2, 0, 1, a2});       // iv6: 12,13
  ci.g.intervals.push_back({ch2, 0, a2 + 1, b2});  // iv7: 14,15
  ci.g.intervals.push_back({ch2, 0, b2 + 1, len2});// iv8: 16,17
  ci.g.intervals.push_back({ch2, 1, 1, a2});       // iv9: 18,19
  ci.g.intervals.push_back({ch2, 1, a2 + 1, b2});  // iv10: 20,21 (circle 1)
  ci.g.intervals.push_back({ch2, 1, b2 + 1, len2});// iv11: 22,23

  ci.joins.push_back({1, 15}); // inverted translocation bridge chr1->chr2
  ci.joins.push_back({7, 9});  // inverted intra-chr bridge chr1
  ci.joins.push_back({2, 3});  // circle 0 on chr1
  ci.joins.push_back({20, 21});// circle 1 on chr2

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

  simulate_observations(ci, rng);
  return ci;
}

} // namespace r2
