#include "generators.hpp"
using namespace r2;

static Probabilities infer_map_H(const Genome& g, const Probabilities& exact, const ParsedGenome& pg) {
  int M = pg.M;
  double num = 0, den = 0;
  for (int m = 0; m < M; ++m) {
    double s1 = 0, s2 = 0, s3 = 0;
    for (int slot = 0; slot < 3; ++slot) {
      auto [pid, lpi] = pg.pool_paths[m][slot];
      const auto& pm = pg.pmodels[pid];
      int npr = pm.probes.size();
      for (int s = 0; s < pm.n_states; ++s) {
        auto c = pm.probe_c[s * npr + lpi];
        s1 += exact[pid][s] * c[0]; s2 += exact[pid][s] * c[1]; s3 += exact[pid][s] * c[2];
      }
    }
    double x = g.pools[m].slot[1] - g.pools[m].slot[0];
    double y = 2 * s1 - s2 - g.pools[m].slot[0];
    double z = s3 - g.pools[m].slot[1];
    num += x * (y - z);
    den += x * x;
  }
  double a = (den > 0) ? max(0.0, min(1.0, num / (2 * den))) : g.swap_prior;
  Genome g2 = g;
  g2.swap_prior = (a >= 0.5) ? (1.0 - 1e-15) : 1e-15;
  return infer_exact(g2);
}

static Probabilities infer_no_phase_switch(const Genome& g) {
  Genome g2 = g;
  g2.phase_switch = 1e-12;
  return infer_exact(g2);
}

static const double CEIL[7][5] = {
  {0.5002632, 0.0923321, 0.2532423, 0.1779754, 0.0023776}, // Pooled
  {0.5031826, 0.0898398, 0.2752348, 0.1721304, 0.0030236}, // Inversions
  {0.5701118, 0.1156783, 0.2728509, 0.1275391, 0.0033093}, // Translocation relay
  {0.4374870, 0.0630870, 0.2156857, 0.2711441, 0.0013540}, // Homolog cancellation
  {0.5408919, 0.0901553, 0.3195950, 0.1419491, 0.0033640}, // Circles
  {0.5079255, 0.1055429, 0.2544186, 0.1841193, 0.0017540}, // Multiple chromosomes
  {0.4718124, 0.0951938, 0.1967727, 0.1815851, 0.0016012}  // Mixed
};
static const char* NAMES[7] = {
  "Pooled", "Inversions", "Translocation relay", "Homolog cancellation",
  "Circles", "Multiple chromosomes", "Mixed"
};

int main() {
  const int N = 3000;
  // {st_b, sc_b, st_l, sc_l, st_c, sc_c, late_ratio, n_prefix_wins, flip_lo, flip_hi, psw_lo, psw_hi, swap_lo, swap_hi, q2_lo, q2_hi, q3_lo, q3_hi}
  PanelConfig cfgs[6] = {
    // 0: Inversions
    {0.29, 1.22, 0.80, 1.22, 0.50, 1.22, 0.50, 2, 0.30, 0.48, 0.25, 0.45, 0.30, 0.70, 35, 70, 30, 70},
    // 1: Translocation relay
    {0.40, 0.78, 0.75, 0.78, 0.27, 0.78, 0.50, 1, 0.24, 0.44, 0.18, 0.38, 0.30, 0.70, 35, 70, 30, 70},
    // 2: Homolog cancellation
    {0.17, 1.45, 0.65, 1.45, 0.24, 1.45, 0.48, 7, 0.35, 0.50, 0.28, 0.48, 0.30, 0.70, 35, 70, 30, 70},
    // 3: Circles
    {0.22, 1.08, 0.23, 1.08, 0.74, 1.08, 0.50, 7, 0.28, 0.48, 0.22, 0.42, 0.30, 0.70, 35, 70, 30, 70},
    // 4: Multiple chromosomes
    {0.19, 1.02, 0.58, 1.02, 0.49, 1.02, 0.48, 3, 0.28, 0.48, 0.22, 0.44, 0.30, 0.70, 35, 70, 30, 70},
    // 5: Mixed
    {0.24, 0.96, 0.60, 0.96, 0.27, 0.96, 0.48, 3, 0.28, 0.48, 0.22, 0.44, 0.30, 0.70, 35, 70, 30, 70},
  };

  PanelMetrics pm[6], pm_maph[6], pm_nopsw[6];
  for (int p = 0; p < 6; ++p) {
    mt19937_64 rng(30000 + p);
    auto t0 = chrono::steady_clock::now();
    for (int i = 0; i < N; ++i) {
      CallInstance ci;
      if (p == 0) ci = gen_inversions(rng, cfgs[p]);
      else if (p == 1) ci = gen_translocation_relay(rng, cfgs[p]);
      else if (p == 2) ci = gen_homolog_cancel(rng, cfgs[p]);
      else if (p == 3) ci = gen_circles(rng, cfgs[p]);
      else if (p == 4) ci = gen_multi_chrom(rng, cfgs[p]);
      else ci = gen_mixed(rng, cfgs[p]);
      auto pg = parse_genome(ci.g);
      auto pred = infer_exact(ci.g);
      pm[p].add(ci.g, pg, ci.truth, pred);
      pm_maph[p].add(ci.g, pg, ci.truth, infer_map_H(ci.g, pred, pg));
      pm_nopsw[p].add(ci.g, pg, ci.truth, infer_no_phase_switch(ci.g));
    }
    pm[p].finalize(); pm_maph[p].finalize(); pm_nopsw[p].finalize();
    double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    cout << "Panel " << p << " (" << NAMES[p + 1] << ") 3-solver dt=" << fixed << setprecision(2) << dt
         << "s (oracle 9k est=" << dt * 2.0 << "s)\n";
  }

  auto print_table = [&](const char* title, PanelMetrics arr[6]) {
    PanelMetrics pooled;
    for (int p = 0; p < 6; ++p) {
      pooled.bridge += arr[p].bridge / 6.0; pooled.linear += arr[p].linear / 6.0;
      pooled.circle += arr[p].circle / 6.0; pooled.phase += arr[p].phase / 6.0;
      pooled.dosage += arr[p].dosage / 6.0; pooled.cons_fail += arr[p].cons_fail;
    }
    cout << "\n=== " << title << " (cons_fail=" << pooled.cons_fail << ") ===\n";
    cout << "Scope                | Bridge (hr%)     | Linear (hr%)     | Circle (hr%)     | Phase (hr%)      | Dosage (hr%)\n";
    auto show = [&](int idx, const PanelMetrics& m) {
      double vals[5] = {m.bridge, m.linear, m.circle, m.phase, m.dosage};
      cout << left << setw(21) << NAMES[idx];
      for (int k = 0; k < 5; ++k) {
        double hr = 100.0 * (CEIL[idx][k] - vals[k]) / CEIL[idx][k];
        cout << "| " << fixed << setprecision(5) << vals[k] << " (" << showpos << setprecision(1) << setw(5) << hr << noshowpos << "%) ";
      }
      cout << "\n";
    };
    show(0, pooled);
    for (int p = 0; p < 6; ++p) show(p + 1, arr[p]);
  };

  print_table("EXACT ORACLE", pm);
  print_table("MAP-H (CONSERVATION-PASSING)", pm_maph);
  print_table("NO-PHASE-SWITCH (CONSERVATION-PASSING)", pm_nopsw);
  return 0;
}
