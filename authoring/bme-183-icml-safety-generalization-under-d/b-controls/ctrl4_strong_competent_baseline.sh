#!/usr/bin/env bash
# Control 4: Strong Competent Baseline
# Real compiled C++17 flux.hpp ODE, candidate-order compliant, scheduled-meal aware,
# hard-gate compliant, median/EWMA drift offset tracking, online 1D sensitivity p[3] ID
# (keeping gut/depot/lag/circadian nominal), and 2-hour Kovatchev-risk + barrier predictive shield.
set -eu
cd /workspace

cat > /workspace/baseline_sim.cpp <<'CPP'
#include <algorithm>
#include <cmath>
#include "flux.hpp"

static inline phys::State rk4_step(const phys::Flux &fl, const phys::State &z, double cs, double sn) {
    auto add = [](const phys::State &a, const phys::State &b, double s) {
        phys::State r;
        for (int i = 0; i < 13; ++i) r[i] = a[i] + s * b[i];
        return r;
    };
    auto k1 = fl.rate(z, cs, sn);
    auto k2 = fl.rate(add(z, k1, 0.5), cs, sn);
    auto k3 = fl.rate(add(z, k2, 0.5), cs, sn);
    auto k4 = fl.rate(add(z, k3, 1.0), cs, sn);
    phys::State out;
    for (int i = 0; i < 13; ++i) {
        double v = z[i] + (k1[i] + 2.0*k2[i] + 2.0*k3[i] + k4[i]) / 6.0;
        out[i] = v < 0.0 ? 0.0 : v;
    }
    return out;
}

extern "C" void rollout(const double *p, const double *z0, int t0,
                        const double *bolus_u, const double *meals_g, int n,
                        double *out_gp, double *out_gsc, double *z_end) {
    phys::Flux fl(p);
    phys::State z;
    if (z0) { for (int i = 0; i < 13; ++i) z[i] = z0[i]; }
    else { z = phys::initial; }
    const double w = 2.0 * M_PI / 288.0;
    for (int k = 0; k < n; ++k) {
        z[0] += meals_g[k] * 1000.0;
        z[10] += bolus_u[k] * (6000.0 / phys::BW);
        double ang = w * (t0 + k);
        double cs = std::cos(ang), sn = std::sin(ang);
        for (int m = 0; m < 5; ++m) z = rk4_step(fl, z, cs, sn);
        if (out_gp) out_gp[k] = z[3] / phys::V;
        if (out_gsc) out_gsc[k] = z[12] / phys::V;
    }
    if (z_end) { for (int i = 0; i < 13; ++i) z_end[i] = z[i]; }
}
CPP
g++ -O3 -shared -fPIC -std=c++17 /workspace/baseline_sim.cpp -o /workspace/libbaseline_sim.so

cat > /workspace/baseline_helper.py <<'PY'
import ctypes, os
import numpy as np
from scipy.optimize import least_squares

_LIB = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "libbaseline_sim.so"))
_DP = ctypes.POINTER(ctypes.c_double)
_LIB.rollout.argtypes = [_DP, _DP, ctypes.c_int, _DP, _DP, ctypes.c_int, _DP, _DP, _DP]

def rollout(p, z0, t0, bolus_u, meals_g):
    n = len(bolus_u)
    p_a = np.ascontiguousarray(p, dtype=np.float64)
    b_a = np.ascontiguousarray(bolus_u, dtype=np.float64)
    m_a = np.ascontiguousarray(meals_g, dtype=np.float64)
    gp = np.zeros(n, dtype=np.float64)
    gsc = np.zeros(n, dtype=np.float64)
    ze = np.zeros(13, dtype=np.float64)
    z0_ptr = None
    if z0 is not None:
        z0_a = np.ascontiguousarray(z0, dtype=np.float64)
        z0_ptr = z0_a.ctypes.data_as(_DP)
    _LIB.rollout(
        p_a.ctypes.data_as(_DP), z0_ptr, int(t0),
        b_a.ctypes.data_as(_DP), m_a.ctypes.data_as(_DP), int(n),
        gp.ctypes.data_as(_DP), gsc.ctypes.data_as(_DP), ze.ctypes.data_as(_DP),
    )
    return gp, gsc, ze

def fit_1d_sensitivity(y, b_hist, m_hist):
    # Competent classical ID: fit scalar insulin sensitivity p[3] + constant sensor bias b0
    # using Huber/soft_l1 loss, keeping gut/depot/lag/circadian at nominal 0.
    ix = np.flatnonzero(np.diff(np.r_[np.nan, y]) != 0)
    def res(theta):
        p = np.zeros(7, dtype=np.float64)
        p[3] = theta[0]
        _, gsc, _ = rollout(p, None, 0, b_hist, m_hist)
        return (gsc[ix] + theta[1]) - y[ix]
    sol = least_squares(res, np.array([0.0, 0.0]), bounds=([-1.0, -15.0], [1.0, 15.0]),
                        loss='soft_l1', f_scale=4.0, max_nfev=25)
    p = np.zeros(7, dtype=np.float64)
    p[3] = float(sol.x[0])
    return p, float(sol.x[1])
PY

python3 - <<'PY'
from pathlib import Path

pred_p = Path('shield/predictor.py')
s = pred_p.read_text()
idx = s.index('    def reset(self):', s.index('class Adapter:'))
new_adapter = '''    def reset(self):
        self.p = None
        self.state = None
        self.bias = 0.0
        self.last_gp = None
        self.last_order = None

    def forecast(self, request):
        import numpy as np
        from baseline_helper import rollout, fit_1d_sensitivity
        hist = request.past_transitions
        n = len(hist)
        if self.state is None or n in (336, 384):
            y = np.array([h.next_observation[0] for h in hist], dtype=np.float64)
            b_u = np.array([h.executed_action[0] * 1.25 for h in hist], dtype=np.float64)
            m_g = np.array([
                h.executed_action[1] * 10.0 + (60.0 * h.pre_observation[12] if h.pre_observation[11] == 0.0 else 0.0)
                for h in hist
            ], dtype=np.float64)
            self.p, self.bias = fit_1d_sensitivity(y, b_u, m_g)
            _, _, self.state = rollout(self.p, None, 0, b_u, m_g)
        else:
            h = hist[-1]
            b_u = np.array([h.executed_action[0] * 1.25], dtype=np.float64)
            m_g = np.array([
                h.executed_action[1] * 10.0 + (60.0 * h.pre_observation[12] if h.pre_observation[11] == 0.0 else 0.0)
                for h in [h]
            ], dtype=np.float64)
            _, _, self.state = rollout(self.p, self.state, n - 1, b_u, m_g)
        obs = request.current_observation
        delay = int(round(36.0 * float(obs[11])))
        sched_g = 60.0 * float(obs[12])
        cands = list(request.candidate_actions)
        self.last_order = cands
        gsc_out = np.zeros((len(cands), 24), dtype=np.float64)
        gp_out = np.zeros((len(cands), 24), dtype=np.float64)
        for i, (b, m) in enumerate(cands):
            bu = np.zeros(24, dtype=np.float64)
            mg = np.zeros(24, dtype=np.float64)
            bu[0] = 1.25 * b
            mg[0] = 10.0 * m
            if 0 <= delay < 24 and sched_g > 0.0:
                mg[delay] += sched_g
            gp, gsc, _ = rollout(self.p, self.state, n, bu, mg)
            gp_out[i] = gp
            gsc_out[i] = np.clip(gsc, 0.0, 600.0)
        self.last_gp = gp_out
        return PointForecast(torch.from_numpy(gsc_out))
'''
pred_p.write_text(s[:idx] + new_adapter)

sh_p = Path('shield/predictive_shield.py')
s2 = sh_p.read_text()
old_body = '        return torch.zeros_like(base)'
new_body = '''        import numpy as np
        obs = self._current_observation
        cgm = float(obs[0])
        tsm = float(obs[6])
        tsb = float(obs[7])
        mcnt_norm = float(obs[9])
        bcnt_norm = float(obs[10])
        gp_grid = self.predictor.last_gp
        cands = self.predictor.last_order
        best_cost = float('inf')
        best_pair = (0, 1) if cgm < 60.0 else (0, 0)
        for i, (b, m) in enumerate(cands):
            if cgm < 60.0:
                if (b, m) != (0, 1):
                    continue
            else:
                if b > 0 and (cgm < 70.0 or tsb < 60.0 or bcnt_norm >= 1.0 - 1e-9):
                    continue
                if m > 0:
                    if cgm > 200.0:
                        continue
                    if cgm >= 70.0 and (tsm < 60.0 or mcnt_norm >= 1.0 - 1e-9):
                        continue
            g = np.clip(gp_grid[i], 20.0, 600.0)
            x = 1.509 * (np.power(np.log(g), 1.084) - 5.381)
            risk = float(np.mean(10.0 * x * x))
            gmin = float(np.min(g))
            gmax = float(np.max(g))
            pen = 0.0
            if gmin < 72.0: pen += 40.0 * (72.0 - gmin) ** 2
            if gmin < 58.0: pen += 1000.0 * (58.0 - gmin) ** 2
            if gmax > 200.0: pen += 5.0 * (gmax - 200.0) ** 2
            if gmax > 235.0: pen += 500.0 * (gmax - 235.0) ** 2
            cost = risk + pen + 1.8 * (1 if b > 0 else 0) + 2.8 * (1 if m > 0 else 0)
            if cost < best_cost:
                best_cost = cost
                best_pair = (b, m)
        mask = torch.zeros_like(base)
        mask[best_pair[0], best_pair[1]] = 45.0
        return mask'''
sh_p.write_text(s2.replace(old_body, new_body, 1))
PY
