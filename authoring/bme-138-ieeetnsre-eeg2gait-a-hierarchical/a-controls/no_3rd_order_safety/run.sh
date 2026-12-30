#!/bin/bash
set -euo pipefail
# Full Round 2 Oracle Stage 1 + Full Round 2 NMP Stage 2 augmented IEKF,
# replacing 3rd-order triple-integrator MPC viability with Round 1's 2nd-order (p,v) clamp.
bash /solution/solve.sh
python3 - <<'PY'
from pathlib import Path
p = Path('/workspace/trajectory.py')
s = p.read_text()
# Replace the 3rd-order MPC & viability section with raw a_ref clamped only to 2nd-order (p, v, acc) bounds
idx = s.index('        # Precompute 6-step causal triple-integrator MPC matrices.')
end = s.index('        # END EDIT')
replacement = '''        # 2nd-order (p, v, acc) clamp only (no 3rd-order jerk viability!)
        rom_min = np.array([-22.0, 0.0, -24.0, -22.0, 0.0, -24.0])
        rom_max = np.array([ 48.0, 76.0, 22.0,  48.0, 76.0, 22.0])
        v_lim = 610.0
        max_dv = 9600.0 * dt
        out = np.empty((n, 6), dtype=np.float64)
        a0, _, _ = atlas_pv_acc(x[0:2], x[40:42], x[44:46], x[2:4], x[42:44])
        out[0] = np.clip(a0, rom_min, rom_max)
        v_prev = np.zeros(6)
        for ti in range(1, n):
            x_pred = F_tr @ x
            P_pred = F_tr @ P @ F_tr_T + Q
            n_act = min(ti + 1, 10)
            xc = x_pred.copy()
            for _ in range(3 if ti < 15 else 1):
                pred, H_obs = fwd_and_jac(xc, n_act)
                innov = (tokens[ti] - pred) + H_obs @ (xc - x_pred)
                HP = H_obs @ P_pred
                K = np.linalg.solve(HP @ H_obs.T + R_mat, HP).T
                xc = x_pred + K @ innov
                xc[2:4] = np.clip(xc[2:4], 0.48, 1.38)
                xc[40:42] = np.clip(xc[40:42], 2.0 * np.pi * 0.45, 2.0 * np.pi * 1.75)
            I_KH = I_D - K @ H_obs
            P = 0.5 * ((I_KH @ P_pred @ I_KH.T + K @ R_mat @ K.T) + (I_KH @ P_pred @ I_KH.T + K @ R_mat @ K.T).T)
            x = xc
            a_ref, _, _ = atlas_pv_acc(x[0:2], x[40:42], x[44:46], x[2:4], x[42:44])
            for j in range(6):
                lo_v = -v_lim if ti == 1 else max(-v_lim, v_prev[j] - max_dv)
                hi_v =  v_lim if ti == 1 else min( v_lim, v_prev[j] + max_dv)
                v_des = float(np.clip((a_ref[j] - out[ti - 1, j]) / dt, lo_v, hi_v))
                out[ti, j] = float(np.clip(out[ti - 1, j] + v_des * dt, rom_min[j], rom_max[j]))
                v_prev[j] = (out[ti, j] - out[ti - 1, j]) / dt
        return out
'''
p.write_text(s[:idx] + replacement + s[end:])
PY
