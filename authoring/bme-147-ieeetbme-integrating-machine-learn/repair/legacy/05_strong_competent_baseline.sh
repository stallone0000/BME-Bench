#!/usr/bin/env bash
set -euo pipefail
# Control 5: Strong Competent Classical Hybrid Baseline (gpt-6.2-sol medium caliber!)
# - Fixes FootPositionOptimizer bugs (4-marker loop, non-detached offset, contact broadcast)
#   using standard min-percentile floor offset (no pelvis-relative drift-invariant contact detection,
#   no anatomical model floor height anchoring)
# - Fixes COP_Predictor unit bug (meters) and runs pretrained MLP_AR (cop_mlp_ar.pt) cleanly,
#   using raw ML COP_z (no oblique heading rotation, no treadmill Galilean belt transform, no foot-corridor COP_z grounding)
# - Runs full scaled 23-DOF CasADi+IPOPT hybrid tracking OCP with passive limit torques, passive MTP,
#   pelvis residual penalties, L2 low-pass ML GRF + ML COP tracking, and exact OSQP Stage-4 static muscle opt
#   (no foot-clearance swing gating, no Hampel outlier rejection, no whole-body Newtonian vertical impulse calibration!)
WS="${WORKSPACE_DIR:-/workspace}"
SOL_DIR="${SOL_DIR:-/sol_ro}"

# Start from clean repaired infrastructure, then replace each component with the competent classical baseline
WORKSPACE_DIR="${WS}" bash "${SOL_DIR}/solve.sh" >/dev/null

# 1. Standard FootPositionOptimizer (fixes upstream code bugs, uses standard global Y contact mask & floor=0.05)
cat <<'PY' > "${WS}/gait_dynamics/foot_contact_optimizer.py"
"""Standard bug-fixed foot-floor contact optimizer (without drift-invariant relative masking or model floor heights)."""
from __future__ import annotations
from typing import Dict, List, Optional
import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt
from gait_dynamics.gait_events import process_gait_data
from gait_dynamics.trc_io import write_trc_file

def select_foot_marker_names(marker_names: List[str]) -> List[str]:
    priority_map = {
        "L_toe": ["L_toe_study_offsetRemoved", "L_toe_study", "L_toe", "l_toe"],
        "L_calc": ["L_calc_study_offsetRemoved", "L_calc_study", "L_calc", "l_calc"],
        "r_toe": ["r_toe_study_offsetRemoved", "r_toe_study", "r_toe"],
        "r_calc": ["r_calc_study_offsetRemoved", "r_calc_study", "r_calc"],
    }
    return [next(n for n in cands if n in marker_names) for cands in priority_map.values()]

def create_foot_marker_matrix(foot_marker_names: List[str], marker_names: List[str], marker_positions: np.ndarray) -> np.ndarray:
    n_samples = marker_positions.shape[0]
    mat = np.zeros((1, 4, 3, n_samples), dtype=np.float64)
    for i, fm in enumerate(foot_marker_names):
        m_idx = marker_names.index(fm)
        mat[0, i, 0, :] = marker_positions[:, m_idx * 3]
        mat[0, i, 1, :] = marker_positions[:, m_idx * 3 + 1]
        mat[0, i, 2, :] = marker_positions[:, m_idx * 3 + 2]
    return mat

def make_contact_mask(coordinates: np.ndarray, mask_l: np.ndarray, mask_r: np.ndarray, toe_threshold: float, heel_threshold: float) -> np.ndarray:
    T = coordinates.shape[0]
    mask_out = np.zeros((T, 4), dtype=np.float64)
    for col, lm, thr in ((0, mask_l, toe_threshold), (1, mask_l, heel_threshold), (2, mask_r, toe_threshold), (3, mask_r, heel_threshold)):
        lm = np.asarray(lm, dtype=bool)
        if np.any(lm):
            y_min = float(np.nanpercentile(coordinates[lm, col], 10))
            mask_out[:, col] = ((coordinates[:, col] <= y_min + thr) & lm).astype(np.float64)
    return mask_out

class FootPositionOptimizer:
    def __init__(self, marker_positions, frame_rate, marker_names, foot_marker_names, contact, feet_original, device="cpu", weights=None):
        self.n_frames = marker_positions.shape[0]
        self.frame_rate = float(frame_rate)
        self.contact = contact.to(dtype=torch.float32, device=device)
        self.feet_original = feet_original.to(dtype=torch.float32, device=device)
        self.device = device
        self.weights = weights or {"contact_velocity": 10.0, "contact_position": 40.0, "offset_deriv": 10.0}
        self.contact_mask = self.contact > 0.5
        padded = torch.cat([torch.zeros(1, 4, dtype=torch.bool), self.contact_mask, torch.zeros(1, 4, dtype=torch.bool)])
        self.contact_starts = (~padded[:-1]) & padded[1:]
        self.contact_ends = padded[:-1] & (~padded[1:])
        self.offset_y = torch.zeros((1, self.n_frames, 1), dtype=torch.float32, requires_grad=True)
        self.design_vars = [self.offset_y]

    def add_offset(self):
        off3 = torch.zeros((1, self.n_frames, 1, 3), dtype=torch.float32)
        off3[:, :, :, 1] = self.offset_y
        self.feet = self.feet_original + off3

    def objective_function(self):
        # Standard contact velocity + position variance + smoothness (no absolute floor plane anchor!)
        y_feet = self.feet[:, :, :, 1]
        dt = 1.0 / self.frame_rate
        vy = torch.diff(y_feet, dim=1) / dt
        vy = torch.cat([vy[:, 0:1, :], vy], dim=1)
        cm = self.contact_mask.to(torch.float32).unsqueeze(0)
        l_vel = ((cm * vy) ** 2).sum() / torch.clamp(cm.sum(), min=1.0)
        l_pos = torch.tensor(0.0)
        for n in range(4):
            for s, e in zip(torch.where(self.contact_starts[:, n])[0], torch.where(self.contact_ends[:, n])[0]):
                if int(e) > int(s) + 1:
                    seg = y_feet[0, int(s):int(e), n]
                    l_pos = l_pos + torch.mean((seg - seg.mean()) ** 2)
        oy = self.offset_y[0, :, 0]
        l_der = torch.mean((torch.diff(oy) / dt) ** 2)
        return self.weights["contact_velocity"] * l_vel + self.weights["contact_position"] * l_pos + self.weights["offset_deriv"] * l_der

    def optimize(self):
        opt = torch.optim.LBFGS(self.design_vars, lr=1.0, max_iter=20, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            self.add_offset()
            self.loss = self.objective_function()
            self.loss.backward()
            return self.loss
        for _ in range(15):
            opt.step(closure)
        off3 = torch.zeros((1, self.n_frames, 1, 3), dtype=torch.float32)
        off3[:, :, :, 1] = self.offset_y.detach()
        return {"offset": off3}

def refine_foot_kinematics_trc(trc_path: str, output_trc_path: Optional[str] = None, lowpass_cutoff_frequency: float = 6.0,
                               toe_threshold: float = 0.025, heel_threshold: float = 0.025, side: str = "l", weights=None, model=None) -> Dict:
    torch.set_num_threads(1)
    mask_ips, mask_cont, gait_events, marker_dict, times = process_gait_data(trc_path, leg=side, lowpass_cutoff_frequency=lowpass_cutoff_frequency)
    mask_l = mask_ips if side.lower() == "l" else mask_cont
    mask_r = mask_cont if side.lower() == "l" else mask_ips
    marker_names = marker_dict["marker_names"]
    marker_xyz = np.hstack([marker_dict["markers"][m] for m in marker_names])
    foot_names = select_foot_marker_names(marker_names)
    foot_mat = create_foot_marker_matrix(foot_names, marker_names, marker_xyz)
    cm = make_contact_mask(foot_mat[0, :, 1, :].T, mask_l, mask_r, toe_threshold, heel_threshold)
    dt = float(np.median(np.diff(times)))
    fpo = FootPositionOptimizer(marker_xyz, 1.0 / dt, marker_names, foot_names, torch.tensor(cm, dtype=torch.float32),
                                torch.tensor(foot_mat, dtype=torch.float32).permute(0, 3, 1, 2), weights=weights)
    out = fpo.optimize()
    offset_y = out["offset"].detach().cpu().numpy().reshape(-1, 3)[:, 1]
    # Apply only simple mean offset shift to put lowest foot marker near ~0.045m (misses non-stationary wave drift & exact floor!)
    min_y = float(np.percentile(foot_mat[0, :, 1, :], 5))
    offset_y = offset_y + (0.045 - min_y)
    updated_xyz = marker_xyz.copy()
    updated_xyz[:, 1::3] += offset_y[:, None]
    if output_trc_path is not None:
        write_trc_file(times, updated_xyz, marker_names, output_trc_path, units="m")
    return {
        "time": times, "offset_y": offset_y, "marker_names": marker_names,
        "markers": {m: updated_xyz[:, 3*i:3*i+3] for i, m in enumerate(marker_names)},
        "gait_events": gait_events, "mask_ips": mask_ips, "mask_cont": mask_cont,
        "mask_l": mask_l, "mask_r": mask_r, "heading_deg": float(gait_events.get("heading_deg", 0.0)),
    }
PY

# 2. Standard unit-fixed COP_Predictor (runs MLP_AR in world X directly without heading alignment, treadmill Galilean shift, or COP_z foot-corridor grounding)
cat <<'PY' > "${WS}/gait_dynamics/cop_predictor.py"
"""Standard unit-fixed autoregressive neural COP predictor (without oblique heading, treadmill shift, or COP_z grounding)."""
from __future__ import annotations
from typing import Dict, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.interpolate import PchipInterpolator, interp1d
from gait_dynamics.mot_io import load_grf_mot, write_grf_mot
from gait_dynamics.multibody_rnea import default_cop_model_path
from gait_dynamics.trc_io import trc_2_dict

def movmean(x: np.ndarray, window: int) -> np.ndarray:
    return pd.Series(x).rolling(window=window, min_periods=1, center=True).mean().to_numpy()

class MLP_AR(nn.Module):
    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

def safe_interp1(x, y, xi):
    x, xi = np.asarray(x, float).ravel(), np.asarray(xi, float).ravel()
    y = np.asarray(y, float)
    if y.ndim == 1:
        return interp1d(x, y, kind="linear", fill_value="extrapolate", bounds_error=False)(xi)
    return np.column_stack([interp1d(x, y[:, j], kind="linear", fill_value="extrapolate", bounds_error=False)(xi) for j in range(y.shape[1])])

def mlp_ar_rollout_sequence(model: MLP_AR, X_std_step: np.ndarray, ar_window: int, seed_value: float) -> np.ndarray:
    model.eval()
    N = X_std_step.shape[0]
    yhat = np.zeros(N, dtype=np.float32)
    hist = np.full(ar_window, float(seed_value), dtype=np.float32)
    with torch.no_grad():
        for i in range(N):
            x_full = np.concatenate([X_std_step[i].astype(np.float32), hist], axis=0)
            y_i = model(torch.from_numpy(x_full[None, :])).cpu().numpy()[0].item()
            yhat[i] = y_i
            hist = np.roll(hist, -1); hist[-1] = y_i
    return yhat

def interpolate_cop_with_holdout(cop_array):
    cop = np.array(cop_array, float)
    valid = np.isfinite(cop)
    if not np.any(valid): return np.zeros_like(cop)
    idx = np.arange(len(cop)); vi = idx[valid]; vv = cop[valid]
    out = np.interp(idx, vi, vv); out[:vi[0]] = vv[0]; out[vi[-1]+1:] = vv[-1]
    return out

def load_cop_model(artifact_path: Optional[str] = None):
    ckpt = torch.load(artifact_path or default_cop_model_path(), map_location="cpu", weights_only=True)
    mu_X = np.asarray(ckpt["mu_X"], float); std_X = np.asarray(ckpt["std_X"], float)
    model = MLP_AR(mu_X.size + int(ckpt["AR_WINDOW"]), int(ckpt["MLP_HIDDEN"]))
    model.load_state_dict(ckpt["state_dict"]); model.eval()
    return model, mu_X, std_X, int(ckpt["AR_WINDOW"]), np.asarray(ckpt["HEEL_X_AVG"], float), np.asarray(ckpt["HEEL_Y_AVG"], float)

def predict_cop_for_trial(grf_path, trc_path, artifact_path=None, output_grf_path=None, grf_threshold_N=20.0, refined_kinematics=None, treadmill_speed_mps=0.0):
    torch.set_num_threads(1)
    model, mu_X, std_X, AR_WINDOW, HEEL_X_AVG, HEEL_Y_AVG = load_cop_model(artifact_path)
    G = load_grf_mot(grf_path); t_GRF = G["time"].ravel(); Nt = t_GRF.size
    Fy_R = np.asarray(G["R_ground_force_vy"], float); Fy_L = np.asarray(G["L_ground_force_vy"], float)
    if refined_kinematics is not None:
        t_trc, mks = refined_kinematics["time"], refined_kinematics["markers"]
    else:
        md = trc_2_dict(trc_path, to_meters=True); t_trc, mks = md["time"], md["markers"]
    maskR = Fy_R > grf_threshold_N; maskL = Fy_L > grf_threshold_N

    def _sp(mask):
        sp = np.full(Nt, np.nan)
        d = np.diff(np.r_[False, mask, False].astype(int))
        for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1):
            sp[s:e+1] = np.linspace(0.0, 100.0, e - s + 1) if e > s else 0.0
        return sp

    def _roll(mask, Fy, heel, toe):
        sp_all = _sp(mask)
        w = np.argwhere(np.diff(np.r_[False, mask, False]) != 0).reshape(-1, 2)
        if w.size: w[:, 1] -= 1
        out_x = np.full(Nt, np.nan)
        ref_s = np.linspace(0.0, 1.0, len(HEEL_X_AVG))
        f_hx = interp1d(ref_s, HEEL_X_AVG, fill_value="extrapolate", bounds_error=False)
        f_hy = interp1d(ref_s, HEEL_Y_AVG, fill_value="extrapolate", bounds_error=False)
        for i1, i2 in w:
            tt = t_GRF[i1:i2+1]
            if tt.size < 3: continue
            sp = sp_all[i1:i2+1] / 100.0; N = tt.size
            hi = safe_interp1(t_trc, heel, tt); ti = safe_interp1(t_trc, toe, tt)
            sx = float(np.nanmean(hi[:, 0] - f_hx(sp))); sy = float(np.nanmean(hi[:, 1] - f_hy(sp)))
            hf = hi.copy(); tf = ti.copy(); hf[:, 0] -= sx; hf[:, 1] -= sy; tf[:, 0] -= sx; tf[:, 1] -= sy
            v = tf - hf; theta = np.degrees(np.arctan2(v[:, 1], np.abs(v[:, 0]) + 1e-4))
            hs, ts = hf[:, 0], tf[:, 0]; ms = 0.5 * (hs + ts)
            fl = np.full(N, float(np.nanmean(ts - hs)))
            fyw = Fy[i1:i2+1]; fyn = fyw / max(float(np.max(np.abs(fyw))), 1e-6)
            X = np.column_stack([sp, fyn, np.r_[0.0, np.diff(fyn)], fl, ms, hs, ts,
                                 np.r_[0.0, np.diff(hs)], np.r_[0.0, np.diff(ts)], np.r_[0.0, np.diff(ms)], theta])
            X[~np.isfinite(X)] = 0.0
            yhat = mlp_ar_rollout_sequence(model, (X - mu_X.ravel()) / std_X.ravel(), AR_WINDOW, float(hs[0]))
            out_x[i1:i2+1] = movmean(PchipInterpolator(sp + 1e-12*np.arange(N), yhat)(sp) + sx, 5)
        return interpolate_cop_with_holdout(out_x)

    cop_r_x = _roll(maskR, Fy_R, mks["r_calc"], mks["r_toe"])
    cop_l_x = _roll(maskL, Fy_L, mks["L_calc"], mks["L_toe"])
    cop_r_w = np.vstack([cop_r_x, np.zeros(Nt), np.asarray(G["R_ground_force_pz"], float)])
    cop_l_w = np.vstack([cop_l_x, np.zeros(Nt), np.asarray(G["L_ground_force_pz"], float)])
    cop_r_w[:, ~maskR] = 0.0; cop_l_w[:, ~maskL] = 0.0
    return {
        "time": t_GRF, "cop_r_x": cop_r_x, "cop_l_x": cop_l_x,
        "cop_r_z": cop_r_w[2], "cop_l_z": cop_l_w[2],
        "cop_r_world": cop_r_w, "cop_l_world": cop_l_w,
        "mask_r": maskR, "mask_l": maskL, "heading_deg": 0.0,
    }
PY

# 3. Standard L2 Hybrid Tracker (uses raw low-pass filtered ML GRF & COP without clearance gating,
#    Hampel spike rejection, Newtonian vertical impulse calibration, or pseudo-Huber robustness)
python3 - "${WS}/gait_dynamics/direct_collocation/hybrid_tracker.py" <<'PY'
import sys
p = sys.argv[1]
txt = open(p).read()
# Replace _precondition_ml_grf with standard 8 Hz low-pass filter on raw ML GRFs (typical competent baseline)
old_start = txt.index("def _precondition_ml_grf(")
old_end = txt.index("def run_hybrid_tracking(")
simple_pre = '''def _precondition_ml_grf(model, grf_df, q_ref, qd_ref, qdd_ref, t_grid, refined_kinematics):
    t_src = grf_df["time"].to_numpy(dtype=float)
    out = {}
    for side in ("r", "l"):
        g = np.vstack([grf_df[f"grf_{side}_{c}"].to_numpy() for c in "xyz"])
        g_filt = filterNumpyArray(g.T, t_src, cutoff_frequency=8.0, order=4).T
        g_filt[1] = np.maximum(0.0, g_filt[1])
        out[side] = np.vstack([np.interp(t_grid, t_src, g_filt[c]) for c in range(3)])
    return out


'''
txt = txt[:old_start] + simple_pre + txt[old_end:]
# Replace pseudo-Huber with standard L2 squared GRF loss
txt = txt.replace(
    "def _pseudo_huber(mat, delta=0.35):\n            return (2.0 * delta) * ca.sum1(ca.sum2(ca.sqrt(mat**2 + delta**2) - delta))",
    "def _pseudo_huber(mat, delta=0.35):\n            return ca.sumsqr(mat)",
)
open(p, "w").write(txt)
PY

echo "Control 05 (strong_competent_baseline) installed."
