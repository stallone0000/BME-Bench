#!/usr/bin/env bash
# Reproduce the independent classical comparator without any oracle dependency.
set -euo pipefail
cd "${WORKSPACE_DIR:-/workspace}/gait_dynamics"
cat > gait_events.py <<'PY'
"""Control 4 gait_events with full marker-suffix support."""
from __future__ import annotations
import copy
from typing import Dict, Tuple
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
from scipy.spatial.transform import Rotation
from gait_dynamics.trc_io import trc_2_dict

def lowPassFilter(time, data, lowpass_cutoff_frequency, order=4):
    time = np.asarray(time, float).ravel(); data = np.asarray(data, float)
    if lowpass_cutoff_frequency <= 0 or time.size < 12:
        return data.copy()
    fs = 1.0 / float(np.median(np.diff(time)))
    wn = min(max(float(lowpass_cutoff_frequency) / (0.5 * fs), 1e-4), 0.99)
    b, a = butter(max(1, int(order // 2)), wn, btype="low")
    padlen = min(3 * (max(len(b), len(a)) - 1), data.shape[0] - 1)
    return filtfilt(b, a, data, axis=0, padtype="odd", padlen=padlen) if padlen >= 1 else data.copy()

def _pick(markers, cands):
    for c in cands:
        if c in markers:
            return markers[c]
    raise KeyError(f"None of {cands} found")

def estimate_heading_angle_deg(marker_dict: Dict) -> float:
    m = marker_dict["markers"]
    rp = _pick(m, ["r.PSIS", "r.PSIS_study", "r.PSIS_study_offsetRemoved"])
    lp = _pick(m, ["L.PSIS", "L.PSIS_study", "L.PSIS_study_offsetRemoved"])
    ra = _pick(m, ["r.ASIS", "r.ASIS_study", "r.ASIS_study_offsetRemoved"])
    la = _pick(m, ["L.ASIS", "L.ASIS_study", "L.ASIS_study_offsetRemoved"])
    h = 0.5 * (ra + la) - 0.5 * (rp + lp)
    psi = np.unwrap(np.arctan2(-h[:, 2], h[:, 0]))
    n = len(marker_dict["time"])
    return float(np.degrees(np.mean(psi[int(0.2*n):max(int(0.8*n), int(0.2*n)+1)])))

def process_gait_data(trc_path: str, leg: str = "l", lowpass_cutoff_frequency: float = 6.0):
    md = trc_2_dict(trc_path, to_meters=True)
    t = md["time"]; m = {k: lowPassFilter(t, v, lowpass_cutoff_frequency) for k, v in md["markers"].items()}
    rc = _pick(m, ["r_calc_study_offsetRemoved", "r_calc_study", "r_calc"])
    lc = _pick(m, ["L_calc_study_offsetRemoved", "L_calc_study", "L_calc"])
    # Classical non-drift-invariant height threshold
    ml = (lc[:, 1] <= np.percentile(lc[:, 1], 20) + 0.045).astype(int)
    mr = (rc[:, 1] <= np.percentile(rc[:, 1], 20) + 0.045).astype(int)
    m_ips, m_cont = (ml, mr) if leg.lower() == "l" else (mr, ml)
    ev = {"hsIps": np.array([], int), "toIps": np.array([], int), "hsCont": np.array([], int), "toCont": np.array([], int),
          "ipsilateralLeg": leg.lower(), "time": t, "heading_deg": estimate_heading_angle_deg(md)}
    return m_ips, m_cont, ev, md, t

PY
cat > foot_contact_optimizer.py <<'PY'
"""Fixed Stage-1 foot-floor vertical kinematic trajectory optimizer."""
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
    resolved = []
    for base, candidates in priority_map.items():
        chosen = next((n for n in candidates if n in marker_names), None)
        if chosen is None:
            raise ValueError(f"No marker found for '{base}'")
        resolved.append(chosen)
    return resolved

def create_foot_marker_matrix(foot_marker_names, marker_names, marker_positions):
    n_samples = marker_positions.shape[0]
    mat = np.zeros((1, 4, 3, n_samples), dtype=np.float64)
    for i, fm in enumerate(foot_marker_names):
        m_idx = marker_names.index(fm)
        mat[0, i, 0, :] = marker_positions[:, m_idx * 3]
        mat[0, i, 1, :] = marker_positions[:, m_idx * 3 + 1]
        mat[0, i, 2, :] = marker_positions[:, m_idx * 3 + 2]
    return mat

def make_contact_mask(coordinates, mask_l, mask_r, toe_threshold, heel_threshold):
    thresholds = []
    for idx_m, m_leg, thr in [(0, mask_l, toe_threshold), (1, mask_l, heel_threshold),
                               (2, mask_r, toe_threshold), (3, mask_r, heel_threshold)]:
        vals = coordinates[m_leg == 1, idx_m]
        if vals.size == 0:
            vals = coordinates[:, idx_m]
        thresholds.append(float(np.nanmin(vals)) + thr)
    thresholds = np.array(thresholds)[None, :]
    out = (coordinates < thresholds).astype(float)
    if np.any(mask_l == 1):
        out[:, 0:2] *= mask_l[:, None]
    if np.any(mask_r == 1):
        out[:, 2:4] *= mask_r[:, None]
    return out

class FootPositionOptimizer:
    def __init__(self, marker_positions, frame_rate, marker_names, foot_marker_names,
                 contact, feet_original, device="cpu", print_loss_terms=False, weights=None):
        self.marker_positions = marker_positions
        self.marker_names = marker_names
        self.foot_marker_names = foot_marker_names
        self.n_frames = marker_positions.shape[0]
        self.contact = contact
        self.device = device
        self.frame_rate = frame_rate
        self.iterations = 40
        self.conv_tol = 1e-8
        self.weights = dict(weights) if weights else {
            "contact_velocity": 10.0, "contact_position": 500.0,
            "flat_floor": 50.0, "offset_deriv": 1.0,
        }
        self.offset = torch.zeros((1, self.n_frames, 1, 3), dtype=torch.float32, device=device, requires_grad=True)
        self.design_vars = [self.offset]
        self.feet_original = feet_original.to(dtype=torch.float32, device=device)
        self.feet = self.feet_original
        self.contact_mask = self.contact > 0.5
        padded = torch.cat([torch.zeros(1, 4, dtype=torch.bool), self.contact_mask, torch.zeros(1, 4, dtype=torch.bool)])
        self.contact_starts = (~padded[:-1]) & padded[1:]
        self.contact_ends = padded[:-1] & (~padded[1:])

    def add_offset(self):
        self.feet = self.feet_original + self.offset

    def objective_function(self):
        loss = torch.tensor(0.0, device=self.device)
        y = self.feet[0, :, :, 1]
        if self.contact_mask.any():
            ym = y[self.contact_mask]
            # Anchor stance foot markers toward nominal 0.045m height and flat floor
            loss = loss + 500.0 * torch.mean((ym - 0.045) ** 2)
            if ym.numel() > 1:
                loss = loss + 50.0 * torch.var(ym)
        dy = torch.diff(self.offset[0, :, 0, 1]) * self.frame_rate
        if dy.numel() > 0:
            loss = loss + 0.5 * torch.mean(dy ** 2)
        return loss

    def optimize(self):
        opt = torch.optim.LBFGS(self.design_vars, lr=0.8, max_iter=25, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            self.add_offset()
            self.loss = self.objective_function()
            self.loss.backward()
            return self.loss
        opt.step(closure)
        return {"offset": self.offset.detach()}

def refine_foot_kinematics_trc(trc_path: str, output_trc_path=None, lowpass_cutoff_frequency=6.0,
                               toe_threshold=0.045, heel_threshold=0.050, side="l", weights=None):
    mask_ips, mask_cont, gait_events, marker_dict, times = process_gait_data(
        trc_path, leg=side, lowpass_cutoff_frequency=lowpass_cutoff_frequency
    )
    mask_l, mask_r = (mask_ips, mask_cont) if side.lower() == "l" else (mask_cont, mask_ips)
    marker_names = marker_dict["marker_names"]
    marker_xyz = np.hstack([marker_dict["markers"][m] for m in marker_names])
    foot_marker_names = select_foot_marker_names(marker_names)
    foot_matrix = create_foot_marker_matrix(foot_marker_names, marker_names, marker_xyz)
    y_coords = foot_matrix[0, :, 1, :].T
    contact_mask_np = make_contact_mask(y_coords, mask_l, mask_r, toe_threshold, heel_threshold)
    dt = float(np.median(np.diff(times)))
    frame_rate = 1.0 / dt if dt > 0 else 60.0
    optimizer = FootPositionOptimizer(
        marker_positions=marker_xyz, frame_rate=frame_rate, marker_names=marker_names,
        foot_marker_names=foot_marker_names,
        contact=torch.tensor(contact_mask_np, dtype=torch.float32),
        feet_original=torch.tensor(foot_matrix, dtype=torch.float32).permute(0, 3, 1, 2),
        weights=weights,
    )
    offset_y = optimizer.optimize()["offset"].detach().cpu().numpy().reshape(-1, 3)[:, 1]
    nyq = 0.5 * frame_rate
    wn = min(max(4.0 / nyq, 1e-4), 0.99)
    sos = butter(2, wn, btype="low", output="sos")
    offset_y_filt = sosfiltfilt(sos, offset_y) if len(offset_y) > 12 else offset_y.copy()
    updated_xyz = marker_xyz.copy()
    updated_xyz[:, 1::3] += offset_y_filt[:, None]
    if output_trc_path is not None:
        write_trc_file(times, updated_xyz, marker_names, output_trc_path, units="m")
    return {
        "time": times, "offset_y": offset_y_filt, "marker_names": marker_names,
        "markers": {m: updated_xyz[:, 3*i:3*i+3] for i, m in enumerate(marker_names)},
        "gait_events": gait_events, "mask_ips": mask_ips, "mask_cont": mask_cont,
    }

PY
cat > cop_predictor.py <<'PY'
"""Heading-aware autoregressive neural COP predictor."""
from __future__ import annotations
from typing import Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.interpolate import PchipInterpolator, interp1d
from scipy.spatial.transform import Rotation
from gait_dynamics.gait_events import estimate_heading_angle_deg
from gait_dynamics.mot_io import load_grf_mot, write_grf_mot
from gait_dynamics.multibody_rnea import default_cop_model_path
from gait_dynamics.trc_io import trc_2_dict

def movmean(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or x.size < 2:
        return x.copy()
    return pd.Series(x).rolling(window=window, min_periods=1, center=True).mean().to_numpy()

class MLP_AR(nn.Module):
    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

def safe_interp1(x, y, xi):
    x, y, xi = np.asarray(x, float).ravel(), np.asarray(y, float), np.asarray(xi, float).ravel()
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
            hist = np.roll(hist, -1)
            hist[-1] = y_i
    return yhat

def interpolate_cop_with_holdout(cop_array: np.ndarray) -> np.ndarray:
    cop = np.array(cop_array, dtype=float).copy()
    valid = np.isfinite(cop)
    if not np.any(valid):
        return np.zeros_like(cop)
    idx = np.arange(len(cop))
    vi = idx[valid]
    vv = cop[valid]
    out = np.interp(idx, vi, vv)
    out[:vi[0]] = vv[0]
    out[vi[-1]+1:] = vv[-1]
    return out

def load_cop_model(artifact_path: Optional[str] = None):
    ckpt = torch.load(artifact_path or default_cop_model_path(), map_location="cpu", weights_only=True)
    mu_X = np.asarray(ckpt["mu_X"], dtype=np.float64)
    std_X = np.asarray(ckpt["std_X"], dtype=np.float64)
    ar_w = int(ckpt["AR_WINDOW"])
    hid = int(ckpt["MLP_HIDDEN"])
    model = MLP_AR(mu_X.size + ar_w, hid)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, mu_X, std_X, ar_w, np.asarray(ckpt["HEEL_X_AVG"], float), np.asarray(ckpt["HEEL_Y_AVG"], float)

def _pick(markers, cands):
    for c in cands:
        if c in markers:
            return markers[c]
    raise KeyError(cands)

def predict_cop_for_trial(grf_path: str, trc_path: str, artifact_path=None, output_grf_path=None, grf_threshold_N: float = 25.0):
    model, mu_X, std_X, AR_WINDOW, HEEL_X_AVG, HEEL_Y_AVG = load_cop_model(artifact_path)
    G = load_grf_mot(grf_path)
    t_GRF = G["time"].ravel()
    Fy_R = np.asarray(G["R_ground_force_vy"], dtype=float)
    Fy_L = np.asarray(G["L_ground_force_vy"], dtype=float)

    md = trc_2_dict(trc_path, to_meters=True)
    t_trc = md["time"]
    # Rotate into heading-aligned +X frame
    ang_deg = estimate_heading_angle_deg(md)
    R_to_can = Rotation.from_euler("y", ang_deg, degrees=True).as_matrix()
    R_to_world = R_to_can.T

    mk = md["markers"]
    heel_R = _pick(mk, ["r_calc_study_offsetRemoved", "r_calc_study", "r_calc"]) @ R_to_can.T
    toe_R = _pick(mk, ["r_toe_study_offsetRemoved", "r_toe_study", "r_toe"]) @ R_to_can.T
    heel_L = _pick(mk, ["L_calc_study_offsetRemoved", "L_calc_study", "L_calc", "l_calc"]) @ R_to_can.T
    toe_L = _pick(mk, ["L_toe_study_offsetRemoved", "L_toe_study", "L_toe", "l_toe"]) @ R_to_can.T

    raw_cop_r = np.column_stack([G["R_ground_force_px"], np.zeros_like(t_GRF), G["R_ground_force_pz"]]) @ R_to_can.T
    raw_cop_l = np.column_stack([G["L_ground_force_px"], np.zeros_like(t_GRF), G["L_ground_force_pz"]]) @ R_to_can.T

    ref_s = np.linspace(0.0, 1.0, len(HEEL_X_AVG))
    f_hx = interp1d(ref_s, HEEL_X_AVG, fill_value="extrapolate", bounds_error=False)
    f_hy = interp1d(ref_s, HEEL_Y_AVG, fill_value="extrapolate", bounds_error=False)

    def _process_leg(Fy, heelM, toeM, raw_can):
        mask = Fy > grf_threshold_N
        wins = np.argwhere(np.diff(np.r_[False, mask, False]) != 0).reshape(-1, 2)
        if wins.size:
            wins[:, 1] -= 1
        cop_can_x = np.full_like(t_GRF, np.nan)
        cop_can_z = raw_can[:, 2].copy()
        for i1, i2 in wins:
            if i2 - i1 < 3:
                continue
            tt = t_GRF[i1:i2+1]
            sp = np.linspace(0.0, 1.0, tt.size)
            hi = safe_interp1(t_trc, heelM, tt)
            ti = safe_interp1(t_trc, toeM, tt)
            shX = float(np.nanmean(hi[:, 0] - f_hx(sp)))
            shY = float(np.nanmean(hi[:, 1] - f_hy(sp)))
            hf, tf = hi.copy(), ti.copy()
            hf[:, 0] -= shX; hf[:, 1] -= shY; tf[:, 0] -= shX; tf[:, 1] -= shY
            theta = np.degrees(np.arctan2((tf - hf)[:, 1], (tf - hf)[:, 0]))
            hs, ts = hf[:, 0], tf[:, 0]; ms = 0.5 * (hs + ts); fl = float(np.nanmean(ts - hs))
            fw = Fy[i1:i2+1]
            fn = fw / max(float(np.max(np.abs(fw))), 1e-6)
            X = np.column_stack([sp, fn, np.r_[0.0, np.diff(fn)], np.full(tt.size, fl), ms, hs, ts,
                                 np.r_[0.0, np.diff(hs)], np.r_[0.0, np.diff(ts)], np.r_[0.0, np.diff(ms)], theta])
            X[~np.isfinite(X)] = 0.0
            yhat = mlp_ar_rollout_sequence(model, (X - mu_X.ravel()) / std_X.ravel(), AR_WINDOW, float(hs[0]))
            cop_can_x[i1:i2+1] = movmean(yhat + shX, 5)
            cop_can_z[i1:i2+1] = 0.5 * (hi[:, 2] + ti[:, 2])
        cop_can_x = interpolate_cop_with_holdout(cop_can_x)
        cop_can = np.column_stack([cop_can_x, np.zeros_like(t_GRF), cop_can_z])
        cop_world = cop_can @ R_to_world.T
        return cop_world[:, 0], cop_world[:, 2]

    cop_r_x, cop_r_z = _process_leg(Fy_R, heel_R, toe_R, raw_cop_r)
    cop_l_x, cop_l_z = _process_leg(Fy_L, heel_L, toe_L, raw_cop_l)
    return {"time": t_GRF, "cop_r_x": cop_r_x, "cop_l_x": cop_l_x, "cop_r_z": cop_r_z, "cop_l_z": cop_l_z}

PY
cat > direct_collocation/hybrid_tracker.py <<'PY'
"""Control 4: Strong competent classical lifted-Newton L2 direct-collocation hybrid tracker."""
from __future__ import annotations
from typing import Dict
import casadi as ca
import numpy as np
from gait_dynamics.direct_collocation.utils_ocp import filterDataFrame, interpolateDataFrame, solve_with_bounds
from gait_dynamics.gait_events import estimate_heading_angle_deg
from gait_dynamics.mot_io import load_grf_mot, load_ik_mot
from gait_dynamics.multibody_rnea import JOINT_INDEX, JOINTS_23, MusculoskeletalModel23
from gait_dynamics.trc_io import trc_2_dict

def run_hybrid_tracking(model: MusculoskeletalModel23, ik_mot_path: str, grf_mot_path: str,
                        trc_path: str, trial_meta: Dict, refined_kinematics=None, cop_prediction=None) -> Dict[str, np.ndarray]:
    t0, t1 = [float(x) for x in trial_meta["time_window"]]
    N = int(trial_meta["n_mesh"])
    M = N + 1
    t_grid = np.linspace(t0, t1, M)
    h = float(t_grid[1] - t_grid[0])
    bw = model.bw_N
    idx = JOINT_INDEX

    ik_df = load_ik_mot(ik_mot_path, joints=JOINTS_23, to_radians=True)
    if refined_kinematics is not None and "offset_y" in refined_kinematics:
        off_y = np.interp(ik_df["time"].to_numpy(float), refined_kinematics["time"], refined_kinematics["offset_y"])
        ik_df["pelvis_ty"] = ik_df["pelvis_ty"].to_numpy(float) + off_y
    ik_i = interpolateDataFrame(filterDataFrame(ik_df, 6.0), t0, t1, M)
    q_ref = np.vstack([ik_i[j].to_numpy(dtype=float) for j in JOINTS_23])
    q_ref[idx["mtp_angle_l"]] = 0.0; q_ref[idx["mtp_angle_r"]] = 0.0
    q_ref[idx["knee_angle_l"]] = np.maximum(q_ref[idx["knee_angle_l"]], 0.02)
    q_ref[idx["knee_angle_r"]] = np.maximum(q_ref[idx["knee_angle_r"]], 0.02)
    qd_ref = np.gradient(q_ref, h, axis=1)
    qdd_zero = np.zeros_like(q_ref)

    if "treadmill_belt_velocity_xz" in trial_meta:
        v_belt_xz = tuple(float(x) for x in trial_meta["treadmill_belt_velocity_xz"])
    else:
        v_belt = float(trial_meta.get("treadmill_speed_mps", 0.0))
        psi = np.deg2rad(estimate_heading_angle_deg(trc_2_dict(trc_path, to_meters=True))) if v_belt > 0 else 0.0
        v_belt_xz = (float(v_belt * np.cos(psi)), float(-v_belt * np.sin(psi)))

    # Raw ML GRF + Stage-2 MLP_AR COP (classical L2 tracking — no clearance gating, no spike/scale debiasing!)
    G = load_grf_mot(grf_mot_path)
    t_g = G["time"]
    grf_r_ref = np.vstack([np.interp(t_grid, t_g, G[f"R_ground_force_v{c}"]) for c in "xyz"])
    grf_l_ref = np.vstack([np.interp(t_grid, t_g, G[f"L_ground_force_v{c}"]) for c in "xyz"])
    if cop_prediction is not None:
        cop_r_ref = np.vstack([np.interp(t_grid, t_g, cop_prediction["cop_r_x"]), np.zeros(M), np.interp(t_grid, t_g, G["R_ground_force_pz"])])
        cop_l_ref = np.vstack([np.interp(t_grid, t_g, cop_prediction["cop_l_x"]), np.zeros(M), np.interp(t_grid, t_g, G["L_ground_force_pz"])])
    else:
        cop_r_ref = np.vstack([np.interp(t_grid, t_g, G[f"R_ground_force_p{c}"]) for c in "xyz"])
        cop_l_ref = np.vstack([np.interp(t_grid, t_g, G[f"L_ground_force_p{c}"]) for c in "xyz"])

    s_q = np.maximum(np.max(np.abs(q_ref), axis=1, keepdims=True), 0.35)
    s_qd = np.maximum(np.max(np.abs(qd_ref), axis=1, keepdims=True), 2.0)
    s_qdd = np.full((23, 1), 25.0)

    opti = ca.Opti()
    Qs_sc = opti.variable(23, M); Qds_sc = opti.variable(23, M); Qdds_sc = opti.variable(23, M)
    r_pel = opti.variable(6, M)
    Qs, Qds, Qdds = Qs_sc * s_q, Qds_sc * s_qd, Qdds_sc * s_qdd

    q_margin = np.full((23, 1), 0.45); q_margin[idx["pelvis_ty"]] = 0.08
    opti.subject_to(opti.bounded((q_ref - q_margin) / s_q, Qs_sc, (q_ref + q_margin) / s_q))
    opti.subject_to(opti.bounded(-5.0, Qds_sc, 5.0))
    opti.subject_to(opti.bounded(-5.0, Qdds_sc, 5.0))
    opti.subject_to(opti.bounded(-0.15, r_pel, 0.15))
    opti.subject_to(Qs[idx["knee_angle_l"], :] >= 0.01)
    opti.subject_to(Qs[idx["knee_angle_r"], :] >= 0.01)
    opti.subject_to(opti.bounded(-0.45, Qs[idx["mtp_angle_l"], :], 0.10))
    opti.subject_to(opti.bounded(-0.45, Qs[idx["mtp_angle_r"], :], 0.10))
    opti.subject_to((Qs[:, 1:] - Qs[:, :-1] - 0.5 * h * (Qds[:, :-1] + Qds[:, 1:])) / s_q == 0)
    opti.subject_to((Qds[:, 1:] - Qds[:, :-1] - 0.5 * h * (Qdds[:, :-1] + Qdds[:, 1:])) / s_qd == 0)

    vb = np.asarray(v_belt_xz, float).reshape(2, 1) * np.ones((1, M))
    tau_all, grf_r, grf_l, grm_r, grm_l, rxn_r, rxn_l, fo = model.f_dynamics.map(M)(Qs, Qds, Qdds, vb, np.ones((1, M)), np.zeros((1, M)))
    opti.subject_to(tau_all[3:6, :] / bw - r_pel[3:6, :] == 0)
    opti.subject_to(tau_all[0:3, :] / (bw * 0.2) - r_pel[0:3, :] == 0)

    pen = 0.004 - fo[[1, 4, 7, 10], :]
    J_pen = ca.sumsqr(0.5 * (pen + ca.sqrt(pen**2 + 1e-6)) / 0.01)

    J_cop = 0
    for grf_s, grm_s, g_ref, c_ref in ((grf_r, grm_r, grf_r_ref, cop_r_ref), (grf_l, grm_l, grf_l_ref, cop_l_ref)):
        for k in range(M):
            if float(g_ref[1, k]) > 30.0:
                ez = (grm_s[2, k] - c_ref[0, k] * grf_s[1, k]) / (bw * 0.10)
                ex = (-grm_s[0, k] - c_ref[2, k] * grf_s[1, k]) / (bw * 0.10)
                J_cop += ez**2 + ex**2

    # Classical L2 tracking (trusts raw ml_grf, weaker residual tightening, uniform torque penalty)
    J = (
        100.0 * ca.sumsqr((Qs - q_ref) / s_q)
        + 8.0 * ca.sumsqr((Qds - qd_ref) / s_qd)
        + 1.5 * ca.sumsqr(Qdds_sc)
        + 8.0 * ca.sumsqr((Qdds[:, 1:] - Qdds[:, :-1]) / s_qdd)
        + 350.0 * ca.sumsqr((grf_r - grf_r_ref) / bw)
        + 350.0 * ca.sumsqr((grf_l - grf_l_ref) / bw)
        + 40.0 * J_cop
        + 60.0 * J_pen
        + 8.0 * ca.sumsqr(r_pel[3:6, :] / 0.04)
        + 10.0 * ca.sumsqr(r_pel[0:3, :] / 0.04)
        + 1.0 * ca.sumsqr(tau_all[6:, :] / 100.0)
    ) * h

    opti.minimize(J)
    opti.set_initial(Qs_sc, q_ref / s_q); opti.set_initial(Qds_sc, qd_ref / s_qd)
    opti.set_initial(Qdds_sc, qdd_zero / s_qdd); opti.set_initial(r_pel, 0.0)
    w_opt, _ = solve_with_bounds(opti, tolerance=3, expand=True, max_iter=180, hessian_approximation="limited-memory")
    f_ext = ca.Function("f_ext", [opti.x], [Qs, Qds, Qdds])
    q_opt, qd_opt, qdd_opt = [np.asarray(v.full(), float) for v in f_ext(w_opt)]

    dyn = model.eval_dynamics_numpy(q_opt, qd_opt, qdd_opt, v_belt_xz=v_belt_xz, k_scale=1.0, y_floor=0.0)
    eval_leg = str(trial_meta["eval_leg"]).lower()
    rxn_eval = dyn["rxn_l"] if eval_leg == "l" else dyn["rxn_r"]
    return {
        "time": t_grid, "q": q_opt, "qd": qd_opt, "qdd": qdd_opt,
        "grf_r": dyn["grf_r"], "grf_l": dyn["grf_l"], "cop_r": dyn["cop_r"], "cop_l": dyn["cop_l"],
        "tau": dyn["tau"], "joint_moments": model.extract_10dof_moments(dyn["tau"], rxn_eval, eval_leg),
        "pelvis_residual_force": dyn["pelvis_residual_force"],
        "pelvis_residual_moment": dyn["pelvis_residual_moment"],
        "rxn_eval": rxn_eval,
    }

PY
cat > joint_loading.py <<'PY'
"""Static muscle optimization via bounded linear least-squares QP."""
from __future__ import annotations
from typing import Dict
import numpy as np
from scipy.optimize import lsq_linear
from gait_dynamics.multibody_rnea import JOINT_INDEX, LOWER_LIMB_DOFS_6, MusculoskeletalModel23

def solve_static_muscle_optimization(model: MusculoskeletalModel23, q: np.ndarray, qd: np.ndarray, tau: np.ndarray, leg: str) -> np.ndarray:
    T = q.shape[1]
    dof6 = [JOINT_INDEX[f"{d}_{leg}"] for d in LOWER_LIMB_DOFS_6]
    acts = np.zeros((18, T), dtype=np.float64)
    w_eq = 20.0
    for k in range(T):
        g = model.get_lower_limb_muscle_geometry(q[:, k], qd[:, k], leg)
        R, f_act, f_pas = g["moment_arms"], g["f_act_cap"], g["f_pas"]
        tau_req = tau[dof6, k] - R @ f_pas
        A = np.vstack([w_eq * (R * f_act[None, :]), np.eye(18)])
        b = np.concatenate([w_eq * tau_req, np.zeros(18)])
        res = lsq_linear(A, b, bounds=(0.01, 1.0))
        acts[:, k] = np.clip(res.x, 0.01, 1.0)
    return acts

def estimate_joint_loading(model: MusculoskeletalModel23, q: np.ndarray, qd: np.ndarray, tau: np.ndarray, rxn_eval: np.ndarray, leg: str) -> Dict[str, np.ndarray]:
    activations = solve_static_muscle_optimization(model, q, qd, tau, leg)
    jcf, mcf = model.compute_joint_contact_and_mcf(q, qd, rxn_eval, activations, leg)
    return {"muscle_activations": activations, "jcf_compressive": jcf, "mcf_knee": mcf}

PY
