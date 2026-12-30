"""Autoregressive neural Center-of-Pressure (COP) predictor."""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.interpolate import PchipInterpolator, interp1d

from gait_dynamics.mot_io import load_grf_mot, write_grf_mot
from gait_dynamics.multibody_rnea import default_cop_model_path
from gait_dynamics.trc_io import TRCFile


def movmean(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or x.size < 2:
        return x.copy()
    s = pd.Series(x)
    return s.rolling(window=window, min_periods=1, center=True).mean().to_numpy()


class MLP_AR(nn.Module):
    """Two-hidden-layer autoregressive MLP for stance-phase anterior-posterior COP."""

    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def safe_interp1(x: np.ndarray, y: np.ndarray, xi: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float)
    xi = np.asarray(xi, dtype=float).ravel()
    if y.ndim == 1:
        f = interp1d(x, y, kind="linear", fill_value="extrapolate", bounds_error=False)
        return f(xi)
    yi = np.empty((xi.size, y.shape[1]), dtype=float)
    for j in range(y.shape[1]):
        f = interp1d(x, y[:, j], kind="linear", fill_value="extrapolate", bounds_error=False)
        yi[:, j] = f(xi)
    return yi


def mlp_ar_rollout_sequence(
    model: MLP_AR, X_std_step: np.ndarray, ar_window: int, seed_value: float
) -> np.ndarray:
    model.eval()
    N, _ = X_std_step.shape
    yhat = np.zeros(N, dtype=np.float32)
    hist = np.full(ar_window, float(seed_value), dtype=np.float32)
    with torch.no_grad():
        for i in range(N):
            x_i = X_std_step[i, :].astype(np.float32)
            x_full = np.concatenate([x_i, hist], axis=0)
            x_tensor = torch.from_numpy(x_full[None, :])
            y_i = model(x_tensor).cpu().numpy()[0].item()
            yhat[i] = y_i
            hist = np.roll(hist, -1)
            hist[-1] = y_i
    return yhat


def interpolate_cop_with_holdout(cop_array: np.ndarray) -> np.ndarray:
    cop = np.array(cop_array, dtype=float).copy()
    valid = np.isfinite(cop)
    if not np.any(valid):
        return np.zeros_like(cop)
    indices = np.arange(len(cop))
    valid_indices = indices[valid]
    valid_values = cop[valid]
    cop_interp = np.interp(indices, valid_indices, valid_values)
    first_valid = valid_indices[0]
    last_valid = valid_indices[-1]
    if first_valid > 0:
        cop_interp[:first_valid] = valid_values[0]
    if last_valid < len(cop) - 1:
        cop_interp[last_valid + 1 :] = valid_values[-1]
    return cop_interp


def load_cop_model(artifact_path: Optional[str] = None):
    path = artifact_path or default_cop_model_path()
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model_type = str(ckpt["model_type"])
    if model_type.lower() != "mlp_ar":
        raise ValueError(f"Expected mlp_ar model, got {model_type}")
    mu_X = np.asarray(ckpt["mu_X"], dtype=np.float64)
    std_X = np.asarray(ckpt["std_X"], dtype=np.float64)
    AR_WINDOW = int(ckpt["AR_WINDOW"])
    MLP_HIDDEN = int(ckpt["MLP_HIDDEN"])
    HEEL_X_AVG = np.asarray(ckpt["HEEL_X_AVG"], dtype=np.float64)
    HEEL_Y_AVG = np.asarray(ckpt["HEEL_Y_AVG"], dtype=np.float64)
    in_dim = mu_X.size + AR_WINDOW
    model = MLP_AR(in_dim, MLP_HIDDEN)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, mu_X, std_X, AR_WINDOW, HEEL_X_AVG, HEEL_Y_AVG


def detect_stance_from_GRF(Fy: np.ndarray, threshold_N: float = 10.0) -> np.ndarray:
    return np.asarray(Fy, dtype=float) > threshold_N


def compute_stance_percent_from_mask(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    N = mask.size
    sp = np.full(N, np.nan, dtype=float)
    d = np.diff(np.r_[False, mask, False].astype(int))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0] - 1
    for s, e in zip(starts, ends):
        length = e - s + 1
        if length >= 2:
            sp[s : e + 1] = np.linspace(0.0, 100.0, length)
        else:
            sp[s : e + 1] = 0.0
    return sp


def predict_cop_for_trial(
    grf_path: str,
    trc_path: str,
    artifact_path: Optional[str] = None,
    output_grf_path: Optional[str] = None,
    grf_threshold_N: float = 10.0,
):
    """Predict stance-phase anterior-posterior COP from foot markers and vertical GRF."""
    model, mu_X, std_X, AR_WINDOW, HEEL_X_AVG, HEEL_Y_AVG = load_cop_model(artifact_path)

    G = load_grf_mot(grf_path)
    t_GRF = G["time"].ravel()
    Fy_R = np.asarray(G["R_ground_force_vy"], dtype=float)
    Fy_L = np.asarray(G["L_ground_force_vy"], dtype=float)

    trc = TRCFile(trc_path)
    t_trc = trc.time
    # Legacy scaling assumes mm input converted via *1000 / 1e6
    heel_R = trc["r_calc"] * 1000.0
    toe_R = trc["r_toe"] * 1000.0
    heel_L = trc["L_calc"] * 1000.0
    toe_L = trc["L_toe"] * 1000.0

    maskR = detect_stance_from_GRF(Fy_R, threshold_N=grf_threshold_N)
    maskL = detect_stance_from_GRF(Fy_L, threshold_N=grf_threshold_N)

    stance_r = compute_stance_percent_from_mask(maskR)
    stance_l = compute_stance_percent_from_mask(maskL)

    winsR = np.argwhere(np.diff(np.r_[False, maskR, False]) != 0).reshape(-1, 2)
    if winsR.size:
        winsR[:, 1] -= 1
    winsL = np.argwhere(np.diff(np.r_[False, maskL, False]) != 0).reshape(-1, 2)
    if winsL.size:
        winsL[:, 1] -= 1

    def _process_leg(wins, Fy, heelM, toeM, stanceP):
        COP_out = np.full_like(t_GRF, np.nan, dtype=float)
        ref_stance = np.linspace(0.0, 1.0, len(HEEL_X_AVG))
        f_hx = interp1d(ref_stance, HEEL_X_AVG, kind="linear", fill_value="extrapolate", bounds_error=False)
        f_hy = interp1d(ref_stance, HEEL_Y_AVG, kind="linear", fill_value="extrapolate", bounds_error=False)

        for i1, i2 in wins:
            tt = t_GRF[i1 : i2 + 1]
            if i2 < i1 or tt.size < 3:
                continue
            stance_win = stanceP[i1 : i2 + 1]
            if np.count_nonzero(np.isfinite(stance_win)) < 2:
                continue
            stance_phase = stance_win / 100.0

            heel_i = safe_interp1(t_trc, heelM, tt) / 1_000_000.0
            toe_i = safe_interp1(t_trc, toeM, tt) / 1_000_000.0

            shiftX = float(np.nanmean(heel_i[:, 0] - f_hx(stance_phase)))
            shiftY = float(np.nanmean(heel_i[:, 1] - f_hy(stance_phase)))

            heel_f = heel_i.copy()
            toe_f = toe_i.copy()
            heel_f[:, 0] -= shiftX
            heel_f[:, 1] -= shiftY
            toe_f[:, 0] -= shiftX
            toe_f[:, 1] -= shiftY

            v = toe_f - heel_f
            theta = np.degrees(np.arctan2(v[:, 1], v[:, 0]))

            heel_s = heel_f[:, 0]
            toe_s = toe_f[:, 0]
            midfoot_s = 0.5 * (heel_s + toe_s)
            N = tt.size
            foot_len = float(np.nanmean(toe_s - heel_s))
            foot_len_vec = np.full(N, foot_len)

            Fy_win = Fy[i1 : i2 + 1]
            max_abs = float(np.max(np.abs(Fy_win))) if np.any(np.isfinite(Fy_win)) else 0.0
            Fy_norm = (Fy_win / max_abs) if max_abs > 0 else np.zeros_like(Fy_win)

            X_step = np.column_stack(
                [
                    stance_phase,
                    Fy_norm,
                    np.r_[0.0, np.diff(Fy_norm)],
                    foot_len_vec,
                    midfoot_s,
                    heel_s,
                    toe_s,
                    np.r_[0.0, np.diff(heel_s)],
                    np.r_[0.0, np.diff(toe_s)],
                    np.r_[0.0, np.diff(midfoot_s)],
                    theta,
                ]
            )
            X_step[~np.isfinite(X_step)] = 0.0
            X_std = (X_step - mu_X.ravel()) / std_X.ravel()
            yhat = mlp_ar_rollout_sequence(model, X_std, AR_WINDOW, float(heel_s[0]))

            x_jit = stance_phase + 1e-12 * np.arange(N)
            pp = PchipInterpolator(x_jit, yhat)
            yhat_corr = pp(x_jit) + shiftX
            COP_out[i1 : i2 + 1] = movmean(yhat_corr, 5)
        return COP_out

    cop_r_x = interpolate_cop_with_holdout(_process_leg(winsR, Fy_R, heel_R, toe_R, stance_r))
    cop_l_x = interpolate_cop_with_holdout(_process_leg(winsL, Fy_L, heel_L, toe_L, stance_l))

    if output_grf_path is not None:
        grf_r = np.vstack([G["R_ground_force_vx"], G["R_ground_force_vy"], G["R_ground_force_vz"]])
        grf_l = np.vstack([G["L_ground_force_vx"], G["L_ground_force_vy"], G["L_ground_force_vz"]])
        cop_r = np.vstack([cop_r_x, G["R_ground_force_py"], G["R_ground_force_pz"]])
        cop_l = np.vstack([cop_l_x, G["L_ground_force_py"], G["L_ground_force_pz"]])
        write_grf_mot(output_grf_path, t_GRF, grf_r, cop_r, grf_l, cop_l)

    return {
        "time": t_GRF,
        "cop_r_x": cop_r_x,
        "cop_l_x": cop_l_x,
        "cop_r_z": np.asarray(G["R_ground_force_pz"], dtype=float),
        "cop_l_z": np.asarray(G["L_ground_force_pz"], dtype=float),
    }
