"""Signal processing, interpolation, and CasADi/IPOPT solver utilities."""

from __future__ import annotations

import casadi as ca
import numpy as np
import pandas as pd
from scipy import signal
from scipy.interpolate import interp1d

from gait_dynamics.mot_io import load_grf_mot


def filterNumpyArray(array: np.ndarray, time: np.ndarray, cutoff_frequency: float = 6.0, order: int = 4) -> np.ndarray:
    fs = np.round(1.0 / np.mean(np.diff(time)), 6)
    w = min(max(cutoff_frequency / (fs / 2.0), 1e-4), 0.99)
    b, a = signal.butter(max(1, int(order // 2)), w, "low")
    padlen = min(3 * (max(len(b), len(a)) - 1), array.shape[0] - 1)
    if padlen < 1:
        return array.copy()
    return signal.filtfilt(b, a, array, axis=0, padtype="odd", padlen=padlen)


def filterDataFrame(dataFrame: pd.DataFrame, cutoff_frequency: float = 6.0, order: int = 4) -> pd.DataFrame:
    time = dataFrame["time"].to_numpy(dtype=float)
    cols = [c for c in dataFrame.columns if c != "time"]
    arr = dataFrame[cols].to_numpy(dtype=float)
    filt = filterNumpyArray(arr, time, cutoff_frequency=cutoff_frequency, order=order)
    out = pd.DataFrame(filt, columns=cols)
    out.insert(0, "time", time)
    return out


def selectDataFrame(dataFrame: pd.DataFrame, tIn: float, tEnd: float) -> pd.DataFrame:
    time = dataFrame["time"].to_numpy(dtype=float)
    i0 = int(np.searchsorted(time, tIn, side="right") - 1)
    i0 = max(0, min(i0, len(time) - 1))
    i1 = int(np.searchsorted(time, tEnd, side="left"))
    i1 = max(i0 + 1, min(i1, len(time) - 1))
    return dataFrame.iloc[i0 : i1 + 1].reset_index(drop=True)


def selectFromDataFrame(dataFrame: pd.DataFrame, headers) -> pd.DataFrame:
    out = pd.DataFrame({"time": dataFrame["time"].to_numpy(dtype=float)})
    for h in headers:
        out[h] = dataFrame[h].to_numpy(dtype=float)
    return out


def interpolateDataFrame(dataFrame: pd.DataFrame, tIn: float, tEnd: float, n_points: int) -> pd.DataFrame:
    tOut = np.linspace(float(tIn), float(tEnd), int(n_points))
    t_src = dataFrame["time"].to_numpy(dtype=float)
    out = pd.DataFrame({"time": tOut})
    for col in dataFrame.columns:
        if col == "time":
            continue
        f = interp1d(t_src, dataFrame[col].to_numpy(dtype=float), bounds_error=False, fill_value="extrapolate")
        out[col] = f(tOut)
    return out


def scaleDataFrame(dataFrame: pd.DataFrame, scaling: pd.DataFrame, headers) -> pd.DataFrame:
    out = pd.DataFrame({"time": dataFrame["time"].to_numpy(dtype=float)})
    for h in headers:
        out[h] = dataFrame[h].to_numpy(dtype=float) / float(scaling.iloc[0][h])
    return out


def getCOP(GRF: np.ndarray, GRM: np.ndarray, threshold_N: float = 10.0):
    COP = np.zeros((3, GRF.shape[1]), dtype=float)
    torques = np.zeros((3, GRF.shape[1]), dtype=float)
    idx = np.where(GRF[1, :] > threshold_N)[0]
    if idx.size:
        COP[0, idx] = GRM[2, idx] / GRF[1, idx]
        COP[2, idx] = -GRM[0, idx] / GRF[1, idx]
        torques[1, idx] = GRM[1, idx] - COP[2, idx] * GRF[0, idx] + COP[0, idx] * GRF[2, idx]
    return COP, torques


def getGRF_forTracking(storage_file: str) -> pd.DataFrame:
    G = load_grf_mot(storage_file)
    out = pd.DataFrame({"time": G["time"]})
    for side, pref in (("r", "R_ground_force_v"), ("l", "L_ground_force_v")):
        for d in ("x", "y", "z"):
            out[f"grf_{side}_{d}"] = G[f"{pref}{d}"]
    return out


def getCOP_forTracking(storage_file: str) -> pd.DataFrame:
    G = load_grf_mot(storage_file)
    out = pd.DataFrame({"time": G["time"]})
    for side, pref in (("r", "R_ground_force_p"), ("l", "L_ground_force_p")):
        for d in ("x", "y", "z"):
            out[f"COP_{side}_{d}"] = G[f"{pref}{d}"]
    return out


def solve_with_bounds(
    opti: ca.Opti,
    tolerance: int = 3,
    expand: bool = True,
    max_iter: int = 500,
    hessian_approximation: str = "limited-memory",
):
    """Extract simple box bounds from CasADi Opti and solve via IPOPT."""
    guess = opti.debug.value(opti.x, opti.initial())
    jac = ca.jacobian(opti.g, opti.x)
    sp = (ca.DM(jac.sparsity(), 1)).sparse()
    is_single = np.asarray(np.sum(sp, axis=1)).ravel() == 1
    is_nonlinear = ca.which_depends(opti.g, opti.x, 2, True)
    is_linear = np.array([not flag for flag in is_nonlinear], dtype=bool)
    is_simple = is_single & is_linear
    idx_simple = np.where(is_simple)[0].tolist()
    not_simple = np.where(~is_simple)[0].tolist()

    lbg = np.asarray(opti.value(opti.lbg)).ravel()
    ubg = np.asarray(opti.value(opti.ubg)).ravel()
    lbx = -np.inf * np.ones(opti.nx, dtype=float)
    ubx = np.inf * np.ones(opti.nx, dtype=float)

    g = opti.g
    if idx_simple:
        col = np.nonzero(sp[idx_simple, :])[1]
        gf = ca.Function(
            "gf",
            [opti.x, opti.p],
            [g[idx_simple, 0], ca.jtimes(g[idx_simple, 0], opti.x, np.ones((opti.nx, 1)))],
        )
        f1, f2 = gf(0, opti.p)
        f1 = np.asarray(ca.evalf(f1)).ravel()
        f2 = np.asarray(ca.evalf(f2)).ravel()
        b1 = (lbg[idx_simple] - f1) / f2
        b2 = (ubg[idx_simple] - f1) / f2
        lb_v = np.minimum(b1, b2)
        ub_v = np.maximum(b1, b2)
        for i, c_idx in enumerate(col):
            lbx[c_idx] = max(lbx[c_idx], lb_v[i])
            ubx[c_idx] = min(ubx[c_idx], ub_v[i])

    new_g = g[not_simple, 0] if not_simple else ca.MX.zeros(0, 1)
    llb = lbg[not_simple] if not_simple else np.zeros(0)
    uub = ubg[not_simple] if not_simple else np.zeros(0)

    prob = {"x": opti.x, "f": opti.f, "g": new_g}
    s_opts = {
        "expand": bool(expand),
        "print_time": 0,
        "ipopt.print_level": 0,
        "ipopt.hessian_approximation": hessian_approximation,
        "ipopt.mu_strategy": "adaptive",
        "ipopt.max_iter": int(max_iter),
        "ipopt.tol": 10.0 ** (-tolerance),
        "ipopt.acceptable_tol": 10.0 ** (-max(tolerance - 1, 1)),
        "ipopt.acceptable_iter": 10,
    }
    solver = ca.nlpsol("solver", "ipopt", prob, s_opts)
    sol = solver(x0=guess, lbx=lbx, ubx=ubx, lbg=llb, ubg=uub)
    return np.asarray(sol["x"].full()).ravel(), solver.stats()
