"""Motion (.mot) and ground reaction force table I/O utilities."""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from gait_dynamics.multibody_rnea import JOINTS_23, TRANSLATIONAL_JOINTS


def load_mot_table(path: str) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Parse an ASCII .mot/.sto file into (DataFrame, header_metadata)."""
    meta: Dict[str, str] = {}
    start_idx = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.lower() == "endheader":
            start_idx = i + 1
            break
        if "=" in s:
            k, v = s.split("=", 1)
            meta[k.strip()] = v.strip()
    df = pd.read_csv(path, sep=r"\s+|\t+", engine="python", header=0, skiprows=start_idx)
    return df, meta


def load_ik_mot(path: str, joints: List[str] | None = None, to_radians: bool = True) -> pd.DataFrame:
    """Load generalized coordinates from an IK .mot file, honoring inDegrees metadata."""
    df, meta = load_mot_table(path)
    in_deg = meta.get("inDegrees", "no").strip().lower() == "yes"
    target_joints = list(joints) if joints is not None else list(JOINTS_23)

    out = pd.DataFrame()
    out["time"] = df["time"].to_numpy(dtype=np.float64)
    for j in target_joints:
        if j in df.columns:
            vals = df[j].to_numpy(dtype=np.float64).copy()
        else:
            vals = np.zeros(len(out), dtype=np.float64)
        if j not in TRANSLATIONAL_JOINTS:
            if in_deg and to_radians:
                vals = np.deg2rad(vals)
            elif (not in_deg) and (not to_radians):
                vals = np.rad2deg(vals)
        out[j] = vals
    return out


def write_ik_mot(
    filepath: str,
    time: np.ndarray,
    q: np.ndarray,
    joints: List[str] | None = None,
    in_degrees: bool = False,
) -> str:
    """Write generalized coordinates (nq, T) to a standard .mot file."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    jlist = list(joints) if joints is not None else list(JOINTS_23)
    time = np.asarray(time, dtype=np.float64).reshape(-1)
    q = np.asarray(q, dtype=np.float64)
    assert q.shape == (len(jlist), time.size)

    q_out = q.copy()
    if in_degrees:
        for i, j in enumerate(jlist):
            if j not in TRANSLATIONAL_JOINTS:
                q_out[i, :] = np.rad2deg(q_out[i, :])

    with open(filepath, "w", encoding="utf-8", newline="\n") as f:
        f.write("Coordinates\n")
        f.write("version=1\n")
        f.write(f"nRows={time.size}\n")
        f.write(f"nColumns={len(jlist) + 1}\n")
        f.write(f"inDegrees={'yes' if in_degrees else 'no'}\n")
        f.write("endheader\n")
        f.write("time\t" + "\t".join(jlist) + "\n")
        for k in range(time.size):
            vals = "\t".join(f"{q_out[i, k]:.8f}" for i in range(len(jlist)))
            f.write(f"{time[k]:.8f}\t{vals}\n")
    return filepath


def load_grf_mot(path: str) -> Dict[str, np.ndarray]:
    """Load bilateral GRF/COP/torque columns from a force .mot file."""
    df, _ = load_mot_table(path)
    out = {col: df[col].to_numpy(dtype=np.float64) for col in df.columns}
    if "time" not in out:
        out["time"] = df.iloc[:, 0].to_numpy(dtype=np.float64)
    return out


def write_grf_mot(
    filepath: str,
    time: np.ndarray,
    grf_r: np.ndarray,
    cop_r: np.ndarray,
    grf_l: np.ndarray,
    cop_l: np.ndarray,
    torque_r: np.ndarray | None = None,
    torque_l: np.ndarray | None = None,
) -> str:
    """Write bilateral 19-column GRF/COP/free-torque .mot file."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    time = np.asarray(time, dtype=np.float64).reshape(-1)
    T = time.size
    if torque_r is None:
        torque_r = np.zeros((3, T), dtype=np.float64)
    if torque_l is None:
        torque_l = np.zeros((3, T), dtype=np.float64)

    cols = [
        "time",
        "R_ground_force_vx", "R_ground_force_vy", "R_ground_force_vz",
        "R_ground_force_px", "R_ground_force_py", "R_ground_force_pz",
        "R_ground_torque_x", "R_ground_torque_y", "R_ground_torque_z",
        "L_ground_force_vx", "L_ground_force_vy", "L_ground_force_vz",
        "L_ground_force_px", "L_ground_force_py", "L_ground_force_pz",
        "L_ground_torque_x", "L_ground_torque_y", "L_ground_torque_z",
    ]
    with open(filepath, "w", encoding="utf-8", newline="\n") as f:
        f.write("nColumns=19\n")
        f.write(f"nRows={T}\n")
        f.write("DataType=double\n")
        f.write("version=3\n")
        f.write("endheader\n")
        f.write("\t".join(cols) + "\n")
        for k in range(T):
            row = [
                f"{time[k]:.6f}",
                f"{grf_r[0, k]:.6f}", f"{grf_r[1, k]:.6f}", f"{grf_r[2, k]:.6f}",
                f"{cop_r[0, k]:.6f}", f"{cop_r[1, k]:.6f}", f"{cop_r[2, k]:.6f}",
                f"{torque_r[0, k]:.6f}", f"{torque_r[1, k]:.6f}", f"{torque_r[2, k]:.6f}",
                f"{grf_l[0, k]:.6f}", f"{grf_l[1, k]:.6f}", f"{grf_l[2, k]:.6f}",
                f"{cop_l[0, k]:.6f}", f"{cop_l[1, k]:.6f}", f"{cop_l[2, k]:.6f}",
                f"{torque_l[0, k]:.6f}", f"{torque_l[1, k]:.6f}", f"{torque_l[2, k]:.6f}",
            ]
            f.write("\t".join(row) + "\n")
    return filepath
