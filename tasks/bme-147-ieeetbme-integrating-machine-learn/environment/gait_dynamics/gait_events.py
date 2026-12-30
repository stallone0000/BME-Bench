"""Gait event segmentation, heading alignment, and stance-phase mapping."""

from __future__ import annotations

import copy
from typing import Dict, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
from scipy.spatial.transform import Rotation

from gait_dynamics.trc_io import trc_2_dict


def lowPassFilter(time: np.ndarray, data: np.ndarray, lowpass_cutoff_frequency: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth low-pass filter along axis 0."""
    time = np.asarray(time, dtype=float).ravel()
    data = np.asarray(data, dtype=float)
    if lowpass_cutoff_frequency <= 0 or time.size < 12:
        return data.copy()
    fs = 1.0 / float(np.median(np.diff(time)))
    wn = float(lowpass_cutoff_frequency) / (0.5 * fs)
    wn = min(max(wn, 1e-4), 0.99)
    b, a = butter(max(1, int(order // 2)), wn, btype="low")
    padlen = min(3 * (max(len(b), len(a)) - 1), data.shape[0] - 1)
    if padlen < 1:
        return data.copy()
    return filtfilt(b, a, data, axis=0, padtype="odd", padlen=padlen)


def rotate_marker_dict(marker_dict: Dict, euler_angles: Dict[str, float]) -> Dict:
    """Rotate all 3D marker trajectories by Euler angles (degrees)."""
    out = copy.deepcopy(marker_dict)
    axes = "".join(euler_angles.keys())
    vals = list(euler_angles.values())
    rot = Rotation.from_euler(axes, vals, degrees=True)
    out["markers"] = {m: rot.apply(pos) for m, pos in marker_dict["markers"].items()}
    return out


def _get_first_marker(markers: Dict[str, np.ndarray], candidates):
    for c in candidates:
        if c in markers:
            return markers[c]
    raise KeyError(f"None of {candidates} found in markers.")


def estimate_heading_angle_deg(marker_dict: Dict) -> float:
    """Estimate pelvis forward heading angle (deg) about +Y relative to +X."""
    markers = marker_dict["markers"]
    r_psis = _get_first_marker(markers, ["r.PSIS", "r.PSIS_study", "r.PSIS_study_offsetRemoved", "r_PSIS"])
    l_psis = _get_first_marker(markers, ["L.PSIS", "L.PSIS_study", "L.PSIS_study_offsetRemoved", "l_PSIS"])
    r_asis = _get_first_marker(markers, ["r.ASIS", "r.ASIS_study", "r.ASIS_study_offsetRemoved", "r_ASIS"])
    l_asis = _get_first_marker(markers, ["L.ASIS", "L.ASIS_study", "L.ASIS_study_offsetRemoved", "l_ASIS"])

    heading = 0.5 * (r_asis + l_asis) - 0.5 * (r_psis + l_psis)
    # Note: world rotation about +Y by angle theta transforms vector [cos(-theta), 0, sin(-theta)] -> [1,0,0]
    # Convention: atan2(heading_z, heading_x) is clockwise angle from +X toward +Z; rotating by +angle_deg about Y maps heading -> +X
    angle_rad = np.unwrap(np.arctan2(heading[:, 2], heading[:, 0]))
    n = len(marker_dict["time"])
    s0, s1 = int(n * 0.25), max(int(n * 0.75), int(n * 0.25) + 1)
    return float(np.degrees(np.mean(angle_rad[s0:s1])))


def detect_correct_order(rHS, rTO, lHS, lTO) -> bool:
    expected = {"rHS": "lTO", "lTO": "lHS", "lHS": "rTO", "rTO": "rHS"}
    vectors = {
        "rHS": np.asarray(rHS, dtype=int).copy(),
        "rTO": np.asarray(rTO, dtype=int).copy(),
        "lHS": np.asarray(lHS, dtype=int).copy(),
        "lTO": np.asarray(lTO, dtype=int).copy(),
    }
    non_empty = {k: v for k, v in vectors.items() if len(v) > 0}
    if not non_empty:
        return True
    v1 = min(non_empty, key=lambda k: non_empty[k][0])
    while any(len(v) > 0 for v in vectors.values()):
        vectors[v1] = np.delete(vectors[v1], 0)
        non_empty = {k: v for k, v in vectors.items() if len(v) > 0}
        if len(non_empty) <= 1:
            break
        v2 = min(non_empty, key=lambda k: non_empty[k][0])
        if v2 != expected[v1]:
            return False
        v1 = v2
    return True


def build_mask_from_events(hs, to, total_length: int) -> np.ndarray:
    """Create binary stance mask (1=stance, 0=swing) from HS and TO indices."""
    hs = np.asarray(hs, dtype=int)
    to = np.asarray(to, dtype=int)
    hs = np.sort(hs[(hs >= 0) & (hs < total_length)])
    to = np.sort(to[(to >= 0) & (to < total_length)])

    mask = np.zeros(total_length, dtype=int)
    if to.size and (hs.size == 0 or to[0] < hs[0]):
        mask[: int(to[0]) + 1] = 1
        to = to[1:]

    j = 0
    for h in hs:
        while j < to.size and to[j] <= h:
            j += 1
        if j < to.size:
            mask[int(h) : int(to[j]) + 1] = 1
            j += 1
        else:
            mask[int(h) :] = 1
            break
    return mask


def create_binary_masks_from_gait_events(gait_events: Dict, total_length: int) -> Tuple[np.ndarray, np.ndarray]:
    mask_ips = build_mask_from_events(gait_events["hsIps"], gait_events["toIps"], total_length)
    mask_cont = build_mask_from_events(gait_events["hsCont"], gait_events["toCont"], total_length)
    return mask_ips, mask_cont


def map_stance_phase(gait_events: Dict, time_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute stance percentage [0..100] (NaN outside stance) for left and right legs."""
    if gait_events["ipsilateralLeg"] == "l":
        hs_l, to_l = np.asarray(gait_events["hsIps"]), np.asarray(gait_events["toIps"])
        hs_r, to_r = np.asarray(gait_events["hsCont"]), np.asarray(gait_events["toCont"])
    else:
        hs_r, to_r = np.asarray(gait_events["hsIps"]), np.asarray(gait_events["toIps"])
        hs_l, to_l = np.asarray(gait_events["hsCont"]), np.asarray(gait_events["toCont"])

    def _compute(hs, to):
        mask = build_mask_from_events(hs, to, time_len).astype(bool)
        sp = np.full(time_len, np.nan, dtype=float)
        d = np.diff(np.r_[False, mask, False].astype(int))
        starts = np.where(d == 1)[0]
        ends = np.where(d == -1)[0] - 1
        for s, e in zip(starts, ends):
            if e > s:
                sp[s : e + 1] = np.linspace(0.0, 100.0, e - s + 1)
            else:
                sp[s : e + 1] = 0.0
        return sp

    return _compute(hs_l, to_l), _compute(hs_r, to_r)


def segment_walking_events(
    marker_dict: Dict,
    leg: str = "l",
    lowpass_cutoff_frequency: float = 6.0,
) -> Dict:
    """Segment heel-strike (HS) and toe-off (TO) events from marker trajectories."""
    time = marker_dict["time"]
    markers = {
        k: lowPassFilter(time, v, lowpass_cutoff_frequency)
        for k, v in marker_dict["markers"].items()
    }
    r_calc = _get_first_marker(markers, ["r_calc_study", "r_calc"])
    r_toe = _get_first_marker(markers, ["r_toe_study", "r_toe"])
    l_calc = _get_first_marker(markers, ["L_calc_study", "L_calc", "l_calc"])
    l_toe = _get_first_marker(markers, ["L_toe_study", "L_toe", "l_toe"])
    r_psis = _get_first_marker(markers, ["r.PSIS_study_offsetRemoved", "r.PSIS_study", "r.PSIS", "r_PSIS"])
    l_psis = _get_first_marker(markers, ["L.PSIS_study_offsetRemoved", "L.PSIS_study", "L.PSIS", "l_PSIS"])
    r_asis = _get_first_marker(markers, ["r.ASIS_study_offsetRemoved", "r.ASIS_study", "r.ASIS", "r_ASIS"])
    l_asis = _get_first_marker(markers, ["L.ASIS_study_offsetRemoved", "L.ASIS_study", "L.ASIS", "l_ASIS"])

    mid_dir = 0.5 * (r_asis + l_asis) - 0.5 * (r_psis + l_psis)
    mid_dir_floor = mid_dir.copy()
    mid_dir_floor[:, 1] = 0.0
    mid_dir_floor /= np.maximum(np.linalg.norm(mid_dir_floor, axis=1, keepdims=True), 1e-8)

    r_calc_x = np.einsum("ij,ij->i", mid_dir_floor, r_calc - r_psis)
    l_calc_x = np.einsum("ij,ij->i", mid_dir_floor, l_calc - l_psis)
    r_toe_x = np.einsum("ij,ij->i", mid_dir_floor, r_toe - r_psis)
    l_toe_x = np.einsum("ij,ij->i", mid_dir_floor, l_toe - l_psis)

    rHS = lHS = rTO = lTO = np.array([], dtype=int)
    for prom in [0.3, 0.25, 0.2, 0.15]:
        rHS, _ = find_peaks(r_calc_x, prominence=prom)
        lHS, _ = find_peaks(l_calc_x, prominence=prom)
        rTO, _ = find_peaks(-r_toe_x, prominence=prom)
        lTO, _ = find_peaks(-l_toe_x, prominence=prom)
        if detect_correct_order(rHS, rTO, lHS, lTO):
            break

    if leg == "l":
        hsIps, toIps, hsCont, toCont = lHS, lTO, rHS, rTO
    else:
        hsIps, toIps, hsCont, toCont = rHS, rTO, lHS, lTO

    return {
        "hsIps": hsIps,
        "toIps": toIps,
        "hsCont": hsCont,
        "toCont": toCont,
        "ipsilateralLeg": leg,
        "time": time,
    }


def process_gait_data(
    trc_path: str,
    leg: str = "l",
    lowpass_cutoff_frequency: float = 6.0,
):
    """Load TRC markers, segment gait events, and return binary stance masks."""
    marker_dict = trc_2_dict(trc_path, to_meters=True)
    gait_events = segment_walking_events(
        marker_dict, leg=leg, lowpass_cutoff_frequency=lowpass_cutoff_frequency
    )
    n_frames = len(marker_dict["time"])
    mask_ips, mask_cont = create_binary_masks_from_gait_events(gait_events, n_frames)
    return mask_ips, mask_cont, gait_events, marker_dict, marker_dict["time"]
