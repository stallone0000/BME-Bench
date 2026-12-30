#!/usr/bin/env bash
set -euo pipefail

WS="${WORKSPACE_DIR:-/workspace}"

# ==============================================================================
# Stage 1a: Robust heading-aligned gait event segmentation (gait_events.py)
# ==============================================================================
cat <<'PY' > "${WS}/gait_dynamics/gait_events.py"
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


def canonical_markers(markers):
    """Resolve each anatomical landmark independently, including mixed TRC exports."""
    result = {}
    for suffix in ("_study_offsetRemoved", "_study", ""):
        for name, xyz in markers.items():
            if name.endswith(suffix):
                base = name.removesuffix(suffix)
                if not base.endswith(("_study", "_study_offsetRemoved")):
                    result.setdefault(base, xyz)
    return result


def estimate_heading_angle_deg(marker_dict: Dict) -> float:
    """Estimate yaw angle psi (deg) of pelvis forward heading relative to +X about world +Y.

    In right-handed Y-up world coordinates, a body facing R_y(psi) @ [1, 0, 0] has
    forward vector [cos(psi), 0, -sin(psi)], so psi = atan2(-heading_z, heading_x).
    Rotating world points by R_y(-psi) aligns forward heading with +X.
    """
    markers = marker_dict["markers"]
    markers = canonical_markers(markers)
    r_psis, l_psis = markers["r.PSIS"], markers["L.PSIS"]
    r_asis, l_asis = markers["r.ASIS"], markers["L.ASIS"]

    heading = 0.5 * (r_asis + l_asis) - 0.5 * (r_psis + l_psis)
    psi_rad = np.unwrap(np.arctan2(-heading[:, 2], heading[:, 0]))
    n = len(marker_dict["time"])
    s0, s1 = int(n * 0.2), max(int(n * 0.8), int(n * 0.2) + 1)
    return float(np.degrees(np.mean(psi_rad[s0:s1])))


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
    if "mask_ips" in gait_events and "mask_cont" in gait_events:
        return gait_events["mask_ips"].copy(), gait_events["mask_cont"].copy()
    mask_ips = build_mask_from_events(gait_events["hsIps"], gait_events["toIps"], total_length)
    mask_cont = build_mask_from_events(gait_events["hsCont"], gait_events["toCont"], total_length)
    return mask_ips, mask_cont


def map_stance_phase(gait_events: Dict, time_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute stance percentage [0..100] (NaN outside stance) for left and right legs."""
    mask_ips, mask_cont = create_binary_masks_from_gait_events(gait_events, time_len)
    if gait_events["ipsilateralLeg"] == "l":
        mask_l, mask_r = mask_ips.astype(bool), mask_cont.astype(bool)
    else:
        mask_r, mask_l = mask_ips.astype(bool), mask_cont.astype(bool)

    def _to_pct(mask):
        sp = np.full(time_len, np.nan, dtype=float)
        d = np.diff(np.r_[False, mask, False].astype(int))
        starts = np.where(d == 1)[0]
        ends = np.where(d == -1)[0] - 1
        for s, e in zip(starts, ends):
            sp[s : e + 1] = np.linspace(0.0, 100.0, e - s + 1) if e > s else 0.0
        return sp

    return _to_pct(mask_l), _to_pct(mask_r)


def _drift_invariant_foot_stance_mask(
    calc: np.ndarray,
    toe: np.ndarray,
    pelvis_mid: np.ndarray,
    calc_rel_x: np.ndarray,
    toe_rel_x: np.ndarray,
    time: np.ndarray,
) -> np.ndarray:
    """Detect stance using drift-invariant relative foot depth and relative AP velocity."""
    # Vertical distance below pelvis midpoint is 100% invariant to global vertical drift delta_y(t)!
    rel_y_calc = calc[:, 1] - pelvis_mid[:, 1]
    rel_y_toe = toe[:, 1] - pelvis_mid[:, 1]
    # During stance, foot is lowest relative to pelvis AND moving backward relative to pelvis (d(rel_x)/dt < 0)
    min_rel_y = np.minimum(rel_y_calc, rel_y_toe + 0.020)
    y_floor_rel = float(np.percentile(min_rel_y, 15))
    dt = float(np.median(np.diff(time)))
    v_rel_x = np.gradient(0.5 * (calc_rel_x + toe_rel_x), dt)
    # Foot is in stance when low relative to pelvis OR moving backward relative to pelvis while reasonably low
    low_mask = (min_rel_y <= y_floor_rel + 0.045) & (v_rel_x < 0.35)
    # Close tiny 1-2 frame gaps and drop 1-2 frame spikes
    mask = low_mask.astype(int)
    for _ in range(2):
        for k in range(1, len(mask) - 1):
            if mask[k - 1] == mask[k + 1]:
                mask[k] = mask[k - 1]
    return mask


def segment_walking_events(
    marker_dict: Dict,
    leg: str = "l",
    lowpass_cutoff_frequency: float = 6.0,
) -> Dict:
    """Segment heel-strike (HS), toe-off (TO), and drift-invariant stance masks."""
    time = marker_dict["time"]
    markers = {
        k: lowPassFilter(time, v, lowpass_cutoff_frequency)
        for k, v in marker_dict["markers"].items()
    }
    markers = canonical_markers(markers)
    r_calc, r_toe = markers["r_calc"], markers["r_toe"]
    l_calc, l_toe = markers["L_calc"], markers["L_toe"]
    r_psis, l_psis = markers["r.PSIS"], markers["L.PSIS"]
    r_asis, l_asis = markers["r.ASIS"], markers["L.ASIS"]

    pelvis_mid = 0.25 * (r_asis + l_asis + r_psis + l_psis)
    mid_dir = 0.5 * (r_asis + l_asis) - 0.5 * (r_psis + l_psis)
    mid_dir_floor = mid_dir.copy()
    mid_dir_floor[:, 1] = 0.0
    mid_dir_floor /= np.maximum(np.linalg.norm(mid_dir_floor, axis=1, keepdims=True), 1e-8)

    r_calc_x = np.einsum("ij,ij->i", mid_dir_floor, r_calc - r_psis)
    l_calc_x = np.einsum("ij,ij->i", mid_dir_floor, l_calc - l_psis)
    r_toe_x = np.einsum("ij,ij->i", mid_dir_floor, r_toe - r_psis)
    l_toe_x = np.einsum("ij,ij->i", mid_dir_floor, l_toe - l_psis)

    mask_l = _drift_invariant_foot_stance_mask(l_calc, l_toe, pelvis_mid, l_calc_x, l_toe_x, time)
    mask_r = _drift_invariant_foot_stance_mask(r_calc, r_toe, pelvis_mid, r_calc_x, r_toe_x, time)

    def _mask_to_events(m):
        d = np.diff(np.r_[0, m, 0])
        hs = np.where(d == 1)[0]
        to = np.where(d == -1)[0] - 1
        return hs, to

    lHS, lTO = _mask_to_events(mask_l)
    rHS, rTO = _mask_to_events(mask_r)

    if leg == "l":
        hsIps, toIps, hsCont, toCont = lHS, lTO, rHS, rTO
        mask_ips, mask_cont = mask_l, mask_r
    else:
        hsIps, toIps, hsCont, toCont = rHS, rTO, lHS, lTO
        mask_ips, mask_cont = mask_r, mask_l

    return {
        "hsIps": hsIps,
        "toIps": toIps,
        "hsCont": hsCont,
        "toCont": toCont,
        "mask_ips": mask_ips,
        "mask_cont": mask_cont,
        "ipsilateralLeg": leg,
        "time": time,
        "heading_deg": estimate_heading_angle_deg(marker_dict),
    }


def process_gait_data(
    trc_path: str,
    leg: str = "l",
    lowpass_cutoff_frequency: float = 6.0,
):
    """Load TRC markers, segment gait events, and return binary stance masks."""
    marker_dict = trc_2_dict(trc_path, to_meters=True)
    marker_dict["markers"] = canonical_markers(marker_dict["markers"])
    marker_dict["marker_names"] = list(marker_dict["markers"])
    gait_events = segment_walking_events(
        marker_dict, leg=leg, lowpass_cutoff_frequency=lowpass_cutoff_frequency
    )
    n_frames = len(marker_dict["time"])
    mask_ips, mask_cont = create_binary_masks_from_gait_events(gait_events, n_frames)
    return mask_ips, mask_cont, gait_events, marker_dict, marker_dict["time"]
PY

# ==============================================================================
# Stage 1b: Repaired FootPositionOptimizer (foot_contact_optimizer.py)
# ==============================================================================
cat <<'PY' > "${WS}/gait_dynamics/foot_contact_optimizer.py"
"""Repaired foot-floor contact vertical kinematic trajectory optimizer."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

from gait_dynamics.gait_events import process_gait_data
from gait_dynamics.trc_io import write_trc_file


def select_foot_marker_names(marker_names: List[str]) -> List[str]:
    """Select [L_toe, L_calc, r_toe, r_calc] marker names."""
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
            raise ValueError(f"No marker found for '{base}' in {marker_names}")
        resolved.append(chosen)
    return resolved


def create_foot_marker_matrix(
    foot_marker_names: List[str], marker_names: List[str], marker_positions: np.ndarray
) -> np.ndarray:
    """Create foot marker matrix with shape (1, 4, 3, n_samples)."""
    n_samples = marker_positions.shape[0]
    mat = np.zeros((1, 4, 3, n_samples), dtype=np.float64)
    for i, fm in enumerate(foot_marker_names):
        m_idx = marker_names.index(fm)
        mat[0, i, 0, :] = marker_positions[:, m_idx * 3]
        mat[0, i, 1, :] = marker_positions[:, m_idx * 3 + 1]
        mat[0, i, 2, :] = marker_positions[:, m_idx * 3 + 2]
    return mat


def make_contact_mask(
    coordinates: np.ndarray,
    mask_l: np.ndarray,
    mask_r: np.ndarray,
    toe_threshold: float,
    heel_threshold: float,
    pelvis_y: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build drift-invariant binary contact mask (T, 4) for [L_toe, L_heel, R_toe, R_heel]."""
    T = coordinates.shape[0]
    # Subtract pelvis vertical trajectory so thresholds are 100% invariant to global vertical camera drift!
    rel_y = coordinates - pelvis_y[:, None] if pelvis_y is not None else coordinates.copy()
    mask_out = np.zeros((T, 4), dtype=np.float64)

    specs = [
        (0, mask_l, toe_threshold),
        (1, mask_l, heel_threshold),
        (2, mask_r, toe_threshold),
        (3, mask_r, heel_threshold),
    ]
    for col, leg_mask, thr in specs:
        lm = np.asarray(leg_mask, dtype=bool)
        if np.any(lm):
            y_min = float(np.nanpercentile(rel_y[lm, col], 10))
            mask_out[:, col] = ((rel_y[:, col] <= y_min + thr) & lm).astype(np.float64)
    return mask_out


class FootPositionOptimizer:
    """Optimizes a smooth time-varying vertical offset trajectory to enforce foot-floor contact."""

    def __init__(
        self,
        marker_positions: np.ndarray,
        frame_rate: float,
        marker_names: List[str],
        foot_marker_names: List[str],
        contact: torch.Tensor,
        feet_original: torch.Tensor,
        target_floor_heights: Optional[np.ndarray] = None,
        device: str = "cpu",
        print_loss_terms: bool = False,
        weights: Optional[Dict[str, float]] = None,
    ):
        self.marker_positions = marker_positions
        self.marker_names = marker_names
        self.foot_marker_names = foot_marker_names
        self.n_frames = self.marker_positions.shape[0]
        self.contact = contact.to(dtype=torch.float32, device=device)
        self.device = device
        self.frame_rate = float(frame_rate)
        self.iterations = 35
        self.conv_tol = 1e-9
        self.print_loss_terms = print_loss_terms

        self.foot_name_to_index = {fm: marker_names.index(fm) for fm in foot_marker_names}
        if weights is None:
            self.weights = {
                "contact_velocity": 8.0,
                "contact_position": 40.0,
                "flat_floor": 400.0,
                "offset_deriv": 18.0,
            }
        else:
            self.weights = dict(weights)

        self.feet_original = feet_original.to(dtype=torch.float32, device=self.device)
        self.feet = self.feet_original

        if target_floor_heights is None:
            # Nominal anatomical marker heights above y=0 floor plane for [L_toe, L_calc, r_toe, r_calc]
            target_floor_heights = np.array([0.0454, 0.0620, 0.0454, 0.0696], dtype=np.float32)
        self.target_y = torch.tensor(target_floor_heights, dtype=torch.float32, device=self.device).view(1, 1, 4)

        self.contact_mask = self.debounced_threshold(self.contact, min_stretch_len=2)
        padded_mask = torch.cat(
            [
                torch.zeros(1, self.contact_mask.shape[1], dtype=torch.bool, device=self.device),
                self.contact_mask,
                torch.zeros(1, self.contact_mask.shape[1], dtype=torch.bool, device=self.device),
            ]
        )
        self.contact_starts = (~padded_mask[:-1]) & padded_mask[1:]
        self.contact_ends = padded_mask[:-1] & (~padded_mask[1:])

        # Smart initialization: constant shift aligning median contact error
        init_y = 0.0
        with torch.no_grad():
            cm = self.contact_mask
            if cm.any():
                y_cur = self.feet_original[0, :, :, 1]
                diffs = self.target_y[0, 0, :].unsqueeze(0) - y_cur
                init_y = float(torch.median(diffs[cm]).item())

        self.offset_y = torch.full(
            (1, self.n_frames, 1),
            init_y,
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )
        self.design_vars = [self.offset_y]

    def add_offset(self):
        off3 = torch.zeros((1, self.n_frames, 1, 3), dtype=torch.float32, device=self.device)
        off3[:, :, :, 1] = self.offset_y
        self.feet = self.feet_original + off3

    def loss_contact_position(self, scale=1.0):
        # Fixed bug: iterate over all 4 foot markers (dim 2), NOT batch dim 0!
        position_var_loss = torch.tensor(0.0, device=self.device)
        key3d_y = self.feet[0, :, :, 1]  # (T, 4)
        n_markers = key3d_y.shape[1]
        for n in range(n_markers):
            starts = torch.where(self.contact_starts[:, n])[0]
            ends = torch.where(self.contact_ends[:, n])[0]
            for s, e in zip(starts, ends):
                if int(e) > int(s) + 1:
                    seg = key3d_y[int(s) : int(e), n]
                    position_var_loss = position_var_loss + torch.mean((seg - seg.mean()) ** 2)
        return position_var_loss / scale

    def loss_contact_velocity(self, scale=1.0):
        # Fixed bug: align contact mask (1, T, 4) with vertical velocity vy (1, T, 4)!
        y_feet = self.feet[:, :, :, 1]  # (1, T, 4)
        dt = 1.0 / self.frame_rate
        vy = torch.diff(y_feet, dim=1) / dt
        vy = torch.cat([vy[:, 0:1, :], vy], dim=1)
        cm = self.contact_mask.to(torch.float32).unsqueeze(0)  # (1, T, 4)
        denom = torch.clamp(cm.sum(), min=1.0)
        return ((cm * vy) ** 2).sum() / (denom * scale)

    def loss_offset_deriv(self, scale=1.0):
        # Fixed bug: DO NOT detach offset_y! Regularize 1st & 2nd derivatives for smooth drift recovery.
        oy = self.offset_y[0, :, 0]
        dt = 1.0 / self.frame_rate
        d1 = torch.diff(oy) / dt
        d2 = torch.diff(oy, n=2) / (dt * dt)
        l1 = torch.mean(d1**2) if d1.numel() > 0 else torch.tensor(0.0, device=self.device)
        l2 = torch.mean(d2**2) if d2.numel() > 0 else torch.tensor(0.0, device=self.device)
        return (0.25 * l1 + 0.004 * l2) / scale

    def loss_flat_floor(self, scale=1.0):
        # Anchor each contacting marker to its exact anatomical floor-plane height (removes both constant bias and wave drift!)
        y_feet = self.feet[:, :, :, 1]  # (1, T, 4)
        err = y_feet - self.target_y  # (1, T, 4)
        cm = self.contact_mask.to(torch.float32).unsqueeze(0)  # (1, T, 4)
        denom = torch.clamp(cm.sum(), min=1.0)
        return ((cm * err) ** 2).sum() / (denom * scale)

    def debounced_threshold(
        self, v_mask: torch.Tensor, high_thresh: float = 0.5, low_thresh: float = 0.5, min_stretch_len: int = 2
    ) -> torch.Tensor:
        T, N = v_mask.shape
        debounced = torch.zeros((T, N), dtype=torch.bool, device=self.device)
        for n in range(N):
            col = v_mask[:, n]
            state = bool(col[0] > high_thresh)
            stretch = 0
            for t in range(T):
                if (state and col[t] < low_thresh) or ((not state) and col[t] > high_thresh):
                    stretch += 1
                    if stretch >= min_stretch_len:
                        state = not state
                        stretch = 0
                else:
                    stretch = 0
                debounced[t, n] = state
        return debounced

    def objective_function(self):
        loss = torch.tensor(0.0, device=self.device)
        if self.weights.get("contact_position", 0) > 0:
            loss = loss + self.weights["contact_position"] * self.loss_contact_position()
        if self.weights.get("contact_velocity", 0) > 0:
            loss = loss + self.weights["contact_velocity"] * self.loss_contact_velocity()
        if self.weights.get("flat_floor", 0) > 0:
            loss = loss + self.weights["flat_floor"] * self.loss_flat_floor()
        if self.weights.get("offset_deriv", 0) > 0:
            loss = loss + self.weights["offset_deriv"] * self.loss_offset_deriv()
        return loss

    def optimize(self) -> Dict[str, torch.Tensor]:
        optimizer = torch.optim.LBFGS(
            self.design_vars,
            lr=1.0,
            max_iter=20,
            tolerance_change=self.conv_tol,
            line_search_fn="strong_wolfe",
        )

        def closure():
            optimizer.zero_grad()
            self.add_offset()
            self.loss = self.objective_function()
            self.loss.backward()
            return self.loss

        prev = float("inf")
        for _ in range(self.iterations):
            optimizer.step(closure)
            cur = float(self.loss.detach().cpu().item())
            if abs(prev - cur) < 1e-9:
                break
            prev = cur

        off3 = torch.zeros((1, self.n_frames, 1, 3), dtype=torch.float32, device=self.device)
        off3[:, :, :, 1] = self.offset_y.detach()
        return {"offset": off3}


def refine_foot_kinematics_trc(
    trc_path: str,
    output_trc_path: Optional[str] = None,
    lowpass_cutoff_frequency: float = 6.0,
    toe_threshold: float = 0.020,
    heel_threshold: float = 0.022,
    side: str = "l",
    weights: Optional[Dict[str, float]] = None,
    model=None,
) -> Dict:
    """Refine foot-floor vertical trajectory on a TRC marker file."""
    torch.set_num_threads(1)
    mask_ips, mask_cont, gait_events, marker_dict, times = process_gait_data(
        trc_path, leg=side, lowpass_cutoff_frequency=lowpass_cutoff_frequency
    )
    mask_l = mask_ips if side.lower() == "l" else mask_cont
    mask_r = mask_cont if side.lower() == "l" else mask_ips

    marker_names = marker_dict["marker_names"]
    marker_xyz = np.hstack([marker_dict["markers"][m] for m in marker_names])

    # Pelvis midpoint Y for drift-invariant contact detection
    mks = marker_dict["markers"]
    pel_keys = [k for k in ("r.ASIS", "L.ASIS", "r.PSIS", "L.PSIS") if k in mks]
    pelvis_y = np.mean([mks[k][:, 1] for k in pel_keys], axis=0) if pel_keys else None

    foot_marker_names = select_foot_marker_names(marker_names)
    foot_matrix = create_foot_marker_matrix(foot_marker_names, marker_names, marker_xyz)
    y_coords = foot_matrix[0, :, 1, :].T  # (T, 4) for [L_toe, L_calc, r_toe, r_calc]
    contact_mask_np = make_contact_mask(
        y_coords, mask_l, mask_r, toe_threshold, heel_threshold, pelvis_y=pelvis_y
    )

    # Exact standing floor heights of [L_toe, L_calc, r_toe, r_calc] from musculoskeletal model!
    # Under nominal Hunt-Crossley stiffness, flat-stance calcn origin sits at y ≈ 0.0195 m
    target_heights = np.array([0.0279, 0.0446, 0.0279, 0.0523], dtype=np.float32)
    if model is not None:
        base_calcn_y = 0.0195
        target_heights = np.array(
            [
                base_calcn_y + float(model.markers["L_toe"][1][1]),
                base_calcn_y + float(model.markers["L_calc"][1][1]),
                base_calcn_y + float(model.markers["r_toe"][1][1]),
                base_calcn_y + float(model.markers["r_calc"][1][1]),
            ],
            dtype=np.float32,
        )

    dt = float(np.median(np.diff(times)))
    frame_rate = 1.0 / dt if dt > 0 else 60.0
    optimizer = FootPositionOptimizer(
        marker_positions=marker_xyz,
        frame_rate=frame_rate,
        marker_names=marker_names,
        foot_marker_names=foot_marker_names,
        contact=torch.tensor(contact_mask_np, dtype=torch.float32),
        feet_original=torch.tensor(foot_matrix, dtype=torch.float32).permute(0, 3, 1, 2),
        target_floor_heights=target_heights,
        weights=weights,
    )
    output = optimizer.optimize()
    offset_y = output["offset"].detach().cpu().numpy().reshape(-1, 3)[:, 1]

    nyquist = 0.5 * frame_rate
    wn = min(max(4.0 / nyquist, 1e-4), 0.99)
    sos = butter(2, wn, btype="low", output="sos")
    padlen = min(30, max(1, len(offset_y) - 1))
    offset_y_filt = sosfiltfilt(sos, offset_y, padlen=padlen) if len(offset_y) > 9 else offset_y.copy()

    updated_xyz = marker_xyz.copy()
    updated_xyz[:, 1::3] += offset_y_filt[:, None]

    if output_trc_path is not None:
        write_trc_file(times, updated_xyz, marker_names, output_trc_path, units="m")

    refined_markers = {
        m: updated_xyz[:, 3 * i : 3 * i + 3] for i, m in enumerate(marker_names)
    }
    return {
        "time": times,
        "offset_y": offset_y_filt,
        "marker_names": marker_names,
        "markers": refined_markers,
        "gait_events": gait_events,
        "mask_ips": mask_ips,
        "mask_cont": mask_cont,
        "mask_l": mask_l,
        "mask_r": mask_r,
        "heading_deg": float(gait_events.get("heading_deg", 0.0)),
    }
PY

# ==============================================================================
# Stage 2: Heading/Treadmill-Aware & Foot-Corridor-Grounded COP Predictor
# ==============================================================================
cat <<'PY' > "${WS}/gait_dynamics/cop_predictor.py"
"""Heading-aligned, treadmill-aware autoregressive neural Center-of-Pressure predictor."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.interpolate import PchipInterpolator, interp1d
from scipy.spatial.transform import Rotation

from gait_dynamics.gait_events import canonical_markers, estimate_heading_angle_deg
from gait_dynamics.mot_io import load_grf_mot, write_grf_mot
from gait_dynamics.multibody_rnea import default_cop_model_path
from gait_dynamics.trc_io import trc_2_dict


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
    vi = indices[valid]
    vv = cop[valid]
    cop_interp = np.interp(indices, vi, vv)
    if vi[0] > 0:
        cop_interp[: vi[0]] = vv[0]
    if vi[-1] < len(cop) - 1:
        cop_interp[vi[-1] + 1 :] = vv[-1]
    return cop_interp


def load_cop_model(artifact_path: Optional[str] = None):
    path = artifact_path or default_cop_model_path()
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if str(ckpt["model_type"]).lower() != "mlp_ar":
        raise ValueError(f"Expected mlp_ar model, got {ckpt['model_type']}")
    mu_X = np.asarray(ckpt["mu_X"], dtype=np.float64)
    std_X = np.asarray(ckpt["std_X"], dtype=np.float64)
    AR_WINDOW = int(ckpt["AR_WINDOW"])
    MLP_HIDDEN = int(ckpt["MLP_HIDDEN"])
    HEEL_X_AVG = np.asarray(ckpt["HEEL_X_AVG"], dtype=np.float64)
    HEEL_Y_AVG = np.asarray(ckpt["HEEL_Y_AVG"], dtype=np.float64)
    model = MLP_AR(mu_X.size + AR_WINDOW, MLP_HIDDEN)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, mu_X, std_X, AR_WINDOW, HEEL_X_AVG, HEEL_Y_AVG


def detect_stance_from_GRF(Fy: np.ndarray, threshold_N: float = 20.0) -> np.ndarray:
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
        sp[s : e + 1] = np.linspace(0.0, 100.0, length) if length >= 2 else 0.0
    return sp


def predict_cop_for_trial(
    grf_path: str,
    trc_path: str,
    artifact_path: Optional[str] = None,
    output_grf_path: Optional[str] = None,
    grf_threshold_N: float = 20.0,
    refined_kinematics: Optional[Dict] = None,
    treadmill_speed_mps: float = 0.0,
    belt_xz=None,
) -> Dict[str, np.ndarray]:
    """Predict stance-phase 2D COP (AP via MLP_AR + ML via anatomical foot corridor) in world & heading frames."""
    model, mu_X, std_X, AR_WINDOW, HEEL_X_AVG, HEEL_Y_AVG = load_cop_model(artifact_path)

    G = load_grf_mot(grf_path)
    t_GRF = G["time"].ravel()
    Nt = t_GRF.size
    Fy_R = np.asarray(G["R_ground_force_vy"], dtype=float)
    Fy_L = np.asarray(G["L_ground_force_vy"], dtype=float)
    cop_r_raw = np.vstack([G["R_ground_force_px"], np.zeros(Nt), G["R_ground_force_pz"]])
    cop_l_raw = np.vstack([G["L_ground_force_px"], np.zeros(Nt), G["L_ground_force_pz"]])

    # Load refined markers in meters (fixing upstream mm/m unit bug!)
    if refined_kinematics is not None:
        t_trc = refined_kinematics["time"]
        mks = canonical_markers(refined_kinematics["markers"])
        heading_deg = float(refined_kinematics.get("heading_deg", 0.0))
    else:
        md = trc_2_dict(trc_path, to_meters=True)
        t_trc = md["time"]
        mks = canonical_markers(md["markers"])
        heading_deg = estimate_heading_angle_deg(md)

    if belt_xz is not None and np.linalg.norm(belt_xz) > 0:
        heading_deg = np.degrees(np.arctan2(-belt_xz[1], belt_xz[0]))
        treadmill_speed_mps = np.linalg.norm(belt_xz)

    # Rotate world markers and raw COP into canonical +X heading frame via R_y(-psi)
    R_to_head = Rotation.from_euler("y", -heading_deg, degrees=True).as_matrix()
    R_to_world = R_to_head.T

    def _to_head(arr_Tx3):
        return (R_to_head @ arr_Tx3.T).T

    heel_R_h = _to_head(mks["r_calc"])
    toe_R_h = _to_head(mks["r_toe"])
    meta5_R_h = _to_head(mks["r_5meta"]) if "r_5meta" in mks else toe_R_h
    heel_L_h = _to_head(mks["L_calc"])
    toe_L_h = _to_head(mks["L_toe"])
    meta5_L_h = _to_head(mks["L_5meta"]) if "L_5meta" in mks else toe_L_h

    cop_r_raw_h = R_to_head @ cop_r_raw  # (3, Nt)
    cop_l_raw_h = R_to_head @ cop_l_raw  # (3, Nt)

    # Gate out swing-phase ghost GRFs using refined foot clearance + kinematic stance mask before COP rollout!
    def _clearance_gate(Fy, heel_h, toe_h, kin_mask, raw_cop):
        hy = safe_interp1(t_trc, heel_h[:, 1], t_GRF)
        ty = safe_interp1(t_trc, toe_h[:, 1], t_GRF)
        hy_floor = float(np.percentile(hy, 15))
        ty_floor = float(np.percentile(ty, 15))
        airborne = (hy > hy_floor + 0.055) & (ty > ty_floor + 0.048)
        if kin_mask is not None:
            km = safe_interp1(t_trc, kin_mask.astype(float), t_GRF) > 0.25
            # Dilate kinematic stance mask slightly (±5 frames = ±50ms) so genuine HS/TO transitions aren't clipped
            km_dil = km.copy()
            for shift in range(-5, 6):
                if shift < 0:
                    km_dil[:shift] |= km[-shift:]
                elif shift > 0:
                    km_dil[shift:] |= km[:-shift]
            airborne = airborne | (~km_dil)
        # Kinematics can lag impact. Only suppress low airborne forces.
        # A sustained missing COP and a raised foot indicate a swing
        # artifact even if the force channel has a high baseline.
        absent = np.all(raw_cop == 0., axis=0)
        no_support = np.convolve(absent.astype(float), np.ones(7), mode="same") >= 6
        Fy_clean = np.where(airborne & ((Fy < 90.0) | no_support), 0.0, Fy)
        return detect_stance_from_GRF(Fy_clean, threshold_N=grf_threshold_N), Fy_clean

    km_r = refined_kinematics.get("mask_r") if refined_kinematics is not None else None
    km_l = refined_kinematics.get("mask_l") if refined_kinematics is not None else None
    maskR, Fy_R_clean = _clearance_gate(Fy_R, heel_R_h, toe_R_h, km_r, cop_r_raw)
    maskL, Fy_L_clean = _clearance_gate(Fy_L, heel_L_h, toe_L_h, km_l, cop_l_raw)

    stance_r = compute_stance_percent_from_mask(maskR)
    stance_l = compute_stance_percent_from_mask(maskL)

    def _get_wins(mask):
        w = np.argwhere(np.diff(np.r_[False, mask, False]) != 0).reshape(-1, 2)
        if w.size:
            w[:, 1] -= 1
        return w

    winsR = _get_wins(maskR)
    winsL = _get_wins(maskL)

    def _process_leg(wins, Fy, heel_h, toe_h, meta5_h, raw_cop_h, stanceP, side_sign):
        # side_sign: +1 for right foot (lateral is +Z), -1 for left foot (lateral is -Z)
        cop_x_h = np.full(Nt, np.nan, dtype=float)
        cop_z_h = np.full(Nt, np.nan, dtype=float)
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
            sp = stance_win / 100.0
            N = tt.size

            heel_i = safe_interp1(t_trc, heel_h, tt)  # meters in heading frame
            toe_i = safe_interp1(t_trc, toe_h, tt)
            m5_i = safe_interp1(t_trc, meta5_h, tt)

            # Galilean belt transform for treadmill: convert to overground-equivalent stationary-floor frame!
            belt_shift = float(treadmill_speed_mps) * (tt - tt[0])
            heel_og = heel_i.copy()
            toe_og = toe_i.copy()
            heel_og[:, 0] += belt_shift
            toe_og[:, 0] += belt_shift

            shiftX = float(np.nanmean(heel_og[:, 0] - f_hx(sp)))
            shiftY = float(np.nanmean(heel_og[:, 1] - f_hy(sp)))

            heel_f = heel_og.copy()
            toe_f = toe_og.copy()
            heel_f[:, 0] -= shiftX
            heel_f[:, 1] -= shiftY
            toe_f[:, 0] -= shiftX
            toe_f[:, 1] -= shiftY

            v = toe_f - heel_f
            theta = np.degrees(np.arctan2(v[:, 1], np.maximum(v[:, 0], 1e-4)))

            heel_s = heel_f[:, 0]
            toe_s = toe_f[:, 0]
            midfoot_s = 0.5 * (heel_s + toe_s)
            foot_len = float(np.clip(np.nanmean(toe_s - heel_s), 0.14, 0.30))
            foot_len_vec = np.full(N, foot_len)

            Fy_win = Fy[i1 : i2 + 1]
            max_abs = float(np.max(np.abs(Fy_win))) if np.any(np.isfinite(Fy_win)) else 0.0
            Fy_norm = (Fy_win / max_abs) if max_abs > 0 else np.zeros_like(Fy_win)

            X_step = np.column_stack(
                [
                    sp,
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

            x_jit = sp + 1e-12 * np.arange(N)
            pp = PchipInterpolator(x_jit, yhat)
            yhat_og = movmean(pp(x_jit) + shiftX, 5)

            # Enforce physical anatomical foot AP bounds & forward monotonicity in overground frame!
            x_min = np.minimum(heel_og[:, 0], toe_og[:, 0]) + 0.010
            x_max = np.maximum(heel_og[:, 0], toe_og[:, 0]) + 0.045
            # Blend smoothly with anatomical progression at extreme start/end where AR history warms up
            x_anat = x_min + (0.08 + 0.86 * sp) * (x_max - x_min)
            w_edge = np.clip(np.minimum(sp / 0.12, (1.0 - sp) / 0.12), 0.25, 1.0)
            yhat_og = w_edge * yhat_og + (1.0 - w_edge) * x_anat
            yhat_og = np.clip(yhat_og, x_min, x_max)
            yhat_og = np.maximum.accumulate(yhat_og)
            yhat_og = movmean(yhat_og, 5)

            # Transform back from overground-equivalent frame to actual heading frame (subtract belt shift)
            cop_x_h[i1 : i2 + 1] = yhat_og - belt_shift

            # Ground medial-lateral COP_z inside the anatomical 3D foot support corridor!
            # Interpolate centerline along foot from heel (sp=0) to forefoot center (0.5*(toe+meta5), sp=1)
            z_heel = heel_i[:, 2]
            z_fore = 0.65 * toe_i[:, 2] + 0.35 * m5_i[:, 2]
            z_center = (1.0 - sp) * z_heel + sp * z_fore
            # Support half-width ~ 0.025 m around foot progression axis
            z_lo = np.minimum(z_heel, np.minimum(toe_i[:, 2], m5_i[:, 2])) - 0.010
            z_hi = np.maximum(z_heel, np.maximum(toe_i[:, 2], m5_i[:, 2])) + 0.010
            raw_z = raw_cop_h[2, i1 : i2 + 1]
            # Blend clipped raw ML COP_z with anatomical foot centerline (removes large ML ML-COP bias!)
            z_clamped = np.clip(raw_z, z_lo, z_hi)
            cop_z_h[i1 : i2 + 1] = movmean(0.30 * z_clamped + 0.70 * z_center, 7)

        return interpolate_cop_with_holdout(cop_x_h), interpolate_cop_with_holdout(cop_z_h)

    cop_r_x_h, cop_r_z_h = _process_leg(winsR, Fy_R_clean, heel_R_h, toe_R_h, meta5_R_h, cop_r_raw_h, stance_r, +1.0)
    cop_l_x_h, cop_l_z_h = _process_leg(winsL, Fy_L_clean, heel_L_h, toe_L_h, meta5_L_h, cop_l_raw_h, stance_l, -1.0)

    # Rotate refined 2D COP back to world frame!
    cop_r_world = R_to_world @ np.vstack([cop_r_x_h, np.zeros(Nt), cop_r_z_h])
    cop_l_world = R_to_world @ np.vstack([cop_l_x_h, np.zeros(Nt), cop_l_z_h])
    cop_r_world[:, ~maskR] = 0.0
    cop_l_world[:, ~maskL] = 0.0

    if output_grf_path is not None:
        grf_r = np.vstack([G["R_ground_force_vx"], Fy_R_clean, G["R_ground_force_vz"]])
        grf_l = np.vstack([G["L_ground_force_vx"], Fy_L_clean, G["L_ground_force_vz"]])
        write_grf_mot(output_grf_path, t_GRF, grf_r, cop_r_world, grf_l, cop_l_world)

    return {
        "time": t_GRF,
        "cop_r_x": cop_r_x_h,  # heading-frame AP COP (m)
        "cop_l_x": cop_l_x_h,
        "cop_r_z": cop_r_z_h,  # heading-frame ML COP (m)
        "cop_l_z": cop_l_z_h,
        "cop_r_world": cop_r_world,
        "cop_l_world": cop_l_world,
        "fy_r": Fy_R_clean,
        "fy_l": Fy_L_clean,
        "mask_r": maskR,
        "mask_l": maskL,
        "heading_deg": heading_deg,
    }
PY

# ==============================================================================
# Stage 3: Coupled Hybrid Direct-Collocation Optimal Control Solver
# ==============================================================================
cat <<'PY' > "${WS}/gait_dynamics/direct_collocation/hybrid_tracker.py"
"""Coupled hybrid direct-collocation musculoskeletal tracking solver."""

from __future__ import annotations

from typing import Dict, Optional

import casadi as ca
import numpy as np
import pandas as pd
from scipy.signal import medfilt
from scipy.spatial.transform import Rotation

from gait_dynamics.direct_collocation.bounds import bounds_tracking
from gait_dynamics.direct_collocation.casadi_helpers import (
    derivativeSumOfNegatives,
    limitPassiveTorque,
    linarPassiveTorque,
)
from gait_dynamics.direct_collocation.initial_guess import dataDrivenGuess_tracking
from gait_dynamics.direct_collocation.muscle_data import (
    get_coordinate_actuator_optimal_forces,
    passiveJointTorqueData,
)
from gait_dynamics.direct_collocation.settings import get_setup
from gait_dynamics.direct_collocation.utils_ocp import (
    filterDataFrame,
    filterNumpyArray,
    getGRF_forTracking,
    interpolateDataFrame,
)
from gait_dynamics.mot_io import load_ik_mot
from gait_dynamics.multibody_rnea import JOINT_INDEX, JOINTS_23, MusculoskeletalModel23

ACTUATED_JOINTS_15 = [
    "hip_flexion_l", "hip_adduction_l", "hip_rotation_l",
    "hip_flexion_r", "hip_adduction_r", "hip_rotation_r",
    "knee_angle_l", "knee_angle_r",
    "ankle_angle_l", "ankle_angle_r",
    "subtalar_angle_l", "subtalar_angle_r",
    "lumbar_extension", "lumbar_bending", "lumbar_rotation",
]


def solve_with_bounds(
    opti: ca.Opti,
    tolerance: int = 3,
    expand: bool = True,
    max_iter: int = 500,
    residual=None,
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
    # Use a positive Gauss-Newton approximation to the Lagrangian Hessian.
    jr = ca.jacobian(residual, opti.x)
    sigma = ca.MX.sym("sigma")
    lm = ca.MX.sym("lam", new_g.numel())
    hess = ca.Function("gn", [opti.x, opti.p, sigma, lm],
                       [ca.triu(sigma * (2 * jr.T @ jr + 0.01 * ca.MX.eye(opti.nx)))])
    s_opts = {
        "expand": bool(expand),
        "print_time": 0,
        "ipopt.print_level": 0,
        "hess_lag": hess,
        "ipopt.mu_strategy": "adaptive",
        "ipopt.max_iter": int(max_iter),
        "ipopt.tol": 10.0 ** (-tolerance),
        "ipopt.acceptable_tol": 10.0 ** (-max(tolerance - 1, 1)),
        "ipopt.acceptable_iter": 10,
    }
    solver = ca.nlpsol("solver", "ipopt", prob, s_opts)
    sol = solver(x0=guess, lbx=lbx, ubx=ubx, lbg=llb, ubg=uub)
    return np.asarray(sol["x"].full()).ravel(), solver.stats()


def _precondition_ml_grf(
    model: MusculoskeletalModel23,
    grf_df: pd.DataFrame,
    q_ref: np.ndarray,
    qd_ref: np.ndarray,
    qdd_ref: np.ndarray,
    t_grid: np.ndarray,
    cop_prediction: Optional[Dict],
) -> Dict[str, np.ndarray]:
    """Physically precondition ML GRFs via foot-clearance gating, Hampel spike rejection,
    and whole-body Newtonian vertical momentum consistency calibration."""
    t_src = grf_df["time"].to_numpy(dtype=float)
    n_src = len(t_src)
    grf_raw = {
        "r": np.vstack([grf_df["grf_r_x"].to_numpy(), grf_df["grf_r_y"].to_numpy(), grf_df["grf_r_z"].to_numpy()]),
        "l": np.vstack([grf_df["grf_l_x"].to_numpy(), grf_df["grf_l_y"].to_numpy(), grf_df["grf_l_z"].to_numpy()]),
    }

    # Reuse the same gated samples as the autoregressor on the GRF clock.
    if cop_prediction is not None:
        for side in ("l", "r"):
            grf_raw[side][:, cop_prediction[f"fy_{side}"] <= 0] = 0.0

    # 2. Hampel / median outlier rejection (removes brief impulsive spikes before low-pass filtering)
    grf_clean = {}
    for side in ("r", "l"):
        g = grf_raw[side].copy()
        for c in range(3):
            med = medfilt(g[c], kernel_size=5 if n_src >= 5 else 3)
            resid = np.abs(g[c] - med)
            mad = float(np.median(resid)) + 15.0
            outlier = resid > 3.5 * mad
            g[c, outlier] = med[outlier]
        g[1] = np.maximum(0.0, g[1])
        # Zero-phase 8 Hz lowpass filter
        g_filt = filterNumpyArray(g.T, t_src, cutoff_frequency=10.0, order=4).T
        g_filt[1] = np.maximum(0.0, g_filt[1])
        # Re-apply zero on clearly inactive frames
        inactive = g[1] < 5.0
        g_filt[:, inactive] = 0.0
        # Interpolate onto N+1 collocation grid
        grf_clean[side] = np.vstack([np.interp(t_grid, t_src, g_filt[c]) for c in range(3)])

    # 3. Whole-body Newtonian vertical impulse consistency check:
    #    mean(Fy_r + Fy_l) must match mean(M * (a_com_y + g))!
    _, v_com, a_com = model.compute_com_kinematics(q_ref, qd_ref, qdd_ref)
    T_dur = float(t_grid[-1] - t_grid[0])
    req_mean_fy = model.bw_N + model.mass_kg * float((v_com[1, -1] - v_com[1, 0]) / max(T_dur, 0.1))
    obs_mean_fy = float(np.mean(grf_clean["r"][1] + grf_clean["l"][1]))
    if obs_mean_fy > 0.4 * model.bw_N:
        ratio = obs_mean_fy / max(req_mean_fy, 0.5 * model.bw_N)
        # Correct systematic ML vertical scale bias whenever > 6% inconsistent with Newtonian impulse!
        if abs(ratio - 1.0) > 0.06:
            scale_corr = float(np.clip(1.0 / ratio, 0.65, 1.35))
            grf_clean["r"][1] *= scale_corr
            grf_clean["l"][1] *= scale_corr

    return grf_clean


def run_hybrid_tracking(
    model: MusculoskeletalModel23,
    ik_mot_path: str,
    grf_mot_path: str,
    trc_path: str,
    trial_meta: Dict,
    refined_kinematics: Optional[Dict] = None,
    cop_prediction: Optional[Dict] = None,
) -> Dict[str, np.ndarray]:
    """Run coupled 23-DOF direct-collocation hybrid ML-simulation optimal control."""
    setup = get_setup("walking_grf")
    idx = JOINT_INDEX
    nq = len(JOINTS_23)
    bw = model.bw_N

    t_start, t_end = [float(x) for x in trial_meta["time_window"]]
    N = int(trial_meta["n_mesh"])
    t_grid = np.linspace(t_start, t_end, N + 1)
    h = float(t_grid[1] - t_grid[0])

    # 1. Load & filter IK kinematics and propagate Stage-1 vertical floor-drift offset to pelvis_ty!
    ik_df = load_ik_mot(ik_mot_path, joints=JOINTS_23, to_radians=True)
    if refined_kinematics is not None:
        off_y_ik = np.interp(ik_df["time"].to_numpy(dtype=float), refined_kinematics["time"], refined_kinematics["offset_y"])
        ik_df["pelvis_ty"] = ik_df["pelvis_ty"].to_numpy(dtype=float) + off_y_ik

    ik_filt = filterDataFrame(ik_df, cutoff_frequency=6.0)
    ik_interp = interpolateDataFrame(ik_filt, t_start, t_end, N + 1)

    q_ref = np.vstack([ik_interp[j].to_numpy(dtype=float) for j in JOINTS_23])
    # Zero out noisy unmeasured MTP angle initial guide
    q_ref[idx["mtp_angle_l"], :] = 0.0
    q_ref[idx["mtp_angle_r"], :] = 0.0
    q_ref[idx["knee_angle_l"], :] = np.maximum(q_ref[idx["knee_angle_l"], :], 0.02)
    q_ref[idx["knee_angle_r"], :] = np.maximum(q_ref[idx["knee_angle_r"], :], 0.02)

    # Fit anatomical landmarks with a damped Gauss-Newton IK update. The
    # video prior regularizes poorly observed rotations, especially the trunk.
    if refined_kinematics is not None:
        trc = refined_kinematics
        observed = np.vstack([np.interp(t_grid, trc["time"], v)
                              for name in model.marker_names for v in trc["markers"][name].T])
        x = ca.SX.sym("x", nq)
        p = model.f_markers(x)
        linearize = ca.Function("linearize", [x], [p, ca.jacobian(p, x)]).map(N+1)
        prior = q_ref.copy()
        damping = np.full(nq, 0.10)
        damping[3:6] = [0.5, 0.25, 0.5]
        for _ in range(4):
            pred, jac = linearize(q_ref)
            J = np.asarray(jac).reshape(len(observed), N+1, nq).transpose(1, 0, 2)
            JT = J.transpose(0, 2, 1)
            rhs = JT @ (observed - np.asarray(pred)).T[...,None]
            rhs += ((prior - q_ref).T * damping**2)[...,None]
            q_ref += np.linalg.solve(JT @ J + np.diag(damping**2), rhs)[:,:,0].T
        q_ref[12:14] = np.maximum(q_ref[12:14], 0.015)

    qd_ref = np.gradient(q_ref, h, axis=1)
    qdd_ref = np.gradient(qd_ref, h, axis=1)

    # 2. Precondition ML GRFs (clearance gating + spike rejection + Newtonian impulse calibration)
    grf_df = getGRF_forTracking(grf_mot_path)
    grf_target = _precondition_ml_grf(model, grf_df, q_ref, qd_ref, qdd_ref, t_grid, cop_prediction)

    # 3. Interpolate refined 2D world COP predictions onto N+1 grid
    cop_target = {}
    stance_w = {}
    if cop_prediction is not None:
        t_cop = cop_prediction["time"]
        for side in ("r", "l"):
            cw = cop_prediction[f"cop_{side}_world"]
            # Interpolate loaded coordinates only. The swing sentinel is not a lab position.
            loaded = cop_prediction[f"mask_{side}"]
            cop_target[side] = np.vstack([np.interp(t_grid, t_cop[loaded], row[loaded]) for row in cw])
            stance_w[side] = np.clip((grf_target[side][1] - 25.0) / (0.20 * bw), 0.0, 1.0)
        heading_deg = float(cop_prediction.get("heading_deg", 0.0))
    else:
        for side in ("r", "l"):
            cop_target[side] = np.zeros((3, N + 1))
            stance_w[side] = np.zeros(N + 1)
        heading_deg = float(refined_kinematics.get("heading_deg", 0.0)) if refined_kinematics else 0.0

    v_belt_xz = np.asarray(trial_meta.get("treadmill_belt_velocity_xz", [0., 0.]), dtype=float)
    v_belt = np.linalg.norm(v_belt_xz)
    psi = np.deg2rad(heading_deg)
    fwd_dir_xz = np.array([np.cos(psi), -np.sin(psi)], dtype=float)

    # 4. Variable scaling & initial guess via upstream bounds_tracking & dataDrivenGuess_tracking
    b_trk = bounds_tracking(ik_interp, JOINTS_23)
    _, _, sc_q_df = b_trk.getBoundsPosition()
    _, _, sc_qd_df = b_trk.getBoundsVelocity()
    _, _, sc_qdd_df = b_trk.getBoundsAcceleration()
    guess_gen = dataDrivenGuess_tracking(ik_interp, N, 1, JOINTS_23)
    _ = guess_gen.getGuessPosition(sc_q_df)

    s_q = np.maximum(np.array([float(sc_q_df.iloc[0][j]) for j in JOINTS_23])[:, None], 0.35)
    s_qd = np.maximum(np.array([float(sc_qd_df.iloc[0][j]) for j in JOINTS_23])[:, None], 2.0)
    s_qdd = np.maximum(np.array([float(sc_qdd_df.iloc[0][j]) for j in JOINTS_23])[:, None], 20.0)

    opt_forces_dict = get_coordinate_actuator_optimal_forces()
    opt_forces = np.array([float(opt_forces_dict[j]) for j in ACTUATED_JOINTS_15])[:, None]
    act_joint_idx = [idx[j] for j in ACTUATED_JOINTS_15]
    n_act = len(ACTUATED_JOINTS_15)

    # Upstream CasADi actuator dynamics, passive limit torques, and COP monotonicity helpers
    tau_act_const = 0.035
    f_mtp_passive = linarPassiveTorque(25.0, 2.0)
    f_limit = {j: limitPassiveTorque(*passiveJointTorqueData(j), 0.1) for j in ACTUATED_JOINTS_15}
    f_cop_mono = derivativeSumOfNegatives(2, 1, small_derivative_threshold=0.0)

    # Per-coordinate tracking weights (softer on vertical pelvis & noise-sensitive distal/rotational DOFs)
    w_q = np.ones((nq, 1))
    w_q[idx["pelvis_tx"], 0] = 0.9
    w_q[idx["pelvis_ty"], 0] = 0.45
    w_q[idx["pelvis_tz"], 0] = 0.9
    w_q[idx["hip_rotation_l"], 0] = 0.30
    w_q[idx["hip_rotation_r"], 0] = 0.30
    w_q[idx["ankle_angle_l"], 0] = 0.35
    w_q[idx["ankle_angle_r"], 0] = 0.35
    w_q[idx["subtalar_angle_l"], 0] = 0.25
    w_q[idx["subtalar_angle_r"], 0] = 0.25
    w_q[idx["mtp_angle_l"], 0] = 0.0
    w_q[idx["mtp_angle_r"], 0] = 0.0

    # Anatomical physiological torque scale per internal DOF (prevents small-joint torque spikes & co-contraction!)
    tau_scale_map = {
        "hip_flexion_l": 95.0, "hip_flexion_r": 95.0,
        "hip_adduction_l": 70.0, "hip_adduction_r": 70.0,
        "hip_rotation_l": 25.0, "hip_rotation_r": 25.0,
        "knee_angle_l": 65.0, "knee_angle_r": 65.0,
        "ankle_angle_l": 95.0, "ankle_angle_r": 95.0,
        "subtalar_angle_l": 20.0, "subtalar_angle_r": 20.0,
        "lumbar_extension": 60.0, "lumbar_bending": 55.0, "lumbar_rotation": 35.0,
    }
    tau_scale_15 = np.array([tau_scale_map[j] * (model.mass_kg / 75.0) for j in ACTUATED_JOINTS_15])[:, None]

    q_margin = np.full((nq, 1), 0.45)
    q_margin[idx["pelvis_ty"], 0] = 0.055
    q_margin[idx["pelvis_tx"], 0] = 0.18
    q_margin[idx["pelvis_tz"], 0] = 0.12

    # Use physical scales independent of lab offsets or noisy IK derivatives.
    s_q[:6] = np.array([.5,.5,.5,.6,.45,.6])[:, None]
    s_qd = np.minimum(s_qd, 12.)
    s_qdd = np.minimum(s_qdd, 160.)
    F_map = model.f_dynamics.map(N + 1)
    vb_mat = v_belt_xz.reshape(2, 1) * np.ones((1, N + 1))

    def _solve_lifted(
        init_q: np.ndarray,
        init_qd: np.ndarray,
        init_qdd: np.ndarray,
        init_off: float = 0.0,
        max_iter: int = 200,
        grf_boost: float = 1.0,
    ):
        opti = ca.Opti()
        Qs_sc = opti.variable(nq, N + 1)
        Qds_sc = opti.variable(nq, N + 1)
        Qdds_sc = opti.variable(nq, N + 1)
        r_pel = opti.variable(6, N + 1)
        offset_ty = opti.variable(1)

        Qs = Qs_sc * s_q
        Qds = Qds_sc * s_qd
        Qdds = Qdds_sc * s_qdd

        opti.subject_to(opti.bounded(-0.04, offset_ty, 0.04))
        opti.subject_to(opti.bounded((q_ref - q_margin) / s_q, Qs_sc, (q_ref + q_margin) / s_q))
        opti.subject_to(opti.bounded(-5.0, Qds_sc, 5.0))
        opti.subject_to(opti.bounded(-5.0, Qdds_sc, 5.0))
        opti.subject_to(opti.bounded(-0.10, r_pel[3:6, :], 0.10))
        opti.subject_to(opti.bounded(-0.10, r_pel[0:3, :], 0.10))
        opti.subject_to(Qs[idx["knee_angle_l"], :] >= 0.01)
        opti.subject_to(Qs[idx["knee_angle_r"], :] >= 0.01)
        opti.subject_to(opti.bounded(-0.45, Qs[idx["mtp_angle_l"], :], 0.08))
        opti.subject_to(opti.bounded(-0.45, Qs[idx["mtp_angle_r"], :], 0.08))

        # Exact trapezoidal kinematic integration constraints
        opti.subject_to((Qs[:, 1:] - Qs[:, :-1] - 0.5 * h * (Qds[:, :-1] + Qds[:, 1:])) / s_q == 0)
        opti.subject_to((Qds[:, 1:] - Qds[:, :-1] - 0.5 * h * (Qdds[:, :-1] + Qdds[:, 1:])) / s_qd == 0)

        # Evaluate exact 23-DOF RNEA + 12-sphere Hunt-Crossley contacts at all N+1 mesh nodes
        tau_all, grf_r, grf_l, grm_r, grm_l, rxn_r, rxn_l, foot_orig = F_map(
            Qs, Qds, Qdds, vb_mat, np.ones((1, N + 1)), np.zeros((1, N + 1))
        )

        # Lifted-Newton exact sparse equality constraints for 6-DOF pelvis residuals
        opti.subject_to(tau_all[3:6, :] / bw - r_pel[3:6, :] == 0)
        opti.subject_to(tau_all[0:3, :] / (bw * 0.2) - r_pel[0:3, :] == 0)

        # Smooth soft non-penetration barrier
        pen_err = 0.006 - foot_orig[[1, 4, 7, 10], :]
        pen_pos = 0.5 * (pen_err + ca.sqrt(pen_err**2 + 1e-6))


        # Algebraic coordinate actuator activations with upstream passive limit torque helpers
        a_rows = []
        for cj, jname in enumerate(ACTUATED_JOINTS_15):
            ji = act_joint_idx[cj]
            tau_pas = f_limit[jname].map(N + 1)(Qs[ji, :], Qds[ji, :])
            a_rows.append((tau_all[ji, :] - tau_pas) / opt_forces[cj, 0])
        a_req = ca.vertcat(*a_rows)
        # Invert first-order activation dynamics at interval midpoints.
        amid = 0.5 * (a_req[:, 1:] + a_req[:, :-1])
        rate = (a_req[:, 1:] - a_req[:, :-1]) / h
        excitation = amid + tau_act_const * rate

        # Passive MTP spring-damper equilibrium
        for s in ("l", "r"):
            jm = idx[f"mtp_angle_{s}"]
            tau_mtp_pas = f_mtp_passive.map(N + 1)(Qs[jm, :], Qds[jm, :])
            opti.subject_to((tau_all[jm, :] - tau_mtp_pas) / 20.0 == 0)

        q_err = Qs - q_ref
        q_err[idx["pelvis_ty"], :] = q_err[idx["pelvis_ty"], :] - offset_ty

        def _pseudo_huber(mat, delta=0.35):
            return mat * ca.sqrt(2.0 * delta / (ca.sqrt(mat**2 + delta**2) + delta))

        grf_err_r = (grf_r - grf_target["r"]) / bw
        grf_err_l = (grf_l - grf_target["l"]) / bw
        grf_axis_w = ca.DM([1.8, 1.25, 2.1])
        cop_errors = []
        for side, grf_s, grm_s in (("r", grf_r, grm_r), ("l", grf_l, grm_l)):
            sw = stance_w[side]
            c_tgt = cop_target[side]
            prev_cop_fwd = None
            for k in range(N + 1):
                wk = float(sw[k])
                if wk > 0.05:
                    ez = (grm_s[2, k] - c_tgt[0, k] * grf_s[1, k]) / (bw * 0.10)
                    ex = (-grm_s[0, k] - c_tgt[2, k] * grf_s[1, k]) / (bw * 0.10)
                    cop_errors.extend([np.sqrt(wk)*ez, np.sqrt(wk)*ex])
                    fy_safe = grf_s[1, k] + 25.0
                    cop_xk = (grm_s[2, k] + 25.0 * c_tgt[0, k]) / fy_safe
                    cop_zk = (-grm_s[0, k] + 25.0 * c_tgt[2, k]) / fy_safe
                    cop_fwd = fwd_dir_xz[0] * cop_xk + fwd_dir_xz[1] * cop_zk + v_belt * float(t_grid[k])
                    if prev_cop_fwd is not None and float(sw[k - 1]) > 0.25 and wk > 0.25:
                        pair = ca.vertcat(prev_cop_fwd, cop_fwd)
                        cop_errors.append(ca.fmin(pair[1] - pair[0], 0))
                    prev_cop_fwd = cop_fwd
                else:
                    prev_cop_fwd = None

        weighted = [
            (500., np.sqrt(w_q) * q_err / s_q),
            (9., (Qds - qd_ref) / s_qd),
            (1.6, Qdds_sc),
            (10., (Qdds[:, 1:] - Qdds[:, :-1]) / s_qdd),
            (900. * grf_boost, _pseudo_huber(grf_axis_w * grf_err_r)),
            (900. * grf_boost, _pseudo_huber(grf_axis_w * grf_err_l)),
            (32. * grf_boost, ca.vertcat(*cop_errors)),
            (65., pen_pos / .01),
            (28., r_pel[3:6, :] / .04),
            (34., r_pel[:3, :] / .04),
            (1.8, tau_all[act_joint_idx, :] / tau_scale_15),
            (80., excitation),
            (3.5, (grf_r[:, 1:] - grf_r[:, :-1]) / bw),
            (3.5, (grf_l[:, 1:] - grf_l[:, :-1]) / bw),
            (25., offset_ty),
        ]
        residual = ca.vertcat(*(np.sqrt(h*w) * ca.vec(r) for w,r in weighted))
        opti.minimize(ca.sumsqr(residual))
        opti.set_initial(offset_ty, float(init_off))
        opti.set_initial(Qs_sc, init_q / s_q)
        opti.set_initial(Qds_sc, init_qd / s_qd)
        opti.set_initial(Qdds_sc, init_qdd / s_qdd)
        opti.set_initial(r_pel, 0.0)

        w_opt, stats = solve_with_bounds(
            opti,
            tolerance=3,
            expand=False,
            max_iter=max_iter,
            residual=residual,
        )
        print(stats["return_status"], stats["iter_count"])
        f_extract = ca.Function("f_extract", [opti.x], [Qs, Qds, Qdds])
        return [np.asarray(v.full(), dtype=np.float64) for v in f_extract(w_opt)]

    # Single-stage lifted-Newton direct-collocation solve from smooth zero acceleration
    qdd_zero = np.zeros_like(qdd_ref)
    q_opt, qd_opt, qdd_opt = _solve_lifted(q_ref, qd_ref, qdd_zero, 0.0, max_iter=40, grf_boost=1.0)

    # Self-consistency check against observed preconditioned ML vertical GRF
    eval_leg = str(trial_meta["eval_leg"]).lower()
    dyn = model.eval_dynamics_numpy(q_opt, qd_opt, qdd_opt, v_belt_xz=v_belt_xz, k_scale=1.0, y_floor=0.0)
    st_obs = grf_target[eval_leg][1] > 25.0
    if np.any(st_obs):
        obs_vgrf_err = float(
            np.mean(np.abs(dyn[f"grf_{eval_leg}"][1, st_obs] - grf_target[eval_leg][1, st_obs])) / bw
        )
        min_foot_y = float(np.min(dyn["foot_origins"][[1, 4, 7, 10], :]))
        if obs_vgrf_err > 0.10 or min_foot_y < 0.002:
            q_alt = q_ref.copy()
            q_alt[idx["pelvis_ty"], :] -= 0.015
            q_opt2, qd_opt2, qdd_opt2 = _solve_lifted(q_alt, qd_ref, qdd_zero, -0.01, max_iter=60, grf_boost=2.2)
            dyn2 = model.eval_dynamics_numpy(q_opt2, qd_opt2, qdd_opt2, v_belt_xz=v_belt_xz, k_scale=1.0, y_floor=0.0)
            obs_vgrf_err2 = float(
                np.mean(np.abs(dyn2[f"grf_{eval_leg}"][1, st_obs] - grf_target[eval_leg][1, st_obs])) / bw
            )
            min_foot_y2 = float(np.min(dyn2["foot_origins"][[1, 4, 7, 10], :]))
            if min_foot_y2 >= 0.001 and (min_foot_y < 0.001 or obs_vgrf_err2 < obs_vgrf_err):
                q_opt, qd_opt, qdd_opt, dyn = q_opt2, qd_opt2, qdd_opt2, dyn2

    rxn_eval = dyn["rxn_l"] if eval_leg == "l" else dyn["rxn_r"]
    moments_10 = model.extract_10dof_moments(dyn["tau"], rxn_eval, eval_leg)

    return {
        "time": t_grid,
        "q": q_opt,
        "qd": qd_opt,
        "qdd": qdd_opt,
        "grf_r": dyn["grf_r"],
        "grf_l": dyn["grf_l"],
        "cop_r": dyn["cop_r"],
        "cop_l": dyn["cop_l"],
        "tau": dyn["tau"],
        "joint_moments": moments_10,
        "pelvis_residual_force": dyn["pelvis_residual_force"],
        "pelvis_residual_moment": dyn["pelvis_residual_moment"],
        "rxn_eval": rxn_eval,
    }
PY

# ==============================================================================
# Stage 4: DeGroote-Fregly Static Muscle Optimization & Knee Loading Analysis
# ==============================================================================
cat <<'PY' > "${WS}/gait_dynamics/joint_loading.py"
"""Static muscle optimization and 3D joint contact / medial knee loading analysis."""

from __future__ import annotations

from typing import Dict

import numpy as np
import osqp
import scipy.sparse as sp

from gait_dynamics.multibody_rnea import (
    JOINT_INDEX,
    LOWER_LIMB_DOFS_6,
    MusculoskeletalModel23,
)


def solve_static_muscle_optimization(
    model: MusculoskeletalModel23,
    q: np.ndarray,
    qd: np.ndarray,
    tau: np.ndarray,
    leg: str,
) -> np.ndarray:
    """Solve convex static muscle optimization minimizing sum(a_m^2) + reserve penalty."""
    s = leg.lower()
    dof_indices = [JOINT_INDEX[f"{d}_{s}"] for d in LOWER_LIMB_DOFS_6]
    T = q.shape[1]
    acts = np.zeros((18, T), dtype=np.float64)

    w_res = 100.0
    P = sp.diags(np.concatenate([2.0 * np.ones(18), 2.0 * w_res * np.ones(6)]), format="csc")
    q_lin = np.zeros(24)
    lb = np.concatenate([np.full(18, 0.01), np.full(6, -500.0)])
    ub = np.concatenate([np.full(18, 1.0), np.full(6, 500.0)])
    I24 = sp.eye(24, format="csc")

    for k in range(T):
        geom = model.get_lower_limb_muscle_geometry(q[:, k], qd[:, k], s)
        R = geom["moment_arms"]
        f_cap = geom["f_act_cap"]
        f_pas = geom["f_pas"]
        tau_target = tau[dof_indices, k] - R @ f_pas
        A_eq = np.hstack([R * f_cap[None, :], np.eye(6)])
        A = sp.vstack([sp.csc_matrix(A_eq), I24], format="csc")
        l = np.concatenate([tau_target, lb])
        u = np.concatenate([tau_target, ub])
        prob = osqp.OSQP()
        prob.setup(P=P, q=q_lin, A=A, l=l, u=u, verbose=False, eps_abs=1e-8, eps_rel=1e-8, polish=True)
        res = prob.solve()
        if res.x is not None and np.all(np.isfinite(res.x[:18])):
            acts[:, k] = np.clip(res.x[:18], 0.01, 1.0)
        else:
            acts[:, k] = 0.01
    return acts


def estimate_joint_loading(
    model: MusculoskeletalModel23,
    q: np.ndarray,
    qd: np.ndarray,
    tau: np.ndarray,
    rxn_eval: np.ndarray,
    leg: str,
) -> Dict[str, np.ndarray]:
    """Compute muscle activations, compressive ankle/knee/hip JCF, and medial knee MCF."""
    activations = solve_static_muscle_optimization(model, q, qd, tau, leg)
    jcf, mcf = model.compute_joint_contact_and_mcf(q, qd, rxn_eval, activations, leg)
    return {
        "muscle_activations": activations,
        "jcf_compressive": jcf,
        "mcf_knee": mcf,
    }
PY

# ==============================================================================
# End-to-End Pipeline Wiring (pipeline.py)
# ==============================================================================
cat <<'PY' > "${WS}/gait_dynamics/pipeline.py"
"""End-to-end hybrid ML-simulation musculoskeletal dynamics pipeline entry point."""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict

import numpy as np

from gait_dynamics.cop_predictor import predict_cop_for_trial
from gait_dynamics.direct_collocation.hybrid_tracker import run_hybrid_tracking
from gait_dynamics.foot_contact_optimizer import refine_foot_kinematics_trc
from gait_dynamics.joint_loading import estimate_joint_loading
from gait_dynamics.multibody_rnea import MusculoskeletalModel23


def run_hybrid_dynamics_pipeline(trial_dir: str, output_path: str) -> Dict[str, np.ndarray]:
    """Run the 4-stage hybrid musculoskeletal dynamics estimation pipeline on a trial."""
    meta_path = os.path.join(trial_dir, "trial_meta.json")
    trc_path = os.path.join(trial_dir, "markers.trc")
    ik_path = os.path.join(trial_dir, "ik_kinematics.mot")
    grf_path = os.path.join(trial_dir, "ml_grf.mot")

    with open(meta_path, "r", encoding="utf-8") as f:
        trial_meta = json.load(f)

    eval_leg = str(trial_meta["eval_leg"]).lower()
    model = MusculoskeletalModel23(
        subject_mass_kg=float(trial_meta["subject_mass_kg"]),
        subject_height_m=float(trial_meta["subject_height_m"]),
        foot_length_scale=float(trial_meta.get("foot_length_scale", 1.0)),
    )

    # Stage 1: Repaired foot-floor vertical kinematic refinement
    refined = refine_foot_kinematics_trc(trc_path=trc_path, side=eval_leg, model=model)

    # Stage 2: Heading-aligned, treadmill-aware autoregressive neural COP prediction
    cop_pred = predict_cop_for_trial(
        grf_path=grf_path,
        trc_path=trc_path,
        refined_kinematics=refined,
        belt_xz=trial_meta.get("treadmill_belt_velocity_xz"),
    )

    # Stage 3: Coupled direct-collocation hybrid tracking simulation
    sim = run_hybrid_tracking(
        model=model,
        ik_mot_path=ik_path,
        grf_mot_path=grf_path,
        trc_path=trc_path,
        trial_meta=trial_meta,
        refined_kinematics=refined,
        cop_prediction=cop_pred,
    )

    # Stage 4: DeGroote-Fregly static muscle optimization & 3D joint contact loading
    loading = estimate_joint_loading(
        model=model,
        q=sim["q"],
        qd=sim["qd"],
        tau=sim["tau"],
        rxn_eval=sim["rxn_eval"],
        leg=eval_leg,
    )

    cop_eval_key = "cop_l_x" if eval_leg == "l" else "cop_r_x"
    result = {
        "time": np.asarray(sim["time"], dtype=np.float64),
        "q": np.asarray(sim["q"], dtype=np.float64),
        "qd": np.asarray(sim["qd"], dtype=np.float64),
        "qdd": np.asarray(sim["qdd"], dtype=np.float64),
        "grf_r": np.asarray(sim["grf_r"], dtype=np.float64),
        "grf_l": np.asarray(sim["grf_l"], dtype=np.float64),
        "cop_r": np.asarray(sim["cop_r"], dtype=np.float64),
        "cop_l": np.asarray(sim["cop_l"], dtype=np.float64),
        "joint_moments": np.asarray(sim["joint_moments"], dtype=np.float64),
        "pelvis_residual_force": np.asarray(sim["pelvis_residual_force"], dtype=np.float64),
        "pelvis_residual_moment": np.asarray(sim["pelvis_residual_moment"], dtype=np.float64),
        "jcf_compressive": np.asarray(loading["jcf_compressive"], dtype=np.float64),
        "mcf_knee": np.asarray(loading["mcf_knee"], dtype=np.float64),
        "muscle_activations": np.asarray(loading["muscle_activations"], dtype=np.float64),
        "refined_markers_y_offset": np.asarray(refined["offset_y"], dtype=np.float64),
        "ml_cop_refined_x": np.asarray(cop_pred[cop_eval_key], dtype=np.float64),
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    np.savez(output_path, **result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Hybrid ML-simulation gait dynamics pipeline.")
    parser.add_argument("--trial-dir", required=True, help="Directory containing trial input files.")
    parser.add_argument("--output", required=True, help="Output .npz path.")
    args = parser.parse_args()
    run_hybrid_dynamics_pipeline(args.trial_dir, args.output)


if __name__ == "__main__":
    main()
PY

echo "Reference hybrid musculoskeletal dynamics solution installed successfully."
