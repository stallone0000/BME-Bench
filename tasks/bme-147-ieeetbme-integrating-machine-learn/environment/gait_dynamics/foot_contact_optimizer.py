"""Foot-floor contact vertical kinematic trajectory optimizer."""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

from gait_dynamics.gait_events import process_gait_data
from gait_dynamics.trc_io import trc_2_dict, write_trc_file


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
    mask_ips: np.ndarray,
    mask_cont: np.ndarray,
    toe_threshold: float,
    heel_threshold: float,
) -> np.ndarray:
    """Build contact mask (T, 4) for [L_toe, L_heel, R_toe, R_heel] from vertical coordinates."""
    thresholds = []

    cond0 = coordinates[mask_cont == 1, 0]
    thresholds.append(np.nanmin(cond0) + toe_threshold)

    cond1 = coordinates[mask_cont == 1, 1]
    thresholds.append(np.nanmin(cond1) + heel_threshold)

    cond2 = coordinates[mask_ips == 1, 2]
    thresholds.append(np.nanmin(cond2) + toe_threshold)

    cond3 = coordinates[mask_ips == 1, 3]
    thresholds.append(np.nanmin(cond3) + heel_threshold)

    thresholds = np.array(thresholds)[None, :]

    coords_mod = np.where(coordinates < thresholds, 1, coordinates)
    coords_mod[:, 0:2] = coords_mod[:, 0:2] * mask_ips[:, None]
    coords_mod[:, 2:4] = coords_mod[:, 2:4] * mask_cont[:, None]
    coords_mod = np.where(coordinates > thresholds, 0, coords_mod)
    return coords_mod


class FootPositionOptimizer:
    """Optimizes a time-varying vertical offset trajectory to enforce foot-floor contact."""

    def __init__(
        self,
        marker_positions: np.ndarray,
        frame_rate: float,
        marker_names: List[str],
        foot_marker_names: List[str],
        contact: torch.Tensor,
        feet_original: torch.Tensor,
        device: str = "cpu",
        print_loss_terms: bool = False,
        weights: Optional[Dict[str, float]] = None,
    ):
        self.marker_positions = marker_positions
        self.marker_names = marker_names
        self.foot_marker_names = foot_marker_names
        self.n_frames = self.marker_positions.shape[0]
        self.contact = contact
        self.device = device
        self.frame_rate = frame_rate
        self.iterations = 200
        self.conv_tol = 1e-10
        self.print_loss_terms = print_loss_terms

        self.foot_name_to_index = {}
        for fm in foot_marker_names:
            if fm not in marker_names:
                raise ValueError(f"Marker {fm} not found in marker_names.")
            self.foot_name_to_index[fm] = marker_names.index(fm)

        if weights is None:
            self.weights = {
                "contact_velocity": 10.0,
                "contact_position": 1000.0,
                "flat_floor": 10.0,
                "offset_deriv": 0.0001,
            }
        else:
            self.weights = dict(weights)

        self.offset = torch.zeros(
            (1, self.n_frames, 1, 3),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )
        self.design_vars = [self.offset]

        self.feet_original = feet_original.to(dtype=torch.float32, device=self.device)
        self.feet = self.feet_original

        self.contact_position_loss_init = torch.tensor(1.0)
        self.contact_velocity_loss_init = torch.tensor(1.0)
        self.flat_floor_loss_init = torch.tensor(1.0)
        self.offset_deriv_loss_init = torch.tensor(1.0)

        self.contact_mask = self.debounced_threshold(self.contact)
        padded_mask = torch.cat(
            [
                torch.zeros(1, self.contact_mask.shape[1], dtype=torch.bool),
                self.contact_mask,
                torch.zeros(1, self.contact_mask.shape[1], dtype=torch.bool),
            ]
        )
        self.contact_starts = (~padded_mask[:-1]) & padded_mask[1:]
        self.contact_ends = padded_mask[:-1] & (~padded_mask[1:])

        if self.weights.get("contact_position", 0) > 0:
            v = self.loss_contact_position().clone().detach()
            self.contact_position_loss_init = v if float(v) > 1e-12 else torch.tensor(1.0)
        if self.weights.get("contact_velocity", 0) > 0:
            v = self.loss_contact_velocity().clone().detach()
            self.contact_velocity_loss_init = v if float(v) > 1e-12 else torch.tensor(1.0)
        if self.weights.get("flat_floor", 0) > 0:
            v = self.loss_flat_floor().clone().detach()
            self.flat_floor_loss_init = v if float(v) > 1e-12 else torch.tensor(1.0)
        if self.weights.get("offset_deriv", 0) > 0:
            v = self.loss_offset_deriv().clone().detach()
            self.offset_deriv_loss_init = v if float(v) > 1e-12 else torch.tensor(1.0)

    def add_offset(self):
        self.feet = self.feet_original + self.offset

    def loss_contact_position(self, scale=1.0):
        position_var_loss = torch.tensor(0.0, device=self.device)
        key3d_feet = self.feet
        for n in range(len(key3d_feet)):
            start_indices = torch.where(self.contact_starts[:, n])[0]
            end_indices = torch.where(self.contact_ends[:, n])[0]
            variances = [
                torch.var(key3d_feet[:, start:end, n, :], dim=1).sum()
                for start, end in zip(start_indices, end_indices)
                if end > start + 1
            ]
            if variances:
                position_var_loss = position_var_loss + torch.sum(torch.stack(variances))
        return position_var_loss / scale

    def loss_contact_velocity(self, scale=1.0):
        key3d_feet = self.feet
        speed_feet = self.compute_speed(key3d_feet, self.frame_rate)
        contact_mask_expanded = self.contact.unsqueeze(0).unsqueeze(2)
        contact_loss = ((contact_mask_expanded * speed_feet) ** 2).sum()
        return contact_loss / scale

    def loss_offset_deriv(self, scale=1.0, diff_n=1):
        func_offset = self.offset.detach()
        func_offset = func_offset[:, :, :, 1].to(torch.float32)
        dt = 1.0 / self.frame_rate
        offset_diff = torch.diff(func_offset, dim=1, n=diff_n)
        if offset_diff.numel() == 0:
            return torch.tensor(0.0, device=self.device)
        offset_velocity = offset_diff / (dt**diff_n)
        offset_velocity = torch.cat([offset_velocity[:, 0:1, :], offset_velocity], dim=1)
        average_velocity = torch.norm(offset_velocity, dim=-1, keepdim=True).sum()
        return average_velocity.detach().to(torch.float64) / scale

    def debounced_threshold(
        self, v_mask: torch.Tensor, high_thresh: float = 0.5, low_thresh: float = 0.5, min_stretch_len: int = 3
    ) -> torch.Tensor:
        T, N = v_mask.shape
        debounced = torch.zeros((T, N), dtype=torch.bool)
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

    def compute_speed(self, key_3d, frame_rate: float, diff_n: int = 1) -> torch.Tensor:
        if isinstance(key_3d, np.ndarray):
            key_3d = torch.tensor(key_3d, dtype=torch.float32)
        key_3d = key_3d.to(torch.float32)
        dt = 1.0 / frame_rate
        diff = torch.diff(key_3d, dim=1, n=diff_n)
        vel = diff / (dt**diff_n)
        vel = torch.cat([vel[:, 0:1, :, :], vel], dim=1)
        return torch.norm(vel, dim=-1, keepdim=True)

    def loss_flat_floor(self, scale=1.0):
        key3d_feet_y = self.feet[:, :, :, 1].squeeze(0)
        masked = key3d_feet_y[self.contact_mask]
        if masked.numel() < 2:
            return torch.tensor(0.0, device=self.device)
        return torch.var(masked) / scale

    def objective_function(self):
        loss = torch.tensor(0.0, device=self.device)
        if self.weights.get("contact_position", 0) > 0:
            loss = loss + self.weights["contact_position"] * self.loss_contact_position(
                scale=self.contact_position_loss_init
            )
        if self.weights.get("contact_velocity", 0) > 0:
            loss = loss + self.weights["contact_velocity"] * self.loss_contact_velocity(
                scale=self.contact_velocity_loss_init
            )
        if self.weights.get("flat_floor", 0) > 0:
            loss = loss + self.weights["flat_floor"] * self.loss_flat_floor(
                scale=self.flat_floor_loss_init
            )
        if self.weights.get("offset_deriv", 0) > 0:
            loss = loss + self.weights["offset_deriv"] * self.loss_offset_deriv(
                scale=self.offset_deriv_loss_init
            )
        return loss

    def optimize(self) -> Dict[str, torch.Tensor]:
        optimizer = torch.optim.LBFGS(
            self.design_vars,
            lr=1.0,
            tolerance_change=self.conv_tol,
            line_search_fn="strong_wolfe",
        )

        def closure():
            optimizer.zero_grad()
            self.add_offset()
            self.loss = self.objective_function()
            self.loss.backward()
            return self.loss

        for _ in range(self.iterations):
            optimizer.step(closure)
            self.last_loss = self.loss.clone().detach().cpu()

        return {"offset": self.offset.detach()}


def refine_foot_kinematics_trc(
    trc_path: str,
    output_trc_path: Optional[str] = None,
    lowpass_cutoff_frequency: float = 6.0,
    toe_threshold: float = 0.038,
    heel_threshold: float = 0.045,
    side: str = "l",
    weights: Optional[Dict[str, float]] = None,
) -> Dict:
    """Refine foot-floor vertical trajectory on a TRC marker file."""
    mask_ips, mask_cont, gait_events, marker_dict, times = process_gait_data(
        trc_path, leg=side, lowpass_cutoff_frequency=lowpass_cutoff_frequency
    )
    marker_names = marker_dict["marker_names"]
    n_frames = len(times)
    marker_xyz = np.hstack([marker_dict["markers"][m] for m in marker_names])

    foot_marker_names = select_foot_marker_names(marker_names)
    foot_matrix = create_foot_marker_matrix(foot_marker_names, marker_names, marker_xyz)
    y_coords = foot_matrix[0, :, 1, :].T  # (T, 4)
    contact_mask_np = make_contact_mask(
        y_coords, mask_ips, mask_cont, toe_threshold, heel_threshold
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
        weights=weights,
    )
    output = optimizer.optimize()
    offset = output["offset"].detach().cpu().numpy().reshape(-1, 3)
    offset_y = offset[:, 1]

    nyquist = 0.5 * frame_rate
    wn = min(max(6.0 / nyquist, 1e-4), 0.99)
    sos = butter(2, wn, btype="low", output="sos")
    padlen = min(50, max(1, len(offset_y) - 1))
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
    }
