#!/usr/bin/env bash
set -euo pipefail

# Reference solution for beamlet-frame proton dose engine & robust deliverable IMPT planner.
# Updates /workspace/models/{geometry.py,geometry_torch.py,physics.py,predictor.py,planner.py}.

cat <<'EOF' > /workspace/models/geometry.py
"""Geometry-only beamlet localization in the ray-aligned beamlet frame."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

HU_CLIP = (-1000.0, 2000.0)
HU_SCALE = 1000.0
MAX_ENERGY_MEV = 250.0
WEPL_SCALE_MM = 300.0
BODY_HU_THRESHOLD = -500.0
AIR_HU = -1024.0


def body_contour(ct: np.ndarray, air_hu: float = AIR_HU) -> np.ndarray:
    """Per-axial-slice 2D enclosed-pocket body contour preserving internal air cavities.

    Labels the complement ``~(ct > air_hu)`` in a single pass with in-plane
    4-connectivity so pockets closed within their own slice (trachea, bowel gas,
    sinuses) are filled while external FOV air touching any slice border stays
    excluded.
    """
    body = np.asarray(ct > air_hu, dtype=bool)
    structure = np.zeros((3, 3, 3), dtype=bool)
    structure[1] = [[0, 1, 0], [1, 1, 1], [0, 1, 0]]
    labels, n = ndimage.label(~body, structure=structure)
    if n == 0:
        return body
    edge = np.concatenate(
        [
            labels[:, 0, :].ravel(),
            labels[:, -1, :].ravel(),
            labels[:, :, 0].ravel(),
            labels[:, :, -1].ravel(),
        ]
    )
    outside = np.zeros(n + 1, dtype=bool)
    outside[np.unique(edge)] = True
    outside[0] = False
    return (~outside[labels]) | body


@dataclass(frozen=True)
class BeamletGrid:
    """Fixed-shape ray-aligned sampling cuboid in beamlet-local coordinates."""

    n_depth: int = 192
    depth_spacing: float = 1.0
    n_lat_u: int = 36
    lat_u_spacing: float = 1.0
    n_lat_v: int = 10
    lat_v_spacing: float = 3.0
    entry_margin_mm: float = 4.0

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.n_depth, self.n_lat_u, self.n_lat_v)

    def as_dict(self) -> dict:
        return {
            "shape": list(self.shape),
            "depth_spacing": self.depth_spacing,
            "lat_u_spacing": self.lat_u_spacing,
            "lat_v_spacing": self.lat_v_spacing,
            "entry_margin_mm": self.entry_margin_mm,
            "anchor": "box",
        }

    @classmethod
    def from_dict(cls, record: dict) -> "BeamletGrid":
        n_depth, n_lat_u, n_lat_v = (int(v) for v in record["shape"])
        default = cls()
        return cls(
            n_depth=n_depth,
            n_lat_u=n_lat_u,
            n_lat_v=n_lat_v,
            depth_spacing=float(record.get("depth_spacing", default.depth_spacing)),
            lat_u_spacing=float(record.get("lat_u_spacing", default.lat_u_spacing)),
            lat_v_spacing=float(record.get("lat_v_spacing", default.lat_v_spacing)),
            entry_margin_mm=float(record.get("entry_margin_mm", default.entry_margin_mm)),
        )

    def axis_coordinates(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Beamlet-local coordinates (mm) along ``(depth, lat_u, lat_v)``."""
        depth = np.arange(self.n_depth, dtype=np.float64) * self.depth_spacing - self.entry_margin_mm
        lat_u = (np.arange(self.n_lat_u, dtype=np.float64) - (self.n_lat_u - 1) / 2.0) * self.lat_u_spacing
        lat_v = (np.arange(self.n_lat_v, dtype=np.float64) - (self.n_lat_v - 1) / 2.0) * self.lat_v_spacing
        return depth, lat_u, lat_v


@dataclass(frozen=True)
class VolumeGeometry:
    """Geometry of an axis-aligned 3D volume (identity direction cosines)."""

    origin: np.ndarray
    spacing: np.ndarray
    shape: tuple[int, int, int]

    @classmethod
    def from_sitk(cls, image) -> "VolumeGeometry":
        direction = np.asarray(image.GetDirection()).reshape(3, 3)
        if not np.allclose(direction, np.eye(3)):
            raise ValueError(
                f"Non-identity direction cosines are not supported; got {direction.tolist()}"
            )
        return cls(
            origin=np.asarray(image.GetOrigin(), dtype=np.float64),
            spacing=np.asarray(image.GetSpacing(), dtype=np.float64),
            shape=tuple(reversed(image.GetSize())),
        )

    def world_to_index(self, points_world: np.ndarray) -> np.ndarray:
        return (points_world - self.origin) / self.spacing


def beam_frame(
    ray_source: np.ndarray, ray_target: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    direction = np.asarray(ray_target, dtype=np.float64) - np.asarray(ray_source, dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if norm == 0.0:
        raise ValueError("ray_source and ray_target coincide; beam direction undefined")
    direction = direction / norm

    if abs(direction[2]) > 1e-9:
        raise ValueError(
            f"Beam direction has a non-zero z component ({direction[2]:.3e}); "
            "transverse ray assumption violated"
        )

    lat_v = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    lat_u = np.cross(direction, lat_v)
    lat_u /= np.linalg.norm(lat_u)
    return direction, lat_u, lat_v


def _first_depth_reaching_volume(
    geom: VolumeGeometry,
    ray_source: np.ndarray,
    direction: np.ndarray,
    lat_u: np.ndarray,
    lat_v: np.ndarray,
    grid: BeamletGrid,
) -> float:
    _, u, v = grid.axis_coordinates()
    lo_world = geom.origin - 0.5 * geom.spacing
    hi_world = geom.origin + (np.array(geom.shape)[::-1] - 0.5) * geom.spacing
    reach = np.abs(u).max() * np.abs(lat_u) + np.abs(v).max() * np.abs(lat_v)
    lo_world = lo_world - reach
    hi_world = hi_world + reach

    source = np.asarray(ray_source, dtype=np.float64)
    start = 0.0
    for axis in range(3):
        d = direction[axis]
        if abs(d) < 1e-12:
            if not (lo_world[axis] <= source[axis] <= hi_world[axis]):
                return float(np.inf)
            continue
        t0 = (lo_world[axis] - source[axis]) / d
        t1 = (hi_world[axis] - source[axis]) / d
        start = max(start, min(t0, t1))
    return float(start)


def find_entry_depth_box(
    ct: np.ndarray,
    geom: VolumeGeometry,
    ray_source: np.ndarray,
    ray_target: np.ndarray,
    grid: BeamletGrid,
    hu_threshold: float = BODY_HU_THRESHOLD,
    max_depth: float = 1400.0,
    step: float = 1.0,
    chunk: int = 16,
) -> float | None:
    direction, lat_u, lat_v = beam_frame(ray_source, ray_target)
    _, u, v = grid.axis_coordinates()

    steps = np.arange(0.0, max_depth, step)
    start = _first_depth_reaching_volume(geom, ray_source, direction, lat_u, lat_v, grid)
    if not np.isfinite(start):
        return None
    begin = max(int(np.searchsorted(steps, start, side="right")) - 1, 0)

    source = np.asarray(ray_source, dtype=np.float64)
    lateral = u[:, None, None] * lat_u + v[None, :, None] * lat_v
    upper = np.array([geom.shape[2], geom.shape[1], geom.shape[0]])

    for lo in range(begin, steps.size, chunk):
        block = steps[lo : lo + chunk]
        points = source + block[:, None, None, None] * direction + lateral

        index = np.round(geom.world_to_index(points)).astype(int)
        inside = np.all((index >= 0) & (index < upper), axis=-1)
        if not inside.any():
            continue

        hu = np.full(inside.shape, AIR_HU, dtype=np.float64)
        valid = index[inside]
        hu[inside] = ct[valid[:, 2], valid[:, 1], valid[:, 0]]

        hits = np.flatnonzero(np.any(inside & (hu > hu_threshold), axis=(1, 2)))
        if hits.size:
            return float(block[hits[0]])
    return None


def _box_index_bounds(
    ray_source: np.ndarray,
    ray_target: np.ndarray,
    entry_depth: float,
    grid: BeamletGrid,
    geom: VolumeGeometry,
) -> tuple[np.ndarray, np.ndarray]:
    direction, lat_u, lat_v = beam_frame(ray_source, ray_target)
    depth, u, v = grid.axis_coordinates()
    box_origin = np.asarray(ray_source, dtype=np.float64) + entry_depth * direction

    corners = np.array(
        [
            box_origin + d * direction + uu * lat_u + vv * lat_v
            for d in (depth[0], depth[-1])
            for uu in (u[0], u[-1])
            for vv in (v[0], v[-1])
        ]
    )
    lo = np.floor(geom.world_to_index(corners.min(axis=0))).astype(int)
    hi = np.ceil(geom.world_to_index(corners.max(axis=0))).astype(int) + 1
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, [geom.shape[2], geom.shape[1], geom.shape[0]])
    return lo, hi
EOF

cat <<'EOF' > /workspace/models/geometry_torch.py
"""PyTorch (CPU/CUDA) backend for beamlet-frame resampling, rendering, and pre-compensation."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .geometry import (
    AIR_HU,
    BODY_HU_THRESHOLD,
    HU_CLIP,
    HU_SCALE,
    MAX_ENERGY_MEV,
    WEPL_SCALE_MM,
    BeamletGrid,
    VolumeGeometry,
    _box_index_bounds,
    _first_depth_reaching_volume,
    beam_frame,
)


def _sample_trilinear(
    volume: torch.Tensor, coords: torch.Tensor, fill_value: float
) -> torch.Tensor:
    """Exact constant-fill trilinear interpolation matching scipy map_coordinates."""
    sizes = torch.tensor(
        [s - 1 for s in volume.shape], dtype=coords.dtype, device=coords.device
    )
    normalized = (2.0 * coords / sizes - 1.0).flip(-1)

    src = (volume - fill_value).reshape(1, 1, *volume.shape)
    out = F.grid_sample(
        src,
        normalized.reshape(1, *coords.shape[:-1], 3).to(src.dtype),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).reshape(coords.shape[:-1])
    out = out + fill_value

    outside = ((coords < 0) | (coords > sizes)).any(dim=-1)
    return torch.where(outside, out.new_tensor(fill_value), out)


def _world_to_index(
    geom: VolumeGeometry, points_world: torch.Tensor, device
) -> torch.Tensor:
    origin = torch.as_tensor(geom.origin, dtype=torch.float64, device=device)
    spacing = torch.as_tensor(geom.spacing, dtype=torch.float64, device=device)
    return ((points_world - origin) / spacing).flip(-1)


def grid_points_world(
    ray_source: np.ndarray,
    ray_target: np.ndarray,
    entry_depth: float,
    grid: BeamletGrid,
    device,
) -> torch.Tensor:
    direction, lat_u, lat_v = beam_frame(ray_source, ray_target)
    depth, u, v = grid.axis_coordinates()

    to = lambda a: torch.as_tensor(a, dtype=torch.float64, device=device)  # noqa: E731
    origin = to(ray_source) + entry_depth * to(direction)
    return (
        origin
        + to(depth)[:, None, None, None] * to(direction)
        + to(u)[None, :, None, None] * to(lat_u)
        + to(v)[None, None, :, None] * to(lat_v)
    )


def sample_volume(
    volume: torch.Tensor,
    geom: VolumeGeometry,
    points_world: torch.Tensor,
    fill_value: float,
) -> torch.Tensor:
    return _sample_trilinear(
        volume, _world_to_index(geom, points_world, volume.device), fill_value
    )


def sample_ct(
    ct: torch.Tensor, geom: VolumeGeometry, points_world: torch.Tensor
) -> torch.Tensor:
    return sample_volume(ct, geom, points_world, AIR_HU)


def sample_dose(
    dose: torch.Tensor, geom: VolumeGeometry, points_world: torch.Tensor
) -> torch.Tensor:
    return sample_volume(dose, geom, points_world, 0.0)


def render_coordinates(
    ray_source: np.ndarray,
    ray_target: np.ndarray,
    entry_depth: float,
    grid: BeamletGrid,
    geom: VolumeGeometry,
    device,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor | None]:
    lo, hi = _box_index_bounds(ray_source, ray_target, entry_depth, grid, geom)
    if np.any(hi <= lo):
        return lo, hi, None

    direction, lat_u, lat_v = beam_frame(ray_source, ray_target)
    depth, u, v = grid.axis_coordinates()
    to = lambda a: torch.as_tensor(a, dtype=torch.float64, device=device)  # noqa: E731
    box_origin = to(ray_source) + entry_depth * to(direction)

    axes = [
        torch.arange(int(lo[a]), int(hi[a]), device=device, dtype=torch.float64)
        for a in range(3)
    ]
    spacing, origin_rel = to(geom.spacing), to(geom.origin) - box_origin

    def project(axis: torch.Tensor, first: float, step: float) -> torch.Tensor:
        scaled = spacing * axis
        return (
            (axes[2] * scaled[2])[:, None, None]
            + (axes[1] * scaled[1])[None, :, None]
            + (axes[0] * scaled[0])[None, None, :]
            + (torch.dot(origin_rel, axis) - first)
        ) / step

    return (
        lo,
        hi,
        torch.stack(
            [
                project(to(direction), float(depth[0]), grid.depth_spacing),
                project(to(lat_u), float(u[0]), grid.lat_u_spacing),
                project(to(lat_v), float(v[0]), grid.lat_v_spacing),
            ],
            dim=-1,
        ),
    )


def render_block(
    prediction: torch.Tensor,
    ray_source: np.ndarray,
    ray_target: np.ndarray,
    entry_depth: float,
    grid: BeamletGrid,
    geom: VolumeGeometry,
    coords: torch.Tensor | None = None,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[torch.Tensor | None, np.ndarray, np.ndarray]:
    if coords is None or bounds is None:
        lo, hi, coords = render_coordinates(
            ray_source, ray_target, entry_depth, grid, geom, prediction.device
        )
    else:
        lo, hi = bounds
    if coords is None:
        return None, lo, hi
    return _sample_trilinear(prediction, coords, 0.0), lo, hi


def render_block_batch(
    predictions: torch.Tensor,
    coords: torch.Tensor,
) -> torch.Tensor:
    E, D, U, V = predictions.shape
    sizes = torch.tensor([D - 1, U - 1, V - 1], dtype=coords.dtype, device=coords.device)
    normalized = (2.0 * coords / sizes - 1.0).flip(-1).to(predictions.dtype)
    grid_b = normalized.unsqueeze(0).expand(E, -1, -1, -1, -1)
    out = F.grid_sample(
        predictions.unsqueeze(1),
        grid_b,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )[:, 0]
    outside = ((coords < 0) | (coords > sizes)).any(dim=-1)
    return torch.where(outside.unsqueeze(0), out.new_zeros(()), out)


def render_to_volume(
    prediction: torch.Tensor,
    ray_source: np.ndarray,
    ray_target: np.ndarray,
    entry_depth: float,
    grid: BeamletGrid,
    geom: VolumeGeometry,
    out: torch.Tensor | None = None,
    coords: torch.Tensor | None = None,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> torch.Tensor:
    device = prediction.device
    values, lo, hi = render_block(
        prediction, ray_source, ray_target, entry_depth, grid, geom, coords, bounds
    )
    if out is None:
        out = torch.zeros(geom.shape, dtype=torch.float32, device=device)
    if values is None:
        return out
    out[lo[2] : hi[2], lo[1] : hi[1], lo[0] : hi[0]] = values.to(out.dtype)
    return out


def precompensate(
    dose: torch.Tensor,
    geom: VolumeGeometry,
    ray_source: np.ndarray,
    ray_target: np.ndarray,
    entry_depth: float,
    grid: BeamletGrid,
    iterations: int = 32,
    relaxation: float = 0.8,
) -> torch.Tensor:
    """Box-constrained exact-adjoint Spectral Projected Gradient pre-compensation.

    Solves for a non-negative, physically regular beamlet-frame cuboid ``x``
    minimizing CT-grid data fidelity + coherent signed residual moments
    (orders 1..3) + gentle edge-preserving Huber smoothness under an explicit
    amplitude ceiling ``0 <= x <= amp_cap * max(dose)``.
    """
    device = dose.device
    lo_i, hi_i = _box_index_bounds(ray_source, ray_target, entry_depth, grid, geom)
    if np.any(hi_i <= lo_i):
        return torch.zeros(grid.shape, dtype=torch.float32, device=device)

    dose_sub = dose[lo_i[2] : hi_i[2], lo_i[1] : hi_i[1], lo_i[0] : hi_i[0]].to(torch.float32)
    peak = float(dose_sub.amax().item())
    if peak <= 0.0:
        return torch.zeros(grid.shape, dtype=torch.float32, device=device)

    sub_geom = VolumeGeometry(
        origin=geom.origin + lo_i * geom.spacing,
        spacing=geom.spacing.copy(),
        shape=tuple(dose_sub.shape),
    )
    points = grid_points_world(ray_source, ray_target, entry_depth, grid, device)
    sample_coords = _world_to_index(sub_geom, points, device)
    _, _, render_coords = render_coordinates(
        ray_source, ray_target, entry_depth, grid, sub_geom, device
    )
    if render_coords is None:
        return torch.zeros(grid.shape, dtype=torch.float32, device=device)

    dn = dose_sub / peak
    amp_cap = 1.16
    x0 = _sample_trilinear(dn, sample_coords, 0.0).clamp(0.0, amp_cap)

    # Precompute moment weights (orders 1..3) and smooth Huber TV parameters
    dk = [dn, dn * dn, dn * dn * dn]
    nks = [w.sum().clamp_min(1e-12) for w in dk]
    # Weight high-dose region (>= 10% peak) slightly more for masked beam MAE
    mask_hi = (dn >= 0.1).to(torch.float32)
    data_w = 1.0 + 1.5 * mask_hi
    # Exact 2D transverse projection (z-summed plane, matching IDD metric's first reduction!)
    dn_plane = dn.sum(dim=0)
    dn_plane_pk = dn_plane.amax().clamp_min(1e-12)
    lam_plane = 0.80
    lam_coh = 900.0
    lam_tv = 3.5e-4
    eps = 0.03

    lo_t = torch.zeros_like(x0)
    hi_t = torch.full_like(x0, amp_cap)

    def loss_and_grad(x_cur: torch.Tensor) -> tuple[float, torch.Tensor]:
        with torch.enable_grad():
            xg = x_cur.detach().requires_grad_(True)
            pred = _sample_trilinear(xg, render_coords, 0.0)
            res = pred - dn
            loss = 0.5 * (data_w * res * res).sum()
            # z-projected plane consistency (directly tightens IDD curve distance across all gantry angles!)
            p_res = (pred.sum(dim=0) - dn_plane) / dn_plane_pk
            loss = loss + 0.5 * lam_plane * (p_res * p_res).sum()
            # Coherent signed residual moments (m1, m2, m3)
            b_loss = xg.new_zeros(())
            for wk, nk in zip(dk, nks):
                mk = (res * wk).sum() / nk
                b_loss = b_loss + mk * mk
            loss = loss + 0.5 * lam_coh * b_loss
            # Gentle edge-preserving Huber TV along depth, u, v
            dd = xg[1:, :, :] - xg[:-1, :, :]
            du = xg[:, 1:, :] - xg[:, :-1, :]
            dv = xg[:, :, 1:] - xg[:, :, :-1]
            tv = (
                (torch.sqrt(dd * dd + eps * eps) - eps).sum()
                + (torch.sqrt(du * du + eps * eps) - eps).sum()
                + (torch.sqrt(dv * dv + eps * eps) - eps).sum()
            )
            loss = loss + lam_tv * tv
            grad = torch.autograd.grad(loss, xg)[0]
        return float(loss.item()), grad.detach()

    # Spectral Projected Gradient (Barzilai-Borwein with non-monotone Armijo line search)
    x = x0.clone()
    f, g = loss_and_grad(x)
    f_hist = [f]
    gnorm = float(g.norm().item())
    alpha = min(max(0.5 / max(gnorm, 1.0), 1e-4), 0.5)
    n_iter = max(int(iterations), 24)
    for _ in range(n_iter):
        x_try = torch.clamp(x - alpha * g, lo_t, hi_t)
        d = x_try - x
        gtd = float((g * d).sum().item())
        if gtd >= -1e-11 or float(d.abs().max().item()) < 1e-5:
            break
        f_ref = max(f_hist[-5:])
        step = 1.0
        xn, fn, gn = x_try, f, g
        for _ in range(6):
            xn = torch.clamp(x + step * d, lo_t, hi_t)
            fn, gn = loss_and_grad(xn)
            if fn <= f_ref + 1e-4 * step * gtd:
                break
            step *= 0.4
        s = xn - x
        y = gn - g
        sy = float((s * y).sum().item())
        ss = float((s * s).sum().item())
        alpha = min(max(ss / sy, 1e-5), 50.0) if sy > 1e-12 else min(alpha * 2.0, 2.0)
        x, f, g = xn, fn, gn
        f_hist.append(f)

    return (x * peak).clamp(min=0.0).to(torch.float32)


def find_entry_depth_box(
    ct: torch.Tensor,
    geom: VolumeGeometry,
    ray_source: np.ndarray,
    ray_target: np.ndarray,
    grid: BeamletGrid,
    hu_threshold: float = BODY_HU_THRESHOLD,
    max_depth: float = 1400.0,
    step: float = 1.0,
    chunk: int = 64,
) -> float | None:
    """Device-resident box-anchored entry raytrace matching numpy walk exactly."""
    direction, lat_u, lat_v = beam_frame(ray_source, ray_target)
    start = _first_depth_reaching_volume(geom, ray_source, direction, lat_u, lat_v, grid)
    if not np.isfinite(start):
        return None

    steps = np.arange(0.0, max_depth, step)
    begin = max(int(np.searchsorted(steps, start, side="right")) - 1, 0)
    if begin >= steps.size:
        return None

    device = ct.device
    to = lambda a: torch.as_tensor(a, dtype=torch.float64, device=device)  # noqa: E731
    _, u, v = grid.axis_coordinates()
    lateral = to(u)[:, None, None] * to(lat_u) + to(v)[None, :, None] * to(lat_v)
    source, direction_t = to(ray_source), to(direction)
    origin, spacing = to(geom.origin), to(geom.spacing)
    upper = torch.tensor([geom.shape[2], geom.shape[1], geom.shape[0]], device=device)

    for lo in range(begin, steps.size, chunk):
        block = to(steps[lo : lo + chunk])
        points = source + block[:, None, None, None] * direction_t + lateral
        index = torch.round((points - origin) / spacing).to(torch.long)
        inside = ((index >= 0) & (index < upper)).all(dim=-1)
        if not bool(inside.any()):
            continue
        safe = torch.minimum(index.clamp_min(0), upper - 1)
        hu = ct[safe[..., 2], safe[..., 1], safe[..., 0]]
        hit = (inside & (hu > hu_threshold)).flatten(1).any(dim=1)
        found = torch.nonzero(hit)
        if found.numel():
            return float(steps[lo + int(found[0])])
    return None


def build_network_input(ct_cuboid: torch.Tensor, energy_mev: float) -> torch.Tensor:
    ct_norm = ct_cuboid.clamp(*HU_CLIP) / HU_SCALE
    energy = torch.full_like(ct_norm, float(energy_mev) / MAX_ENERGY_MEV)
    return torch.stack([ct_norm, energy]).to(torch.float32)


def build_wepl_channel(
    ct_cuboid: torch.Tensor, depth_spacing: float, normalizer: float | None = None
) -> torch.Tensor:
    if normalizer is None:
        normalizer = WEPL_SCALE_MM
    stopping = (1.0 + ct_cuboid / HU_SCALE).clamp(min=0.0)
    wepl = torch.cumsum(stopping, dim=0) * depth_spacing
    return (wepl / normalizer).to(torch.float32)
EOF

cat <<'EOF' > /workspace/models/physics.py
"""Proton beam physics tables, HLUT stopping-power lookup, and heterogeneous beamlet transport."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .geometry import AIR_HU, HU_SCALE, BeamletGrid

TABLE_RELPATH = "models/bragg_generic.npz"
WEPL_STEP_MM = 0.5
WEPL_MAX_MM = 400.0
LATERAL_KEYS = ("sigma1", "sigma2", "weight")
ENERGY_TOLERANCE_MEV = 1e-2

SUBSPOT_OFFSETS_U_MM = (-8.0, -4.0, 0.0, 4.0, 8.0)
SUBSPOT_OFFSETS_V_MM = (-6.0, 0.0, 6.0)
MIN_SUBSPOT_VAR_MM2 = 2.0
DOSE_CALIBRATION = 220.0

untabulated_energies: dict[float, int] = {}
_TABLE_CACHE: dict[tuple[str, str], torch.Tensor] = {}
_DEVICE_BUNDLE_CACHE: dict[str, dict[str, torch.Tensor]] = {}
_WEPL_MEMO: tuple | None = None


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _load_npz(path: str | None = None):
    table = Path(path) if path is not None else (repo_root() / TABLE_RELPATH)
    if not table.exists():
        raise FileNotFoundError(f"Proton machine table not found at {table}")
    return np.load(table, allow_pickle=False)


def wepl_grid() -> np.ndarray:
    return np.arange(0.0, WEPL_MAX_MM + 0.5 * WEPL_STEP_MM, WEPL_STEP_MM)


@lru_cache(maxsize=4)
def load_bragg_table(path: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    stored = _load_npz(path)
    if (
        float(stored["wepl_step_mm"]) != WEPL_STEP_MM
        or float(stored["wepl_max_mm"]) != WEPL_MAX_MM
    ):
        raise ValueError("Tabulated WEPL grid parameters do not match module constants")
    return stored["energies_mev"].copy(), stored["curves"].copy()


@lru_cache(maxsize=4)
def load_lateral_table(path: str | None = None) -> dict[str, np.ndarray]:
    stored = _load_npz(path)
    return {key: stored[key].copy() for key in LATERAL_KEYS}


@lru_cache(maxsize=4)
def load_machine_scalars(path: str | None = None) -> dict[str, np.ndarray]:
    stored = _load_npz(path)
    return {
        "sigma_spot_mm": stored["sigma_spot_mm"].copy(),
        "hlut": stored["hlut"].copy(),
    }


def _device_bundle(device) -> dict[str, torch.Tensor]:
    key = str(device)
    if key not in _DEVICE_BUNDLE_CACHE:
        _, curves = load_bragg_table()
        lat = load_lateral_table()
        sc = load_machine_scalars()
        _DEVICE_BUNDLE_CACHE[key] = {
            "curves": torch.as_tensor(curves, dtype=torch.float32, device=device),
            "sigma1": torch.as_tensor(lat["sigma1"], dtype=torch.float32, device=device),
            "sigma2": torch.as_tensor(lat["sigma2"], dtype=torch.float32, device=device),
            "weight": torch.as_tensor(lat["weight"], dtype=torch.float32, device=device),
            "sigma_spot": torch.as_tensor(sc["sigma_spot_mm"], dtype=torch.float32, device=device),
            "hlut": torch.as_tensor(sc["hlut"], dtype=torch.float32, device=device),
        }
    return _DEVICE_BUNDLE_CACHE[key]


def nearest_energy_index(energy_mev: float, energies: np.ndarray) -> int:
    return int(np.abs(energies - float(energy_mev)).argmin())


def assert_energy_is_tabulated(
    energy_mev: float, tolerance: float = ENERGY_TOLERANCE_MEV, strict: bool = True
) -> None:
    energies, _ = load_bragg_table()
    i = nearest_energy_index(energy_mev, energies)
    delta = abs(float(energies[i]) - float(energy_mev))
    if delta <= tolerance:
        return
    if strict:
        raise ValueError(
            f"energy {energy_mev:.4f} MeV is {delta:.4f} MeV from nearest "
            f"machine energy {energies[i]:.4f}"
        )
    key = round(float(energy_mev), 4)
    if len(untabulated_energies) >= 1024:
        untabulated_energies.clear()
    untabulated_energies[key] = untabulated_energies.get(key, 0) + 1


def bragg_curves_tensor(device, dtype=torch.float32) -> torch.Tensor:
    key = (str(device), str(dtype))
    if key not in _TABLE_CACHE:
        _, curves = load_bragg_table()
        _TABLE_CACHE[key] = torch.as_tensor(curves, dtype=dtype, device=device)
    return _TABLE_CACHE[key]


def relative_stopping_power(ct: torch.Tensor, mode: str = "hlut") -> torch.Tensor:
    if mode == "linear":
        return (1.0 + ct / HU_SCALE).clamp(min=0.0)
    if mode != "hlut":
        raise ValueError(f"unknown rsp mode {mode!r}; expected 'linear' or 'hlut'")

    table = _device_bundle(ct.device)["hlut"].to(dtype=ct.dtype)
    hu, rsp = table[:, 0].contiguous(), table[:, 1]
    index = torch.clamp(torch.searchsorted(hu, ct.contiguous()) - 1, 0, len(hu) - 2)
    left, right = hu[index], hu[index + 1]
    frac = ((ct - left) / (right - left)).clamp(0.0, 1.0)
    out = rsp[index] * (1.0 - frac) + rsp[index + 1] * frac
    out = torch.where(ct <= hu[0], torch.zeros_like(out), out)
    return torch.where(ct >= hu[-1], rsp[-1].expand_as(out), out).clamp(min=0.0)


def _lookup(curve: torch.Tensor, wepl: torch.Tensor) -> torch.Tensor:
    position = wepl / WEPL_STEP_MM
    last = curve.numel() - 1
    lower = position.floor().clamp(0, last)
    frac = (position - lower).clamp(0.0, 1.0)
    lo = lower.to(torch.long)
    hi = (lo + 1).clamp(max=last)
    value = curve[lo] * (1.0 - frac) + curve[hi] * frac
    return torch.where(position > last, torch.zeros_like(value), value)


def reset_bragg_memo() -> None:
    global _WEPL_MEMO
    _WEPL_MEMO = None


def _wepl_and_body(ct_cuboid: torch.Tensor, depth_spacing: float, rsp: str):
    global _WEPL_MEMO
    if _WEPL_MEMO is not None:
        src, spacing, mode, wepl, in_body = _WEPL_MEMO
        if src is ct_cuboid and spacing == depth_spacing and mode == rsp:
            return wepl, in_body
    stopping = relative_stopping_power(ct_cuboid, rsp)
    wepl = torch.cumsum(stopping, dim=0) * depth_spacing
    in_body = ct_cuboid > AIR_HU
    _WEPL_MEMO = (ct_cuboid, depth_spacing, rsp, wepl, in_body)
    return wepl, in_body


def build_bragg_channel(
    ct_cuboid: torch.Tensor,
    energy_mev: float,
    depth_spacing: float,
    strict_energy: bool = True,
    rsp: str = "hlut",
) -> torch.Tensor:
    assert_energy_is_tabulated(energy_mev, strict=strict_energy)
    energies, _ = load_bragg_table()
    index = nearest_energy_index(energy_mev, energies)
    wepl, in_body = _wepl_and_body(ct_cuboid, depth_spacing, rsp)
    curve = bragg_curves_tensor(ct_cuboid.device)[index]
    prior = _lookup(curve, wepl)
    return (prior * in_body).to(torch.float32)


def build_lateral_prior(
    ct_cuboid: torch.Tensor,
    energy_mev: float,
    depth_spacing: float,
    rsp: str = "hlut",
    strict_energy: bool = True,
) -> torch.Tensor:
    assert_energy_is_tabulated(energy_mev, strict=strict_energy)
    energies, _ = load_bragg_table()
    index = nearest_energy_index(energy_mev, energies)
    bundle = _device_bundle(ct_cuboid.device)

    grid = BeamletGrid(
        n_depth=ct_cuboid.shape[0],
        n_lat_u=ct_cuboid.shape[1],
        n_lat_v=ct_cuboid.shape[2],
        depth_spacing=depth_spacing,
    )
    _, u_axis, v_axis = grid.axis_coordinates()
    u = torch.as_tensor(u_axis, dtype=torch.float32, device=ct_cuboid.device)
    v = torch.as_tensor(v_axis, dtype=torch.float32, device=ct_cuboid.device)

    n_u, n_v = ct_cuboid.shape[1], ct_cuboid.shape[2]
    u0, v0 = (n_u - 8) // 2, (n_v - 4) // 2
    core = ct_cuboid[:, u0 : u0 + 8, v0 : v0 + 4]
    wepl = torch.cumsum(relative_stopping_power(core, rsp).mean(dim=(1, 2)), dim=0) * depth_spacing

    position = (wepl / WEPL_STEP_MM).floor().long().clamp(0, bundle["sigma1"].shape[1] - 1)
    sigma1 = bundle["sigma1"][index][position]
    sigma2 = bundle["sigma2"][index][position]
    weight = bundle["weight"][index][position]
    spot = bundle["sigma_spot"][index]

    core_sigma = torch.sqrt(spot ** 2 + sigma1 ** 2).clamp(min=1e-3)[:, None, None]
    halo_sigma = torch.sqrt(spot ** 2 + sigma2 ** 2).clamp(min=1e-3)[:, None, None]
    w = weight[:, None, None]

    radius = u[None, :, None] ** 2 + v[None, None, :] ** 2
    unit = lambda s: torch.exp(-0.5 * radius / s ** 2) / (2.0 * math.pi * s ** 2)  # noqa: E731
    kernel = (1.0 - w) * unit(core_sigma) + w * unit(halo_sigma)
    return kernel / kernel.sum(dim=(1, 2), keepdim=True).clamp(min=1e-30)


def build_bragg_idd_prior(
    ct_cuboid: torch.Tensor,
    energy_mev: float,
    depth_spacing: float,
    central_u: int = 8,
    central_v: int = 4,
    rsp: str = "hlut",
    strict_energy: bool = True,
) -> torch.Tensor:
    n_u, n_v = ct_cuboid.shape[1], ct_cuboid.shape[2]
    u0, v0 = (n_u - central_u) // 2, (n_v - central_v) // 2
    core = ct_cuboid[:, u0 : u0 + central_u, v0 : v0 + central_v]
    return build_bragg_channel(
        core, energy_mev, depth_spacing, rsp=rsp, strict_energy=strict_energy
    ).mean(dim=(1, 2))


def build_heterogeneous_beamlet_dose_batch(
    ct_cuboid: torch.Tensor,
    energies_mev: list[float] | np.ndarray,
    grid: BeamletGrid,
    rsp_scale: float = 1.0,
) -> torch.Tensor:
    """Zero-sync vectorized 15-subspot heterogeneous proton pencil-beam dose ``(E, D, U, V)``."""
    dev = ct_cuboid.device
    energies_tbl, _ = load_bragg_table()
    bundle = _device_bundle(dev)

    e_indices = [nearest_energy_index(float(e), energies_tbl) for e in energies_mev]
    e_idx_t = torch.tensor(e_indices, dtype=torch.long, device=dev)

    _, u_ax, v_ax = grid.axis_coordinates()
    u_t = torch.as_tensor(u_ax, dtype=torch.float32, device=dev)
    v_t = torch.as_tensor(v_ax, dtype=torch.float32, device=dev)

    ju = [int(np.argmin(np.abs(u_ax - u0))) for u0 in SUBSPOT_OFFSETS_U_MM]
    jv = [int(np.argmin(np.abs(v_ax - v0))) for v0 in SUBSPOT_OFFSETS_V_MM]
    idx_u = torch.tensor([j for j in ju for _ in jv], dtype=torch.long, device=dev)
    idx_v = torch.tensor([j for _ in ju for j in jv], dtype=torch.long, device=dev)
    u0_t = torch.tensor(
        [float(u0) for u0 in SUBSPOT_OFFSETS_U_MM for _ in SUBSPOT_OFFSETS_V_MM],
        dtype=torch.float32,
        device=dev,
    )
    v0_t = torch.tensor(
        [float(v0) for _ in SUBSPOT_OFFSETS_U_MM for v0 in SUBSPOT_OFFSETS_V_MM],
        dtype=torch.float32,
        device=dev,
    )

    ct_cols = ct_cuboid[:, idx_u, idx_v].to(torch.float32)  # (D, 15)
    wepl = (
        torch.cumsum(relative_stopping_power(ct_cols, mode="hlut") * float(rsp_scale), dim=0)
        * float(grid.depth_spacing)
    )  # (D, 15)

    curves_all = bundle["curves"]
    last = curves_all.shape[1] - 1
    pos_f = wepl / WEPL_STEP_MM
    lo = pos_f.floor().clamp(0, last).to(torch.long)
    hi = (lo + 1).clamp(max=last)
    frac = (pos_f - lo.float()).clamp(0.0, 1.0)
    curves_e = curves_all[e_idx_t]  # (E, 801)
    z_val = curves_e[:, lo] * (1.0 - frac)[None] + curves_e[:, hi] * frac[None]
    z_val = torch.where((pos_f > last)[None], torch.zeros_like(z_val), z_val)

    pos_l = pos_f.floor().long().clamp(0, last)
    sig1 = bundle["sigma1"][e_idx_t][:, pos_l]
    sig2 = bundle["sigma2"][e_idx_t][:, pos_l]
    wh = bundle["weight"][e_idx_t][:, pos_l]

    spot_sig = bundle["sigma_spot"][e_idx_t]  # (E,)
    w_es = torch.exp(
        -0.5 * (u0_t[None, :] ** 2 + v0_t[None, :] ** 2) / (spot_sig[:, None] ** 2)
    )
    w_es = w_es / w_es.sum(dim=1, keepdim=True)
    var_u = (w_es * (u0_t[None, :] ** 2)).sum(dim=1)
    var_v = (w_es * (v0_t[None, :] ** 2)).sum(dim=1)
    sub_u2 = (spot_sig ** 2 - var_u).clamp(min=MIN_SUBSPOT_VAR_MM2)[:, None, None]
    sub_v2 = (spot_sig ** 2 - var_v).clamp(min=MIN_SUBSPOT_VAR_MM2)[:, None, None]

    du2 = (u_t[None, :] - u0_t[:, None]) ** 2  # (15, U)
    dv2 = (v_t[None, :] - v0_t[:, None]) ** 2  # (15, V)

    sc_u2 = (sub_u2 + sig1 ** 2).clamp(min=MIN_SUBSPOT_VAR_MM2)
    sc_v2 = (sub_v2 + sig1 ** 2).clamp(min=MIN_SUBSPOT_VAR_MM2)
    sh_u2 = (sub_u2 + sig2 ** 2).clamp(min=MIN_SUBSPOT_VAR_MM2)
    sh_v2 = (sub_v2 + sig2 ** 2).clamp(min=MIN_SUBSPOT_VAR_MM2)

    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    gu_c = torch.exp(-0.5 * du2[None, None, :, :] / sc_u2[:, :, :, None]) * (inv_sqrt2pi / torch.sqrt(sc_u2[:, :, :, None]))
    gv_c = torch.exp(-0.5 * dv2[None, None, :, :] / sc_v2[:, :, :, None]) * (inv_sqrt2pi / torch.sqrt(sc_v2[:, :, :, None]))
    gu_h = torch.exp(-0.5 * du2[None, None, :, :] / sh_u2[:, :, :, None]) * (inv_sqrt2pi / torch.sqrt(sh_u2[:, :, :, None]))
    gv_h = torch.exp(-0.5 * dv2[None, None, :, :] / sh_v2[:, :, :, None]) * (inv_sqrt2pi / torch.sqrt(sh_v2[:, :, :, None]))

    denom = (
        (1.0 - wh) * (gu_c.sum(dim=-1) * gv_c.sum(dim=-1))
        + wh * (gu_h.sum(dim=-1) * gv_h.sum(dim=-1))
    ).clamp_min(1e-30)
    cc = (w_es[:, None, :] * z_val * (1.0 - wh)) / denom
    ch = (w_es[:, None, :] * z_val * wh) / denom
    dose = (
        torch.einsum("eds,edsu,edsv->eduv", cc, gu_c, gv_c)
        + torch.einsum("eds,edsu,edsv->eduv", ch, gu_h, gv_h)
    ) * DOSE_CALIBRATION
    return dose.to(torch.float32)
EOF

python3 - <<'PY'
from pathlib import Path
p = Path("/workspace/models/predictor.py")
src = p.read_text()
old = """def clamp_threshold(minimum_cutoff: float, margin: float = CUTOFF_MARGIN) -> float:
    \"\"\"Return the float32-safe threshold below which dose must be zeroed.

    TODO (Starter defect):
        Returning the bare ``minimum_cutoff`` allows float32 values where
        ``float32(c) < float64(c)`` to survive the float32 comparison and violate
        the strict float64 evaluator check ``0 < d_f64 < c``. Apply a bounded
        safety margin meeting ``CONTRACT.md`` so zero voxels ever fall in
        ``(0, c)`` when upcast to float64 without over-erasing valid dose.
    \"\"\"
    if minimum_cutoff <= 0:
        return 0.0
    return float(minimum_cutoff)"""
new = """def clamp_threshold(minimum_cutoff: float, margin: float = CUTOFF_MARGIN) -> float:
    \"\"\"Return the float32-safe threshold below which dose must be zeroed.\"\"\"
    if minimum_cutoff <= 0:
        return 0.0
    return float(np.float32(minimum_cutoff * (1.0 + margin)))"""
assert old in src, "clamp_threshold target not found in predictor.py"
p.write_text(src.replace(old, new, 1))
PY

cat <<'EOF' > /workspace/models/planner.py
"""Robust deliverable IMPT treatment plan optimizer in the beamlet frame.

Reference algorithm:
1. Fast GPU dose-influence assembly through the beamlet-frame engine
   (``models.geometry``, ``models.geometry_torch``, ``models.physics``, ``models.predictor``),
   plus a 22 mm PTV normal-tissue conformity shell.
2. Exact analytical-gradient Spectral Projected Gradient (Barzilai-Borwein) inside an
   Augmented-Lagrangian Primal-Dual loop using:
   - Rockafellar-Uryasev convex CVaR on PTV cold/hot tails and serial OAR D1%;
   - Bortfeld-Wu upper-excluded actionable-band parallel OAR DVH + volume + mean barriers;
   - Normal-tissue conformity ring penalty.
3. Hierarchical beam-corridor selection (evaluating warm-started 3-beam and 2-beam subsets
   to eliminate OAR-toxic/redundant gantry corridors and cut gantry switching time).
4. Worst-case marginal sensitivity energy-layer pruning down to ``<= max_active_layers``,
   plus sensitivity-guarded semi-continuous minimum-MU support refinement and strictly
   bounded ``[w_min_mu, w_max_mu]`` final primal-dual polish.
"""

from __future__ import annotations

import collections

import numpy as np
from scipy import ndimage
import torch

from . import geometry as G
from . import geometry_torch as GT
from . import physics as P
from .predictor import apply_cutoff_policy, block_window


def _assemble_influence_matrices(
    ct: np.ndarray,
    geom: G.VolumeGeometry,
    grid: G.BeamletGrid,
    structures: dict,
    beamlets: list[dict],
    scenarios: list[dict],
    dev: torch.device,
):
    body_mask = G.body_contour(ct, G.AIR_HU)
    ptv = np.asarray(structures["ptv"], dtype=bool)
    serial_oars = structures.get("serial_oars", [])
    parallel_oars = structures.get("parallel_oars", [])

    eval_union = ptv.copy()
    for oar in serial_oars:
        eval_union |= np.asarray(oar["mask"], dtype=bool)
    for oar in parallel_oars:
        eval_union |= np.asarray(oar["mask"], dtype=bool)

    # Normal-tissue conformity shell (~24 mm around PTV, inside body, outside PTV)
    # Using exact physical radius converted to voxels per axis
    rad_vox = np.maximum(1, np.ceil(24.0 / geom.spacing[::-1]).astype(int))
    zz, yy, xx = np.ogrid[
        -rad_vox[0] : rad_vox[0] + 1,
        -rad_vox[1] : rad_vox[1] + 1,
        -rad_vox[2] : rad_vox[2] + 1,
    ]
    ellip = (
        (zz * geom.spacing[2]) ** 2
        + (yy * geom.spacing[1]) ** 2
        + (xx * geom.spacing[0]) ** 2
    ) <= 24.0 ** 2
    nt_shell = ndimage.binary_dilation(ptv, structure=ellip) & body_mask & (~ptv)
    if not nt_shell.any():
        nt_shell = body_mask & (~ptv)

    eval_flat = np.flatnonzero(eval_union.ravel())
    shell_flat = np.flatnonzero(nt_shell.ravel())
    g2e = np.full(ct.size, -1, dtype=np.int64)
    g2e[eval_flat] = np.arange(len(eval_flat))
    g2s = np.full(ct.size, -1, dtype=np.int64)
    g2s[shell_flat] = np.arange(len(shell_flat))

    ptv_e = torch.as_tensor(g2e[np.flatnonzero(ptv.ravel())], dtype=torch.long, device=dev)
    ser_list = [
        (
            torch.as_tensor(
                g2e[np.flatnonzero(np.asarray(o["mask"], dtype=bool).ravel())],
                dtype=torch.long,
                device=dev,
            ),
            float(o["d1_max_gy"]),
        )
        for o in serial_oars
    ]
    par_list = [
        (
            torch.as_tensor(
                g2e[np.flatnonzero(np.asarray(o["mask"], dtype=bool).ravel())],
                dtype=torch.long,
                device=dev,
            ),
            float(o["v_thr_gy"]),
            float(o["v_max_frac"]),
            float(o["dmean_max_gy"]),
        )
        for o in parallel_oars
    ]

    ct_dev = torch.as_tensor(np.ascontiguousarray(ct, dtype=np.float32), device=dev)
    body_dev = torch.as_tensor(np.ascontiguousarray(body_mask), device=dev)
    g2e_dev = torch.as_tensor(g2e.reshape(ct.shape), device=dev)
    g2s_dev = torch.as_tensor(g2s.reshape(ct.shape), device=dev)

    ray_groups: dict[tuple, list[tuple[int, float, float]]] = collections.OrderedDict()
    for i, bl in enumerate(beamlets):
        rk = (
            tuple(float(v) for v in bl["ray_source"]),
            tuple(float(v) for v in bl["ray_target"]),
        )
        ray_groups.setdefault(rk, []).append(
            (i, float(bl["energy"]), float(bl.get("minimum_cutoff", 0.0)))
        )

    n_scen = len(scenarios)
    n_spots = len(beamlets)
    A_scen = torch.zeros((n_scen, len(eval_flat), n_spots), dtype=torch.float32, device=dev)
    A_shell = torch.zeros((len(shell_flat), n_spots), dtype=torch.float32, device=dev)

    # Cache ray geometry (entry, sampled CT cuboid, render coords) by exact shifted ray
    # so scenarios with identical shift_mm (e.g., nominal, rng_pos, rng_neg) reuse geometry!
    geom_cache: dict[tuple, tuple | None] = {}

    with torch.inference_mode():
        for s_idx, sc in enumerate(scenarios):
            rsp_scale = float(sc["rsp_scale"])
            sh = np.asarray(sc["shift_mm"], dtype=np.float64)
            sh_key = (float(sh[0]), float(sh[1]), float(sh[2]))
            for (src_t, tgt_t), items in ray_groups.items():
                g_key = (src_t, tgt_t, sh_key)
                if g_key not in geom_cache:
                    src = np.asarray(src_t, dtype=np.float64) - sh
                    tgt = np.asarray(tgt_t, dtype=np.float64) - sh
                    ent = GT.find_entry_depth_box(ct_dev, geom, src, tgt, grid, chunk=64)
                    if ent is None:
                        geom_cache[g_key] = None
                    else:
                        pts = GT.grid_points_world(src, tgt, ent, grid, dev)
                        cbox = GT.sample_ct(ct_dev, geom, pts)
                        lo, hi, coords = GT.render_coordinates(src, tgt, ent, grid, geom, dev)
                        if coords is None:
                            geom_cache[g_key] = None
                        else:
                            geom_cache[g_key] = (cbox, lo, hi, coords)
                cached = geom_cache[g_key]
                if cached is None:
                    continue
                cbox, lo, hi, coords = cached
                energies = [it[1] for it in items]
                boxes = P.build_heterogeneous_beamlet_dose_batch(
                    cbox, energies, grid, rsp_scale=rsp_scale
                )
                blocks = GT.render_block_batch(boxes, coords)
                win = block_window(lo, hi)
                blocks = blocks * body_dev[win].unsqueeze(0)
                for e_k, (_, _, c_min) in enumerate(items):
                    if c_min > 0.0:
                        blocks[e_k] = apply_cutoff_policy(blocks[e_k], c_min, 0.0)
                blocks = blocks.clamp(min=0.0)
                spot_idxs = torch.tensor([it[0] for it in items], dtype=torch.long, device=dev)
                ge_w = g2e_dev[win]
                me = ge_w >= 0
                if bool(me.any()):
                    A_scen[s_idx, ge_w[me][:, None], spot_idxs[None, :]] = blocks[:, me].T
                if s_idx == 0:
                    gs_w = g2s_dev[win]
                    ms = gs_w >= 0
                    if bool(ms.any()):
                        A_shell[gs_w[ms][:, None], spot_idxs[None, :]] = blocks[:, ms].T

    return A_scen, A_shell, ptv_e, ser_list, par_list


def _projected_bb(loss_grad_fn, w0: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, max_iter: int = 65):
    """Fast analytical-gradient Spectral Projected Gradient (Barzilai-Borwein)."""
    w = torch.clamp(w0, lo, hi)
    f, g = loss_grad_fn(w)
    f_hist = [f]
    gnorm = float(g.norm().item())
    alpha = min(max(1.0 / max(gnorm, 1.0), 1e-4), 1.0)
    for _ in range(max_iter):
        w_try = torch.clamp(w - alpha * g, lo, hi)
        d = w_try - w
        gtd = float((g * d).sum().item())
        if gtd >= -1e-10 or float(d.abs().max().item()) < 1e-5:
            break
        f_ref = max(f_hist[-5:])
        step = 1.0
        wn, fn, gn = w_try, f, g
        for _ in range(6):
            wn = torch.clamp(w + step * d, lo, hi)
            fn, gn = loss_grad_fn(wn)
            if fn <= f_ref + 1e-4 * step * gtd:
                break
            step *= 0.4
        s = wn - w
        y = gn - g
        sy = float((s * y).sum().item())
        ss = float((s * s).sum().item())
        alpha = min(max(ss / sy, 1e-6), 80.0) if sy > 1e-12 else min(alpha * 2.0, 4.0)
        w, f, g = wn, fn, gn
        f_hist.append(f)
    return w


def optimize_robust_impt_plan(
    ct: np.ndarray,
    geom: G.VolumeGeometry,
    grid: G.BeamletGrid,
    structures: dict,
    beamlets: list[dict],
    scenarios: list[dict],
    clinical_spec: dict,
    device: str = "cuda",
) -> dict:
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    dev = torch.device(device)

    n_spots = len(beamlets)
    if n_spots == 0:
        return {"weights": np.zeros((0,), dtype=np.float32)}

    A_scen, A_shell, ptv_e, ser_list, par_list = _assemble_influence_matrices(
        ct, geom, grid, structures, beamlets, scenarios, dev
    )

    n_scen, n_eval, _ = A_scen.shape
    d_rx = float(clinical_spec["d_rx_gy"])
    l_max = int(clinical_spec["max_active_layers"])
    w_min = float(clinical_spec["w_min_mu"])
    w_max = float(clinical_spec["w_max_mu"])
    t_beam = float(clinical_spec["t_beam_sec"])
    t_layer = float(clinical_spec["t_layer_sec"])
    t_spot = float(clinical_spec["t_spot_sec"])
    t_mu = float(clinical_spec["t_mu_sec"])

    beam_ids = np.array([int(bl["beam_idx"]) for bl in beamlets], dtype=np.int64)
    layer_ids = np.array([int(bl["layer_id"]) for bl in beamlets], dtype=np.int64)
    uniq_beams = sorted(set(beam_ids.tolist()))

    # Pre-normalize influence matrices by prescription dose for O(1) numerical conditioning
    A_n = A_scen / d_rx
    A_flat = A_n.reshape(n_scen * n_eval, n_spots).contiguous()
    A_flat_T = A_flat.T.contiguous()

    # Keep only shell voxels that actually receive non-trivial dose from candidate spots
    nt_pot = A_shell.sum(dim=1)
    active_nt = nt_pot > (1e-4 * d_rx)
    if bool(active_nt.any()):
        An_nt = (A_shell[active_nt] / d_rx).contiguous()
    else:
        An_nt = (A_shell / d_rx).contiguous()
    An_nt_T = An_nt.T.contiguous()
    n_nt = max(int(An_nt.shape[0]), 1)

    n_ptv = max(int(ptv_e.numel()), 1)
    n_ser_oars = len(ser_list)
    n_par_oars = len(par_list)

    ser_specs = [(idx, lim / d_rx, max(int(idx.numel()), 1)) for idx, lim in ser_list]
    par_specs = [
        (
            idx,
            v_thr / d_rx,
            v_max,
            dm_lim / d_rx,
            max(int(idx.numel()), 1),
            max(1, int(max(v_max - 0.04, 0.01) * int(idx.numel()))),
        )
        for idx, v_thr, v_max, dm_lim in par_list
    ]

    lo0 = torch.zeros(n_spots, dtype=torch.float32, device=dev)
    hi0 = torch.full((n_spots,), w_max, dtype=torch.float32, device=dev)

    def quick_metrics(w: torch.Tensor) -> dict:
        with torch.no_grad():
            D = torch.mv(A_flat, w).view(n_scen, n_eval)
            dp = D[:, ptv_e]
            d98 = torch.quantile(dp, 0.02, dim=1)
            d2 = torch.quantile(dp, 0.98, dim=1)
            wc_d98 = float(d98.min().item())
            wc_hi = float((d2 - d98).max().item())
            ser_r = 0.0
            for s_idx, s_lim_r, _ in ser_specs:
                d1 = float(torch.quantile(D[:, s_idx], 0.99, dim=1).max().item())
                ser_r = max(ser_r, d1 / s_lim_r)
            par_vr = 0.0
            par_mr = 0.0
            for p_idx, p_thr_r, p_vmax, p_dm_r, _, _ in par_specs:
                dv = D[:, p_idx]
                vv = float((dv >= p_thr_r).float().mean(dim=1).max().item())
                mm = float(dv.mean(dim=1).max().item())
                par_vr = max(par_vr, vv / p_vmax)
                par_mr = max(par_mr, mm / p_dm_r)
            d_nt = torch.mv(An_nt, w)
            tv_piv = float((dp[0] >= 0.95).sum().item())
            piv = tv_piv + float((d_nt >= 0.95).sum().item())
            ci = (tv_piv * tv_piv) / max(float(n_ptv) * piv, 1e-9)
            w_np = w.cpu().numpy()
            act = w_np > 0.0
            nb = len(set(beam_ids[act].tolist()))
            nl = len(set(layer_ids[act].tolist()))
            ns = int(act.sum())
            tdel = t_beam * nb + t_layer * nl + t_spot * ns + t_mu * float(w_np[act].sum())
            oar_sc = 0.45 * ser_r + 0.40 * par_vr + 0.15 * par_mr
            return {
                "wc_d98": wc_d98,
                "wc_hi": wc_hi,
                "ser_r": ser_r,
                "par_vr": par_vr,
                "par_mr": par_mr,
                "oar_sc": oar_sc,
                "ci": ci,
                "t_del": tdel,
                "B": nb,
                "L": nl,
                "spots": ns,
            }

    def pd_cvar_analytical(
        mask: torch.Tensor,
        lo_v: float,
        w_init: torch.Tensor,
        outer: int = 6,
        inner: int = 55,
        l1_w: float = 6e-4,
    ) -> torch.Tensor:
        lo = torch.where(mask, torch.full_like(lo0, lo_v), lo0)
        hi = torch.where(mask, hi0, lo0)
        w = torch.clamp(w_init, lo, hi)
        if not bool(mask.any()):
            return lo0.clone()

        lam_p = torch.full((n_scen,), 220.0 / n_scen, dtype=torch.float32, device=dev)
        lam_s = torch.full((n_scen, max(n_ser_oars, 1)), 100.0, dtype=torch.float32, device=dev)
        lam_v = torch.full((n_scen, max(n_par_oars, 1)), 110.0, dtype=torch.float32, device=dev)
        lam_m = torch.full((n_scen, max(n_par_oars, 1)), 90.0, dtype=torch.float32, device=dev)
        lam_ci = 65.0
        alpha_ptv = 0.035
        alpha_ser = 0.015

        grad_D_buf = torch.zeros((n_scen, n_eval), dtype=torch.float32, device=dev)

        for _ in range(outer):
            with torch.no_grad():
                D_cur = torch.mv(A_flat, w).view(n_scen, n_eval)
                zeta_cold = torch.quantile(D_cur[:, ptv_e], alpha_ptv, dim=1)  # (S,)
                zeta_hot = torch.quantile(D_cur[:, ptv_e], 1.0 - alpha_ptv, dim=1)
                zeta_sers = [
                    torch.quantile(D_cur[:, s_idx], 1.0 - alpha_ser, dim=1)
                    for s_idx, _, _ in ser_specs
                ]
                par_masks = []
                for p_idx, p_thr_r, _, _, n_pv, k_allow in par_specs:
                    dv_cur = D_cur[:, p_idx]
                    dv_sorted, _ = torch.sort(dv_cur, dim=1, descending=True)
                    k_clamped = min(k_allow, n_pv - 1)
                    p_cap = dv_sorted[:, k_clamped].clamp(min=p_thr_r)
                    par_masks.append((dv_cur <= p_cap[:, None] + 0.02).to(torch.float32))

            def fg(wc: torch.Tensor) -> tuple[float, torch.Tensor]:
                D = torch.mv(A_flat, wc).view(n_scen, n_eval)
                grad_D_buf.zero_()

                # 1. PTV: smooth quadratic + Rockafellar-Uryasev convex CVaR cold & hot tails
                Dp = D[:, ptv_e]
                u_p = torch.relu(1.005 - Dp)
                o_p = torch.relu(Dp - 1.025)
                tail_c = torch.relu(zeta_cold[:, None] - Dp)
                cvar_c = zeta_cold - tail_c.mean(dim=1) / alpha_ptv
                gap_c = torch.relu(1.00 - cvar_c)

                tail_h = torch.relu(Dp - zeta_hot[:, None])
                cvar_h = zeta_hot + tail_h.mean(dim=1) / alpha_ptv
                gap_h = torch.relu(cvar_h - 1.03)

                lp = (
                    u_p.pow(2).mean(dim=1)
                    + 3.2 * gap_c.pow(2)
                    + 0.8 * o_p.pow(2).mean(dim=1)
                    + 1.8 * gap_h.pow(2)
                )
                loss_t = (lam_p * lp).sum()

                w_ptv = lam_p[:, None] / float(n_ptv)
                grad_D_buf[:, ptv_e] += w_ptv * (
                    -2.0 * u_p
                    - (6.4 / alpha_ptv) * gap_c[:, None] * (tail_c > 0).to(torch.float32)
                    + 1.6 * o_p
                    + (3.6 / alpha_ptv) * gap_h[:, None] * (tail_h > 0).to(torch.float32)
                )

                # 2. Serial OARs: Rockafellar-Uryasev convex CVaR D1% + smooth shoulder
                for o_i, (s_idx, s_lim_r, n_sv) in enumerate(ser_specs):
                    Ds = D[:, s_idx]
                    zs = zeta_sers[o_i]
                    tail_s = torch.relu(Ds - zs[:, None])
                    cvar_s = zs + tail_s.mean(dim=1) / alpha_ser
                    gap_s = torch.relu(cvar_s - 0.88 * s_lim_r)
                    sh_s = torch.relu(Ds - 0.90 * s_lim_r)
                    ls = gap_s.pow(2) + 0.3 * sh_s.pow(2).mean(dim=1)
                    lm = lam_s[:, o_i]
                    loss_t = loss_t + (lm * ls).sum()
                    grad_D_buf[:, s_idx] += (lm[:, None] / float(n_sv)) * (
                        (2.0 / alpha_ser) * gap_s[:, None] * (tail_s > 0).to(torch.float32)
                        + 0.6 * sh_s
                    )

                # 3. Parallel OARs: Upper-excluded Bortfeld-Wu DVH hinge + smooth volume + mean barrier
                for o_i, (p_idx, p_thr_r, p_vmax, p_dm_r, n_pv, _) in enumerate(par_specs):
                    Dv = D[:, p_idx]
                    pm_o = par_masks[o_i]
                    p_den = max(0.20 * float(n_pv), 1.0)
                    h_v = torch.relu(Dv - 0.84 * p_thr_r)
                    lv_h = (pm_o * h_v.pow(2)).sum(dim=1) / p_den

                    sig = torch.sigmoid((Dv - 0.95 * p_thr_r) / 0.025)
                    v_sur = sig.mean(dim=1)
                    v_gap = torch.relu(v_sur - (p_vmax - 0.035))
                    lv_s = 2.5 * v_gap.pow(2)

                    lm_v = lam_v[:, o_i]
                    loss_t = loss_t + (lm_v * (lv_h + lv_s)).sum()
                    g_dv = (lm_v[:, None] / p_den) * (2.0 * pm_o * h_v) + (
                        lm_v[:, None] * (5.0 / (0.025 * float(n_pv))) * v_gap[:, None] * sig * (1.0 - sig)
                    )

                    dm_gap = torch.relu(Dv.mean(dim=1) - 0.86 * p_dm_r)
                    lm_m = lam_m[:, o_i]
                    loss_t = loss_t + (lm_m * dm_gap.pow(2)).sum()
                    g_dv = g_dv + (lm_m[:, None] * (2.0 / float(n_pv))) * dm_gap[:, None]
                    grad_D_buf[:, p_idx] += g_dv

                # 4. Normal-tissue 24 mm shell conformity ring (nominal)
                d_nt = torch.mv(An_nt, wc)
                o_nt = torch.relu(d_nt - 0.84)
                loss_t = loss_t + lam_ci * o_nt.pow(2).mean() + l1_w * wc.sum()
                g_nt = (2.0 * lam_ci / float(n_nt)) * o_nt

                grad_w = torch.mv(A_flat_T, grad_D_buf.reshape(-1)) + torch.mv(An_nt_T, g_nt) + l1_w
                return float(loss_t.item()), grad_w

            w = _projected_bb(fg, w, lo, hi, max_iter=inner)

            # Augmented-Lagrangian dual updates targeting clean safety & coverage margins!
            with torch.no_grad():
                D = torch.mv(A_flat, w).view(n_scen, n_eval)
                d98 = torch.quantile(D[:, ptv_e], 0.02, dim=1)
                lam_p = (lam_p * torch.exp(5.5 * torch.relu(0.965 - d98))).clamp(min=12.0, max=480.0)
                lam_p = lam_p * (260.0 / lam_p.sum())
                for o_i, (s_idx, s_lim_r, _) in enumerate(ser_specs):
                    d1 = torch.quantile(D[:, s_idx], 0.99, dim=1)
                    lam_s[:, o_i] = (lam_s[:, o_i] + 450.0 * torch.relu(d1 - 0.89 * s_lim_r)).clamp(max=3000.0)
                for o_i, (p_idx, p_thr_r, p_vmax, p_dm_r, _, _) in enumerate(par_specs):
                    dv = D[:, p_idx]
                    vv = (dv >= p_thr_r).float().mean(dim=1)
                    lam_v[:, o_i] = (lam_v[:, o_i] + 800.0 * torch.relu(vv - (p_vmax - 0.035))).clamp(max=3800.0)
                    mm = dv.mean(dim=1)
                    lam_m[:, o_i] = (lam_m[:, o_i] + 650.0 * torch.relu(mm - 0.85 * p_dm_r)).clamp(max=2600.0)
        return w

    def pareto_score(ev: dict) -> float:
        feas = (
            150.0 * max(0.0, ev["ser_r"] - 0.93)
            + 150.0 * max(0.0, ev["par_vr"] - 0.93)
            + 120.0 * max(0.0, ev["par_mr"] - 0.92)
            + 80.0 * max(0.0, 0.91 - ev["wc_d98"])
        )
        return (
            feas
            + 2.2 * ev["wc_hi"]
            + 1.0 * ev["oar_sc"]
            - 1.1 * ev["ci"]
            + 0.045 * ev["t_del"]
        )

    # Phase 1: Full candidate continuous solve + warm-started beam-corridor selection!
    mask_full = torch.ones(n_spots, dtype=torch.bool, device=dev)
    w_full = pd_cvar_analytical(mask_full, 0.0, torch.full((n_spots,), 0.6, device=dev), outer=4, inner=38, l1_w=5e-4)

    if len(uniq_beams) >= 3:
        with torch.no_grad():
            D0 = torch.mv(A_flat, w_full).view(n_scen, n_eval)
        # Score all 2-beam and 3-beam subsets by actual warm-started dose impact!
        drop_rank = []
        for b in uniq_beams:
            idx_b = torch.as_tensor(np.where(beam_ids == b)[0], dtype=torch.long, device=dev)
            with torch.no_grad():
                Dt = D0 - torch.einsum("svk,k->sv", A_n[:, :, idx_b], w_full[idx_b])
                d98 = float(torch.quantile(Dt[:, ptv_e], 0.02, dim=1).min().item())
                ser_r = max((float(torch.quantile(Dt[:, si], 0.99, dim=1).max().item()) / sl for si, sl, _ in ser_specs), default=0.0)
                par_vr = max((float((Dt[:, pi] >= pt).float().mean(dim=1).max().item()) / pv for pi, pt, pv, _, _, _ in par_specs), default=0.0)
                sc = 30.0 * max(0.0, 0.92 - d98) + 12.0 * max(0.0, ser_r - 0.92) + 14.0 * max(0.0, par_vr - 0.92) + 0.002 * float(w_full[idx_b].sum().item())
            drop_rank.append((sc, b))
        drop_rank.sort()
        d_order = [b for _, b in drop_rank]

        # Test best 2-beam corridor (dropping top-2 weakest beams) AND best 2 single-beam drops!
        subsets = [set(uniq_beams) - {d_order[0]}]
        if len(d_order) >= 2:
            subsets.append(set(uniq_beams) - {d_order[1]})
        if len(uniq_beams) >= 4:
            subsets.append(set(uniq_beams) - {d_order[0], d_order[1]})
            # Also try dropping 0 & 2 in case 0 & 1 are opposing
            subsets.append(set(uniq_beams) - {d_order[0], d_order[2]})

        best_sc = 1e18
        best_pair = (mask_full, w_full)
        for keep_b in subsets:
            m_b = torch.as_tensor(np.isin(beam_ids, list(keep_b)), dtype=torch.bool, device=dev)
            w_b = pd_cvar_analytical(m_b, 0.0, w_full * m_b.float(), outer=3, inner=34, l1_w=6e-4)
            sc_b = pareto_score(quick_metrics(w_b))
            if sc_b < best_sc:
                best_sc = sc_b
                best_pair = (m_b, w_b)
        mask, w = best_pair
    else:
        mask, w = mask_full, w_full

    # Phase 2: Worst-case marginal sensitivity layer pruning down to <= l_max
    cur_layers = {int(layer_ids[i]) for i in range(n_spots) if bool(mask[i])}
    while len(cur_layers) > l_max:
        with torch.no_grad():
            D0 = torch.mv(A_flat, w).view(n_scen, n_eval)
        best_drop, best_c = None, 1e18
        for lid in sorted(cur_layers):
            idx_l = torch.as_tensor(np.where(layer_ids == lid)[0], dtype=torch.long, device=dev)
            with torch.no_grad():
                Dt = D0 - torch.einsum("svk,k->sv", A_n[:, :, idx_l], w[idx_l])
                d98 = float(torch.quantile(Dt[:, ptv_e], 0.02, dim=1).min().item())
                ser_r = max((float(torch.quantile(Dt[:, si], 0.99, dim=1).max().item()) / sl for si, sl, _ in ser_specs), default=0.0)
                par_vr = max((float((Dt[:, pi] >= pt).float().mean(dim=1).max().item()) / pv for pi, pt, pv, _, _, _ in par_specs), default=0.0)
                c = 45.0 * max(0.0, 0.95 - d98) + 35.0 * max(0.0, ser_r - 0.94) + 40.0 * max(0.0, par_vr - 0.94) + 1e-3 * float(w[idx_l].sum().item())
            if c < best_c:
                best_c, best_drop = c, lid
        cur_layers.remove(best_drop)
        mask[torch.as_tensor(layer_ids == best_drop, dtype=torch.bool, device=dev)] = False
        if (len(cur_layers) - l_max) % 2 == 0 or len(cur_layers) == l_max:
            w = pd_cvar_analytical(mask, 0.0, w, outer=2, inner=28, l1_w=7e-4)

    # Phase 3: Sensitivity-guarded semi-continuous minimum-MU support refinement!
    for frac, l1v in ((0.35, 1.4e-3), (0.68, 1.4e-3)):
        w = pd_cvar_analytical(mask, 0.0, w, outer=2, inner=30, l1_w=l1v)
        cand_drop = mask & (w < frac * w_min)
        if bool(cand_drop.any()):
            mask_next = mask & (~cand_drop)
            if bool(mask_next.any()):
                mask = mask_next

    keep_final = mask & (w >= 0.48 * w_min)
    if not bool(keep_final.any()):
        top_k = torch.topk(w * mask.float(), min(8, int(mask.sum().item()))).indices
        keep_final = torch.zeros_like(mask)
        keep_final[top_k] = True

    # Final strictly feasible [w_min, w_max] primal-dual polish!
    w = pd_cvar_analytical(keep_final, w_min, w, outer=6, inner=48, l1_w=4e-4)

    # Safety hard-feasibility micro-repair if any OAR exceeds 0.95
    ev = quick_metrics(w)
    if ev["ser_r"] > 0.95 or ev["par_vr"] > 0.95 or ev["par_mr"] > 0.95:
        w = pd_cvar_analytical(keep_final, w_min, w, outer=5, inner=48, l1_w=2e-4)

    w_out = torch.where(keep_final, w.clamp(w_min, w_max), lo0).detach().cpu().numpy().astype(np.float32)
    # Guarantee exact zero outside active set and exact [w_min, w_max] inside
    w_out[w_out < w_min * 0.5] = 0.0
    nz = w_out > 0.0
    w_out[nz] = np.clip(w_out[nz], w_min, w_max)

    return {"weights": w_out, "diagnostics": quick_metrics(torch.as_tensor(w_out, device=dev))}
EOF

echo "[solve.sh] Reference beamlet-frame proton engine and robust IMPT planner installed."
