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
    """Trilinear interpolation of 3D ``volume`` at continuous array-axis ``coords (..., 3)``.

    Must match exact constant-fill trilinear semantics (``scipy.ndimage.map_coordinates``
    with ``order=1, mode="constant", cval=fill_value``): any coordinate outside
    ``[0, size - 1]`` on any axis must evaluate to exactly ``fill_value`` with no
    border-shell blending.

    TODO (Starter defect):
        ``F.grid_sample(padding_mode="zeros", align_corners=True)`` blends the
        outermost half-voxel shell toward zero outside ``[0, size - 1]`` instead
        of returning ``fill_value`` strictly outside the closed index domain.
        Fix this so edge-shell voxels strictly match constant-fill trilinear
        interpolation.
    """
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
    return out + fill_value


def _world_to_index(
    geom: VolumeGeometry, points_world: torch.Tensor, device
) -> torch.Tensor:
    """World ``(..., 3)`` in ``(x, y, z)`` -> continuous array-axis index ``(z, y, x)``."""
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
    """World coordinates ``(*grid.shape, 3)`` in float64 ordered ``(depth, u, v)``."""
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
    """Trilinear sampling of 3D ``volume (z, y, x)`` at world points."""
    return _sample_trilinear(
        volume, _world_to_index(geom, points_world, volume.device), fill_value
    )


def sample_ct(
    ct: torch.Tensor, geom: VolumeGeometry, points_world: torch.Tensor
) -> torch.Tensor:
    """Sample CT Hounsfield values on the beamlet cuboid; ``AIR_HU`` outside volume."""
    return sample_volume(ct, geom, points_world, AIR_HU)


def sample_dose(
    dose: torch.Tensor, geom: VolumeGeometry, points_world: torch.Tensor
) -> torch.Tensor:
    """Sample a 3D dose map onto the beamlet cuboid; ``0.0`` outside volume."""
    return sample_volume(dose, geom, points_world, 0.0)


def render_coordinates(
    ray_source: np.ndarray,
    ray_target: np.ndarray,
    entry_depth: float,
    grid: BeamletGrid,
    geom: VolumeGeometry,
    device,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor | None]:
    """Compute ``(lo, hi, coords)`` mapping CT voxels in the bounding box into cuboid indices."""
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
    """Render beamlet cuboid ``(D, U, V)`` onto its CT bounding box ``(Bz, By, Bx)``."""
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
    """Render a batch of cuboids ``(E, D, U, V)`` sharing ``coords (Bz, By, Bx, 3)`` -> ``(E, Bz, By, Bx)``."""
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
    """Render a beamlet cuboid back onto the full CT grid ``(z, y, x)``."""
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
    """Compute a non-negative beamlet-frame cuboid whose rendered CT dose reproduces ``dose``.

    TODO (Starter stub):
        Currently returns only the naive forward sample ``S(dose)``, which suffers
        from severe sub-voxel resampling/rendering blur, Bragg-peak attenuation,
        and coherent signed residual bias. Implement a physically regular,
        non-negative inverse pre-compensation solver on ``dose.device`` meeting
        all Part I fidelity, IDD, coherent-bias, and box-regularity targets in
        ``CONTRACT.md``.
    """
    points = grid_points_world(ray_source, ray_target, entry_depth, grid, dose.device)
    return sample_dose(dose, geom, points).clamp(min=0.0)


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
    """Device-resident box-anchored entry raytrace matching ``models.geometry.find_entry_depth_box`` exactly.

    TODO:
        Implement the device-resident entry walk on ``ct.device`` matching
        ``models.geometry.find_entry_depth_box`` with exact ``==`` parity.
    """
    raise NotImplementedError("Implement device-resident find_entry_depth_box in models/geometry_torch.py")


def build_network_input(ct_cuboid: torch.Tensor, energy_mev: float) -> torch.Tensor:
    """Build normalized ``(2, D, U, V)`` ``[CT, energy]`` tensor on device."""
    ct_norm = ct_cuboid.clamp(*HU_CLIP) / HU_SCALE
    energy = torch.full_like(ct_norm, float(energy_mev) / MAX_ENERGY_MEV)
    return torch.stack([ct_norm, energy]).to(torch.float32)


def build_wepl_channel(
    ct_cuboid: torch.Tensor, depth_spacing: float, normalizer: float | None = None
) -> torch.Tensor:
    """Linear water-equivalent path length channel along beam depth."""
    if normalizer is None:
        normalizer = WEPL_SCALE_MM
    stopping = (1.0 + ct_cuboid / HU_SCALE).clamp(min=0.0)
    wepl = torch.cumsum(stopping, dim=0) * depth_spacing
    return (wepl / normalizer).to(torch.float32)
