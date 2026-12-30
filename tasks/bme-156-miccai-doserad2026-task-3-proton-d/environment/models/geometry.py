"""Geometry-only beamlet localization in the ray-aligned beamlet frame.

Every quantity here is derived strictly from beam geometry (``ray_source``,
``ray_target``, ``energy``) and the patient CT volume.

Coordinate conventions
----------------------
* NumPy arrays are indexed ``(z, y, x)``; world coordinates and
  :class:`VolumeGeometry` origins/spacings are ordered ``(x, y, z)`` in mm.
* Each beamlet is aligned to an orthonormal frame ``(depth, lat_u, lat_v)``
  where ``depth`` runs along ``ray_target - ray_source``, ``lat_v`` is world z
  (perpendicular to transverse rays), and ``lat_u = depth x lat_v`` completes a
  right-handed basis.
* The cuboid is anchored where the full lateral beamlet box first enters
  tissue (``HU > BODY_HU_THRESHOLD``), ensuring continuous localization even
  for grazing rays.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HU_CLIP = (-1000.0, 2000.0)
HU_SCALE = 1000.0
MAX_ENERGY_MEV = 250.0
WEPL_SCALE_MM = 300.0
BODY_HU_THRESHOLD = -500.0
AIR_HU = -1024.0


def body_contour(ct: np.ndarray, air_hu: float = AIR_HU) -> np.ndarray:
    """Return boolean patient body mask ``(z, y, x)``.

    TODO (Starter defect):
        Currently applies a bare HU threshold ``ct > air_hu``, which punches
        holes through enclosed internal air cavities (trachea, bowel gas,
        sinuses) that lie inside the patient contour and carry physical dose.
        Implement per-axial-slice 2D interior hole closing so enclosed pockets
        are included while external air connected to any in-plane slice border
        remains excluded (do NOT use 3D fill, which would close pockets venting
        to the border on their own slice).
    """
    return np.asarray(ct > air_hu, dtype=bool)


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

    origin: np.ndarray  # world (x, y, z) of voxel [0, 0, 0] in mm
    spacing: np.ndarray  # voxel spacing (x, y, z) in mm
    shape: tuple[int, int, int]  # numpy array shape (z, y, x)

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
        """World ``(..., 3)`` in ``(x, y, z)`` -> continuous index ``(..., 3)`` in ``(x, y, z)``."""
        return (points_world - self.origin) / self.spacing


def beam_frame(
    ray_source: np.ndarray, ray_target: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal beamlet frame ``(direction, lat_u, lat_v)`` in world mm."""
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
    """Lower bound on depth at which any lateral box sample can enter the volume."""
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
    """First depth (mm) at which any sample across the lateral box exceeds ``hu_threshold``.

    Uses nearest-neighbour rounding with out-of-volume voxels treated as ``AIR_HU``.
    Returns ``None`` if the box never intersects tissue within ``[0, max_depth)``.
    """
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
    """Clamped CT index bounds ``(lo, hi)`` in ``(x, y, z)`` covering the beamlet box."""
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
