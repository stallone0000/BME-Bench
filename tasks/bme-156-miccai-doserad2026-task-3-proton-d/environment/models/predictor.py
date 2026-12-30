"""Beamlet-frame inference engine: CT + beam requests -> clinical CT-grid dose volumes."""

from __future__ import annotations

import collections
import threading
from dataclasses import dataclass

import numpy as np
import torch

from . import geometry_torch as GT
from . import physics as P
from .geometry import (
    AIR_HU,
    BeamletGrid,
    VolumeGeometry,
    beam_frame,
    body_contour,
    find_entry_depth_box,
)


@dataclass(frozen=True)
class BeamletRequest:
    """One proton beamlet dose request."""

    ray_source: tuple[float, float, float]
    ray_target: tuple[float, float, float]
    energy: float
    output_file_idx: int = 0
    idx_in_output: int = 0
    minimum_cutoff: float = 0.0
    rsp_scale: float = 1.0


CUTOFF_MARGIN = 1.0e-5


def clamp_threshold(minimum_cutoff: float, margin: float = CUTOFF_MARGIN) -> float:
    """Return the float32-safe threshold below which dose must be zeroed.

    TODO (Starter defect):
        Returning the bare ``minimum_cutoff`` allows float32 values where
        ``float32(c) < float64(c)`` to survive the float32 comparison and violate
        the strict float64 evaluator check ``0 < d_f64 < c``. Apply a bounded
        safety margin meeting ``CONTRACT.md`` so zero voxels ever fall in
        ``(0, c)`` when upcast to float64 without over-erasing valid dose.
    """
    if minimum_cutoff <= 0:
        return 0.0
    return float(minimum_cutoff)


def apply_cutoff_policy(
    block: torch.Tensor, minimum_cutoff: float, snap_alpha: float = 0.0
) -> torch.Tensor:
    """Enforce the ``0 or >= minimum_cutoff`` clinical output rule."""
    if minimum_cutoff <= 0:
        return block
    t = clamp_threshold(minimum_cutoff)
    if snap_alpha <= 0.0:
        return torch.where(block < t, block.new_zeros(()), block)
    return torch.where(
        block < snap_alpha * t,
        block.new_zeros(()),
        torch.where(block < t, block.new_full((), t), block),
    )


def block_window(lo, hi) -> tuple[slice, slice, slice]:
    """Convert ``(x, y, z)`` index bounds ``(lo, hi)`` to ``(z, y, x)`` array slices."""
    return (
        slice(int(lo[2]), int(hi[2])),
        slice(int(lo[1]), int(hi[1])),
        slice(int(lo[0]), int(hi[0])),
    )


class FramePool:
    """Reusable full-grid output frame pool avoiding repeated zero-page faults."""

    def __init__(self, capacity: int) -> None:
        self.capacity = max(int(capacity), 0)
        self._free: collections.deque = collections.deque()
        self._issued: dict[int, np.ndarray] = {}
        self._dirty: dict[int, tuple] = {}
        self._lock = threading.Lock()
        self.reused = 0
        self.allocated = 0

    def take(self, shape) -> np.ndarray:
        shape = tuple(int(s) for s in shape)
        frame = dirty = None
        with self._lock:
            while self._free:
                candidate, window = self._free.popleft()
                if candidate.shape == shape:
                    frame, dirty = candidate, window
                    break
        if frame is None:
            frame = np.zeros(shape, dtype=np.float32)
            self.allocated += 1
        else:
            if dirty is not None:
                frame[dirty] = 0.0
            self.reused += 1
        with self._lock:
            self._issued[id(frame)] = frame
        return frame

    def mark(self, frame: np.ndarray, window: tuple) -> None:
        with self._lock:
            if id(frame) in self._issued:
                self._dirty[id(frame)] = window

    def release(self, frame) -> bool:
        with self._lock:
            if self._issued.pop(id(frame), None) is None:
                return False
            window = self._dirty.pop(id(frame), None)
            if len(self._free) < self.capacity:
                self._free.append((frame, window))
        return True

    def clear(self) -> None:
        with self._lock:
            self._free.clear()
            self._issued.clear()
            self._dirty.clear()


class HeterogeneousBeamletModel:
    """Physics-based heterogeneous multi-subspot beamlet dose engine on CPU/CUDA."""

    def __init__(self, grid: BeamletGrid | None = None, device: str = "cuda") -> None:
        self.grid = grid or BeamletGrid()
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = str(device)

    def predict_ray_cuboids(
        self,
        ct_cuboid: torch.Tensor,
        energies_mev: list[float],
        rsp_scale: float = 1.0,
    ) -> torch.Tensor:
        """Compute ``(E, D, U, V)`` beamlet-frame dose cuboids for one ray."""
        return P.build_heterogeneous_beamlet_dose_batch(
            ct_cuboid, energies_mev, self.grid, rsp_scale=rsp_scale
        )


class DosePredictor:
    """Turns beamlet geometry + CT into masked, cutoff-compliant CT-grid dose maps."""

    def __init__(
        self,
        model=None,
        grid: BeamletGrid | None = None,
        device: str = "cuda",
        body_mask: bool = True,
        snap_alpha: float = 0.0,
        frame_pool: int = 0,
    ) -> None:
        self.grid = grid or BeamletGrid()
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = str(device)
        self.model = (
            model
            if model is not None
            else HeterogeneousBeamletModel(self.grid, device=self.device)
        )
        if not 0.0 <= snap_alpha < 1.0:
            raise ValueError(f"snap_alpha must be in [0, 1); got {snap_alpha!r}")
        self.snap_alpha = float(snap_alpha)
        self.body_mask = bool(body_mask)

        self.n_zero_frame_error = 0
        self.n_zero_no_entry = 0
        self._entry_cache: dict = {}
        self._entry_cache_ct: np.ndarray | None = None
        self._entry_cache_geom: VolumeGeometry | None = None
        self._ct_device: torch.Tensor | None = None
        self._ct_device_src: np.ndarray | None = None
        self._body_device: torch.Tensor | None = None
        self._body_device_src: np.ndarray | None = None
        self._render_cache: tuple | None = None
        self._cuboid_cache: tuple | None = None
        self.frames = FramePool(frame_pool) if frame_pool else None

    def reset_entry_cache(self) -> None:
        self._entry_cache = {}
        self._entry_cache_ct = None
        self._entry_cache_geom = None
        self._ct_device = None
        self._ct_device_src = None
        self._body_device = None
        self._body_device_src = None
        self._render_cache = None
        self._cuboid_cache = None
        P.reset_bragg_memo()
        if self.frames is not None:
            self.frames.clear()

    def _ct_on_device(self, ct: np.ndarray) -> torch.Tensor:
        if self._ct_device is None or self._ct_device_src is not ct:
            self._ct_device = torch.as_tensor(
                np.ascontiguousarray(ct, dtype=np.float32), device=self.device
            )
            self._ct_device_src = ct
        return self._ct_device

    def _body_on_device(self, ct: np.ndarray) -> torch.Tensor:
        if self._body_device is None or self._body_device_src is not ct:
            self._body_device = torch.as_tensor(
                np.ascontiguousarray(body_contour(ct, AIR_HU)), device=self.device
            )
            self._body_device_src = ct
        return self._body_device

    def resolve_entry(
        self,
        ct: np.ndarray,
        geom: VolumeGeometry,
        source: np.ndarray,
        target: np.ndarray,
    ) -> float | None:
        if str(self.device).startswith("cuda"):
            return GT.find_entry_depth_box(
                self._ct_on_device(ct), geom, source, target, self.grid
            )
        return find_entry_depth_box(ct, geom, source, target, self.grid)

    def _render_coords(
        self, geom: VolumeGeometry, source: np.ndarray, target: np.ndarray, entry: float
    ):
        key = (
            tuple(np.asarray(source).tolist()),
            tuple(np.asarray(target).tolist()),
            float(entry),
        )
        if self._render_cache is not None:
            cached_key, cached_geom, built = self._render_cache
            if cached_key == key and cached_geom is geom:
                return built
        built = GT.render_coordinates(source, target, entry, self.grid, geom, self.device)
        self._render_cache = (key, geom, built)
        return built

    def _cuboid(
        self,
        ct_device: torch.Tensor,
        geom: VolumeGeometry,
        source: np.ndarray,
        target: np.ndarray,
        entry: float,
    ) -> torch.Tensor:
        key = (
            tuple(np.asarray(source).tolist()),
            tuple(np.asarray(target).tolist()),
            float(entry),
        )
        if self._cuboid_cache is not None:
            cached_key, cached_geom, cached_ct, built = self._cuboid_cache
            if cached_key == key and cached_geom is geom and cached_ct is ct_device:
                return built
        pts = GT.grid_points_world(source, target, entry, self.grid, self.device)
        built = GT.sample_ct(ct_device, geom, pts)
        self._cuboid_cache = (key, geom, ct_device, built)
        return built

    def predict(
        self,
        ct: np.ndarray,
        geom: VolumeGeometry,
        requests: list[BeamletRequest],
    ) -> list[np.ndarray]:
        """Predict CT-grid dose maps for all ``requests`` in request order.

        Groups requests sharing ``(ray_source, ray_target, rsp_scale)`` to reuse
        ray entry depth, sampled CT cuboid, and render coordinates on device.
        """
        results: list[np.ndarray] = [None] * len(requests)  # type: ignore[list-item]
        if ct is not self._entry_cache_ct or geom is not self._entry_cache_geom:
            self._entry_cache = {}
            self._entry_cache_ct = ct
            self._entry_cache_geom = geom

        ct_device = self._ct_on_device(ct)
        body_device = self._body_on_device(ct) if self.body_mask else None

        # Group valid requests by (ray_source, ray_target, rsp_scale)
        groups: dict[tuple, list[tuple[int, BeamletRequest]]] = collections.OrderedDict()
        ray_info: dict[tuple, tuple[np.ndarray, np.ndarray, float]] = {}

        for pos, req in enumerate(requests):
            src = np.asarray(req.ray_source, dtype=np.float64)
            tgt = np.asarray(req.ray_target, dtype=np.float64)
            try:
                beam_frame(src, tgt)
            except ValueError:
                self.n_zero_frame_error += 1
                results[pos] = np.zeros(geom.shape, dtype=np.float32)
                continue
            rkey = (tuple(src.tolist()), tuple(tgt.tolist()))
            if rkey in self._entry_cache:
                entry = self._entry_cache[rkey]
            else:
                entry = self.resolve_entry(ct, geom, src, tgt)
                self._entry_cache[rkey] = entry
            if entry is None:
                self.n_zero_no_entry += 1
                results[pos] = np.zeros(geom.shape, dtype=np.float32)
                continue
            gkey = (rkey, float(req.rsp_scale))
            groups.setdefault(gkey, []).append((pos, req))
            ray_info[gkey] = (src, tgt, entry)

        with torch.inference_mode():
            for gkey, items in groups.items():
                src, tgt, entry = ray_info[gkey]
                rsp_scale = gkey[1]
                cuboid = self._cuboid(ct_device, geom, src, tgt, entry)
                lo, hi, coords = self._render_coords(geom, src, tgt, entry)
                if coords is None:
                    for pos, _ in items:
                        results[pos] = np.zeros(geom.shape, dtype=np.float32)
                    continue
                energies = [req.energy for _, req in items]
                boxes = self.model.predict_ray_cuboids(cuboid, energies, rsp_scale=rsp_scale)
                blocks = GT.render_block_batch(boxes, coords)
                win = block_window(lo, hi)
                if body_device is not None:
                    blocks = blocks * body_device[win].unsqueeze(0)
                for idx_e, (pos, req) in enumerate(items):
                    blk = blocks[idx_e]
                    if req.minimum_cutoff > 0:
                        blk = apply_cutoff_policy(blk, req.minimum_cutoff, self.snap_alpha)
                    blk = blk.clamp(min=0.0)
                    out = (
                        self.frames.take(geom.shape)
                        if self.frames is not None
                        else np.zeros(geom.shape, dtype=np.float32)
                    )
                    if self.frames is not None:
                        self.frames.mark(out, win)
                    out[win] = blk.to(torch.float32).cpu().numpy()
                    results[pos] = out
        return results
