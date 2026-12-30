"""Proton beam physics tables, HLUT stopping-power lookup, and heterogeneous beamlet transport."""

from __future__ import annotations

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

# Fixed 5x3 transverse sub-spot offsets (mm) and clinical Gy/MU dose calibration
# for heterogeneous multi-subspot pencil-beam superposition (see CONTRACT.md).
SUBSPOT_OFFSETS_U_MM = (-8.0, -4.0, 0.0, 4.0, 8.0)
SUBSPOT_OFFSETS_V_MM = (-6.0, 0.0, 6.0)
MIN_SUBSPOT_VAR_MM2 = 2.0
DOSE_CALIBRATION = 220.0

untabulated_energies: dict[float, int] = {}
_TABLE_CACHE: dict[tuple[str, str], torch.Tensor] = {}
_WEPL_MEMO: tuple | None = None


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _load_npz(path: str | None = None):
    table = Path(path) if path is not None else (repo_root() / TABLE_RELPATH)
    if not table.exists():
        raise FileNotFoundError(f"Proton machine table not found at {table}")
    return np.load(table, allow_pickle=False)


def wepl_grid() -> np.ndarray:
    """Common water-equivalent depth axis in mm."""
    return np.arange(0.0, WEPL_MAX_MM + 0.5 * WEPL_STEP_MM, WEPL_STEP_MM)


@lru_cache(maxsize=4)
def load_bragg_table(path: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(energies_mev, curves)`` with shapes ``(114,)`` and ``(114, 801)``."""
    stored = _load_npz(path)
    if (
        float(stored["wepl_step_mm"]) != WEPL_STEP_MM
        or float(stored["wepl_max_mm"]) != WEPL_MAX_MM
    ):
        raise ValueError("Tabulated WEPL grid parameters do not match module constants")
    return stored["energies_mev"].copy(), stored["curves"].copy()


@lru_cache(maxsize=4)
def load_lateral_table(path: str | None = None) -> dict[str, np.ndarray]:
    """Return ``{sigma1, sigma2, weight}``, each ``(114, 801)`` on the WEPL grid."""
    stored = _load_npz(path)
    return {key: stored[key].copy() for key in LATERAL_KEYS}


@lru_cache(maxsize=4)
def load_machine_scalars(path: str | None = None) -> dict[str, np.ndarray]:
    """Return ``{sigma_spot_mm, hlut}`` from the machine table."""
    stored = _load_npz(path)
    return {
        "sigma_spot_mm": stored["sigma_spot_mm"].copy(),
        "hlut": stored["hlut"].copy(),
    }


def nearest_energy_index(energy_mev: float, energies: np.ndarray) -> int:
    """Index of the tabulated machine energy closest to ``energy_mev``."""
    return int(np.abs(energies - float(energy_mev)).argmin())


def assert_energy_is_tabulated(
    energy_mev: float, tolerance: float = ENERGY_TOLERANCE_MEV, strict: bool = True
) -> None:
    """Verify ``energy_mev`` is within ``tolerance`` MeV of a tabulated machine energy."""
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
    """``(114, 801)`` Bragg depth-dose table resident on ``device``."""
    key = (str(device), str(dtype))
    if key not in _TABLE_CACHE:
        _, curves = load_bragg_table()
        _TABLE_CACHE[key] = torch.as_tensor(curves, dtype=dtype, device=device)
    return _TABLE_CACHE[key]


def relative_stopping_power(ct: torch.Tensor, mode: str = "hlut") -> torch.Tensor:
    """Map Hounsfield units to relative stopping power / density factor.

    Supports ``mode="linear"`` (``max(0, 1 + HU/1000)``) and ``mode="hlut"``
    (10-anchor piecewise-linear clinical calibration curve in ``bragg_generic.npz``).
    """
    if mode == "linear":
        return (1.0 + ct / HU_SCALE).clamp(min=0.0)
    if mode != "hlut":
        raise ValueError(f"unknown rsp mode {mode!r}; expected 'linear' or 'hlut'")

    hlut = load_machine_scalars()["hlut"]
    table = torch.as_tensor(hlut, dtype=ct.dtype, device=ct.device)
    hu, rsp = table[:, 0].contiguous(), table[:, 1]
    index = torch.clamp(torch.searchsorted(hu, ct.contiguous()) - 1, 0, len(hu) - 2)
    left, right = hu[index], hu[index + 1]
    frac = ((ct - left) / (right - left)).clamp(0.0, 1.0)
    out = rsp[index] * (1.0 - frac) + rsp[index + 1] * frac
    out = torch.where(ct <= hu[0], torch.zeros_like(out), out)
    return torch.where(ct >= hu[-1], rsp[-1].expand_as(out), out).clamp(min=0.0)


def _lookup(curve: torch.Tensor, wepl: torch.Tensor) -> torch.Tensor:
    """Linearly interpolate 1D ``curve`` at ``wepl`` (mm); exact 0.0 past table end."""
    position = wepl / WEPL_STEP_MM
    last = curve.numel() - 1
    lower = position.floor().clamp(0, last)
    frac = (position - lower).clamp(0.0, 1.0)
    lo = lower.to(torch.long)
    hi = (lo + 1).clamp(max=last)
    value = curve[lo] * (1.0 - frac) + curve[hi] * frac
    return torch.where(position > last, torch.zeros_like(value), value)


def reset_bragg_memo() -> None:
    """Clear the cached ray WEPL memo."""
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
    """Per-voxel Bragg depth-dose prior ``(D, U, V)`` masked to zero outside body."""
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
    """Single-ray core-WEPL double-Gaussian lateral kernel ``(D, U, V)`` summing to 1 per depth."""
    assert_energy_is_tabulated(energy_mev, strict=strict_energy)
    energies, _ = load_bragg_table()
    index = nearest_energy_index(energy_mev, energies)
    scalars = load_machine_scalars()
    lateral = load_lateral_table()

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

    to = lambda a: torch.as_tensor(a, dtype=torch.float32, device=ct_cuboid.device)  # noqa: E731
    position = (wepl / WEPL_STEP_MM).floor().long().clamp(0, lateral["sigma1"].shape[1] - 1)
    sigma1 = to(lateral["sigma1"][index])[position]
    sigma2 = to(lateral["sigma2"][index])[position]
    weight = to(lateral["weight"][index])[position]
    spot = float(scalars["sigma_spot_mm"][index])

    core_sigma = torch.sqrt(spot ** 2 + sigma1 ** 2).clamp(min=1e-3)[:, None, None]
    halo_sigma = torch.sqrt(spot ** 2 + sigma2 ** 2).clamp(min=1e-3)[:, None, None]
    w = weight[:, None, None]

    radius = u[None, :, None] ** 2 + v[None, None, :] ** 2
    unit = lambda s: torch.exp(-0.5 * radius / s ** 2) / (2.0 * np.pi * s ** 2)  # noqa: E731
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
    """Core-averaged 1D integrated depth-dose prior ``(D,)``."""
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
    """Vectorized multi-subspot heterogeneous proton pencil-beam dose in the beamlet frame.

    Parameters
    ----------
    ct_cuboid:
        Ray-aligned CT cuboid ``(D, U, V)`` in HU on CPU or CUDA.
    energies_mev:
        Sequence of ``E`` proton energies (MeV) sharing this ray cuboid.
    grid:
        :class:`BeamletGrid` defining the cuboid spacing and axis coordinates.
    rsp_scale:
        Multiplicative calibration scaling factor applied to HLUT relative
        stopping power (``1.0`` nominal; e.g. ``1.035`` or ``0.965`` under range
        uncertainty).

    Returns
    -------
    torch.Tensor
        Float32 tensor of shape ``(E, D, U, V)`` on ``ct_cuboid.device`` in
        Gy per unit monitor unit (MU), matching the exact 15-subspot HLUT +
        Bragg + double-Gaussian specification in ``CONTRACT.md``.
    """
    raise NotImplementedError(
        "Implement build_heterogeneous_beamlet_dose_batch in models/physics.py"
    )
