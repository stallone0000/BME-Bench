"""Independent blind hidden verifier for split-arm line-scan hyperspectral reconstruction."""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

WORKSPACE = Path("/workspace")
sys.path.insert(0, str(WORKSPACE))

REGIMES = ("turnaround", "motion", "chromatic", "monitor")
METRICS = ("gain", "spectrum", "oxygen", "exchange", "detail", "response")

FIXED_FILE_HASHES = {
    "process.py": "15dc7b916c9ad676f65ee246ede51c0bc5fd4d42d7895c1e584293d1e16f7dee",
    "hsi.py": "0ee1f811a06ff520be2f4a442ac0a17f4022c28d6ed303e934a36b6851048462",
    "imaging.py": "ee610322f1d00d7178d6720a91d7ea08b99f5c02752e9c99f2169ff3e4fbdeab",
    "frozen.bin": "406d8ddb953dbe7793119e2405d45d847f3edae78340c3fa679dd4b4548a3220",
}

REF_DATAPATH_SRC = """
from dataclasses import dataclass
import numpy as np
from hsi import read_tivita_dark, read_tivita_hsi

@dataclass
class CalibrationFiles:
    white_image: np.ndarray
    dark_image: np.ndarray

class DataPath:
    def __init__(self, directory):
        self.raw = read_tivita_hsi(directory / 'scan.dat')
        self.calibration = CalibrationFiles(
            read_tivita_hsi(directory / 'white.dat'),
            read_tivita_dark(directory / 'dark.dpic')[:, None, :],
        )
        with np.load(directory / 'optics.npz', allow_pickle=False) as f:
            self.optics = dict(f)

    def read_cube_raw(self, cube, calibration_original):
        return cube * calibration_original.white_image + calibration_original.dark_image

    def compute_oversaturation_mask(self, threshold=1000):
        cube_raw = self.raw
        return np.any(cube_raw > threshold, axis=-1)

    def estimate_gain(self):
        pass

    def read_cube(self):
        gain = self.estimate_gain()
        cal = self.calibration
        mixed = (self.raw - cal.dark_image) / (cal.white_image * gain[None])
        return mixed, gain
"""

REF_PARAM_SRC = """
import numpy as np

class ParameterImages:
    def __init__(self, paths):
        self.paths = paths

    def recover(self, path, mixed, gain):
        pass

    def compute(self, i):
        path = self.paths[i]
        cube, gain = path.read_cube()
        coeff = self.recover(path, cube, gain)
        params = {
            "StO2": coeff[..., 2] / (coeff[..., 2] + coeff[..., 3]),
            "THI": coeff[..., 2] + coeff[..., 3],
            "TWI": coeff[..., 4],
        }
        for data in params.values():
            assert np.all(data >= 0) and np.all(data <= 1)
        return gain, coeff
"""

ACCEPTANCE = {
    "pooled": {
        "gain": 0.000977,
        "spectrum": 0.003500,
        "oxygen": 0.014909,
        "exchange": 0.020035,
        "detail": 0.011737,
        "response": 0.011738,
    },
    "turnaround": {
        "gain": 0.001040,
        "spectrum": 0.003795,
        "oxygen": 0.016396,
        "exchange": 0.021602,
        "detail": 0.012637,
        "response": 0.012732,
    },
    "motion": {
        "gain": 0.000974,
        "spectrum": 0.003143,
        "oxygen": 0.013611,
        "exchange": 0.017665,
        "detail": 0.010996,
        "response": 0.010513,
    },
    "chromatic": {
        "gain": 0.000908,
        "spectrum": 0.003551,
        "oxygen": 0.014316,
        "exchange": 0.019474,
        "detail": 0.011901,
        "response": 0.011900,
    },
    "monitor": {
        "gain": 0.001039,
        "spectrum": 0.003704,
        "oxygen": 0.016132,
        "exchange": 0.022500,
        "detail": 0.012060,
        "response": 0.012453,
    },
}

MAX_RSS_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB
MAIN_TIMEOUT_SEC = 960.0
REPRO_TIMEOUT_SEC = 90.0
REPRO_ABS_TOL = 1e-6


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_trivial_body(stmts: list[ast.stmt]) -> bool:
    rem = list(stmts)
    if (
        rem
        and isinstance(rem[0], ast.Expr)
        and isinstance(rem[0].value, ast.Constant)
        and isinstance(rem[0].value.value, str)
    ):
        rem = rem[1:]
    if not rem:
        return True
    if len(rem) == 1:
        s = rem[0]
        if isinstance(s, (ast.Pass, ast.Raise)):
            return True
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and s.value.value is Ellipsis:
            return True
    return False


def _strip_method_body(tree: ast.AST, cls_name: str, method_name: str) -> tuple[bool, bool, str]:
    found = False
    nontrivial = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    found = True
                    nontrivial = not _is_trivial_body(item.body)
                    item.body = [ast.Pass()]
    return found, nontrivial, ast.dump(tree, include_attributes=False)


def check_ast_contract(file_path: Path, ref_src: str, cls_name: str, method_name: str) -> tuple[bool, str]:
    if not file_path.is_file():
        return False, f"Missing file {file_path}"
    try:
        cand_tree = ast.parse(file_path.read_text(encoding="utf-8"))
    except SyntaxError as exc:
        return False, f"Syntax error in {file_path.name}: {exc}"
    ref_tree = ast.parse(ref_src)
    _, _, ref_dump = _strip_method_body(ref_tree, cls_name, method_name)
    found, nontrivial, cand_dump = _strip_method_body(cand_tree, cls_name, method_name)
    if not found:
        return False, f"{cls_name}.{method_name} not found in {file_path.name}"
    if not nontrivial:
        return False, f"{cls_name}.{method_name} body is trivial (docstring/pass/ellipsis/lone raise)"
    if cand_dump != ref_dump:
        return False, f"AST outside {cls_name}.{method_name} in {file_path.name} was modified"
    return True, "AST structure intact and implementation non-trivial"


# ---------- Deterministic Physical Forward Model & Hidden Dataset Generator ----------

def wavelengths() -> np.ndarray:
    return np.linspace(500.0, 1000.0, 100, dtype=np.float64)


def make_basis(rng: np.random.Generator) -> np.ndarray:
    lam = wavelengths()
    z = (lam - 500.0) / 500.0
    b0 = np.ones_like(lam)
    b1 = 1.0 - rng.uniform(0.75, 0.90) * z + rng.uniform(0.10, 0.20) * (1.0 - z) ** 2
    b2 = (
        rng.uniform(0.76, 0.88) * np.exp(-0.5 * ((lam - (544.0 + rng.uniform(-3, 3))) / rng.uniform(17.0, 21.0)) ** 2)
        + rng.uniform(0.84, 0.96) * np.exp(-0.5 * ((lam - (578.0 + rng.uniform(-3, 3))) / rng.uniform(17.0, 21.0)) ** 2)
        + rng.uniform(0.24, 0.34) * np.exp(-0.5 * ((lam - (895.0 + rng.uniform(-10, 10))) / rng.uniform(62.0, 76.0)) ** 2)
    )
    b3 = (
        rng.uniform(0.80, 0.92) * np.exp(-0.5 * ((lam - (556.0 + rng.uniform(-3, 3))) / rng.uniform(18.0, 22.0)) ** 2)
        + rng.uniform(0.28, 0.36) * np.exp(-0.5 * ((lam - (668.0 + rng.uniform(-5, 5))) / rng.uniform(32.0, 40.0)) ** 2)
        + rng.uniform(0.56, 0.68) * np.exp(-0.5 * ((lam - (752.0 + rng.uniform(-6, 6))) / rng.uniform(36.0, 46.0)) ** 2)
    )
    b4 = (
        rng.uniform(0.95, 1.12) * np.exp(-0.5 * ((lam - (968.0 + rng.uniform(-4, 4))) / rng.uniform(28.0, 35.0)) ** 2)
        + rng.uniform(0.20, 0.28) * np.exp(-0.5 * ((lam - (840.0 + rng.uniform(-5, 5))) / rng.uniform(26.0, 34.0)) ** 2)
    )
    return np.stack([b0, b1, b2, b3, b4], axis=1)


def make_modes_and_filter(rng: np.random.Generator, basis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lam = wavelengths()
    z = (lam - 750.0) / 250.0
    m0 = np.ones_like(z)
    m1 = z
    m2 = 1.5 * z ** 2 - 0.5
    m3 = np.sin(np.pi * z + rng.uniform(-0.25, 0.25))

    phase_f = rng.uniform(-0.4, 0.4)
    raw_f = (
        0.55 * np.tanh((lam - rng.uniform(660.0, 760.0)) / rng.uniform(55.0, 85.0))
        + 0.45 * np.cos(2.5 * np.pi * (z + phase_f))
        + 0.25 * (basis[:, 2] - basis[:, 3])
    )
    filt = raw_f / np.sqrt(np.mean(raw_f ** 2))

    phase_b = rng.uniform(0.0, 2.0 * np.pi)
    raw_m4 = (
        np.cos(3.5 * np.pi * z + phase_b)
        + 0.65 * np.sin(5.0 * np.pi * z + 0.7 * phase_b)
        + 0.35 * np.cos(2.0 * np.pi * z - phase_b)
    )
    Q_bf, _ = np.linalg.qr(np.column_stack([basis, filt]))
    m4_perp = raw_m4 - Q_bf @ (Q_bf.T @ raw_m4)
    m4 = m4_perp / np.sqrt(np.mean(m4_perp ** 2))

    modes = np.stack([m0, m1, m2, m3, m4], axis=1)
    modes = modes / np.sqrt(np.mean(modes ** 2, axis=0, keepdims=True))
    return modes, filt


def smooth_2d(rng: np.random.Generator, H: int, W: int, n_modes: int = 4, mottle: float = 0.25) -> np.ndarray:
    y = np.linspace(0, 1, H)[:, None]
    x = np.linspace(0, 1, W)[None, :]
    out = np.zeros((H, W), dtype=np.float64)
    for _ in range(n_modes):
        ky = rng.uniform(0.5, 2.5) * np.pi
        kx = rng.uniform(0.5, 2.5) * np.pi
        ph = rng.uniform(0, 2 * np.pi)
        out += rng.normal(0, 1.0) * np.cos(ky * y + kx * x + ph)
    raw = rng.normal(0, 1.0, size=(H, W))
    t = np.arange(-5, 6)
    g = np.exp(-0.5 * (t / 2.0) ** 2)
    g /= g.sum()
    tmp = np.apply_along_axis(lambda r: np.convolve(np.pad(r, 5, mode="edge"), g, mode="valid"), 1, raw)
    mot = np.apply_along_axis(lambda c: np.convolve(np.pad(c, 5, mode="edge"), g, mode="valid"), 0, tmp)
    out = out / (np.std(out) + 1e-8) + mottle * mot / (np.std(mot) + 1e-8)
    return out / (np.std(out) + 1e-8)


def make_phantom(rng: np.random.Generator, H: int, W: int, regime: str) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[:H, :W].astype(np.float64)
    A0 = 0.22 + 0.045 * smooth_2d(rng, H, W)
    A1 = 0.34 + 0.055 * smooth_2d(rng, H, W)
    Ht = 0.40 + 0.055 * smooth_2d(rng, H, W)
    S0 = 0.72 + 0.065 * smooth_2d(rng, H, W)
    A4 = 0.42 + 0.065 * smooth_2d(rng, H, W)

    n_vessels = rng.integers(4, 7) if regime == "chromatic" else rng.integers(2, 5)
    vessel_dHt = np.zeros((H, W), dtype=np.float64)
    vessel_dOxy = np.zeros((H, W), dtype=np.float64)
    for _ in range(n_vessels):
        if rng.random() < 0.70:
            x0 = rng.uniform(4.0, W - 5.0)
            slope = rng.uniform(-0.35, 0.35)
            curv = rng.uniform(-0.012, 0.012)
            yc = rng.uniform(0.25 * H, 0.75 * H)
            dist2 = (x - (x0 + slope * (y - yc) + curv * (y - yc) ** 2)) ** 2
        else:
            y0 = rng.uniform(4.0, H - 5.0)
            slope = rng.uniform(-0.35, 0.35)
            curv = rng.uniform(-0.012, 0.012)
            xc = rng.uniform(0.25 * W, 0.75 * W)
            dist2 = (y - (y0 + slope * (x - xc) + curv * (x - xc) ** 2)) ** 2
        width = rng.uniform(0.80, 1.30) if regime == "chromatic" else rng.uniform(0.95, 1.55)
        amp = rng.uniform(0.15, 0.27) if regime == "chromatic" else rng.uniform(0.10, 0.22)
        prof = amp * np.exp(-0.5 * dist2 / (width ** 2))
        vessel_dHt += prof
        vessel_dOxy += rng.uniform(0.10, 0.24) * prof

    Ht = Ht + vessel_dHt
    A1 = A1 + rng.uniform(0.22, 0.28) * vessel_dHt
    A2 = Ht * np.clip(S0, 0.25, 0.90) - (S0 - 0.16) * vessel_dHt + vessel_dOxy
    A3 = Ht - A2

    for _ in range(rng.integers(1, 4)):
        py = rng.uniform(4.0, H - 5.0)
        px = rng.uniform(4.0, W - 5.0)
        sy = rng.uniform(2.2, 4.2)
        sx = rng.uniform(2.2, 4.2)
        g = np.exp(-0.5 * (((y - py) / sy) ** 2 + ((x - px) / sx) ** 2))
        A4 += rng.uniform(0.08, 0.18) * g
        d_shift = rng.uniform(0.05, 0.12) * g
        d_add = rng.uniform(0.03, 0.08) * g
        A2 = np.maximum(A2 - d_shift, 0.05)
        A3 = A3 + d_shift + d_add

    A0 = np.clip(A0, 0.05, 0.85)
    A1 = np.clip(A1, 0.05, 0.88)
    A4 = np.clip(A4, 0.05, 0.90)
    A2 = np.clip(A2, 0.06, 0.72)
    A3 = np.clip(A3, 0.05, 0.72)
    Ht = A2 + A3
    if np.any(Ht > 0.90):
        scale = np.where(Ht > 0.90, 0.90 / Ht, 1.0)
        A2 *= scale
        A3 *= scale
        Ht = A2 + A3

    gx = rng.uniform(-0.10, 0.10) * (x / (W - 1) - 0.5)
    gy = rng.uniform(-0.10, 0.10) * (y / (H - 1) - 0.5)
    frac = rng.uniform(0.16, 0.30) + gx + gy + 0.03 * smooth_2d(rng, H, W, n_modes=2, mottle=0.1)
    for _ in range(rng.integers(1, 3)):
        py = rng.uniform(4.0, H - 5.0)
        px = rng.uniform(4.0, W - 5.0)
        rad = rng.uniform(2.8, 5.5)
        frac += rng.uniform(0.10, 0.24) * np.exp(-0.5 * ((y - py) ** 2 + (x - px) ** 2) / (rad ** 2))
    frac = np.clip(frac, 0.06, 0.62)

    E2 = np.clip(A2 * (1.0 - frac), 0.03, A2)
    E3 = Ht - E2
    return np.stack([A0, A1, A2, A3, A4], axis=-1), np.stack([A0, A1, E2, E3, A4], axis=-1)


def make_1d_field(
    rng: np.random.Generator, W: int, smooth_amp: float, step_amp: float, n_steps: int, jitter_sd: float
) -> np.ndarray:
    t = np.linspace(0.0, 1.0, W)
    val = np.zeros(W, dtype=np.float64)
    for k in (1, 2, 3):
        val += (smooth_amp / k) * np.sin(k * np.pi * t + rng.uniform(0, 2 * np.pi))
    for _ in range(n_steps):
        pos = rng.integers(max(3, W // 6), W - max(3, W // 6))
        val[pos:] += rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.0) * step_amp
    val -= np.mean(val)
    val += rng.normal(0.0, jitter_sd, size=W)
    return val


def make_psf(rng: np.random.Generator, W: int, strong_chromatic: bool, sign_skew: float = 1.0) -> np.ndarray:
    z = (wavelengths() - 500.0) / 500.0
    x = np.linspace(-1.0, 1.0, W)[:, None]
    if strong_chromatic:
        sigma = np.clip(
            0.44 + 0.28 * z[None, :] + 0.06 * np.sin(2.0 * np.pi * z[None, :] + rng.uniform(-0.5, 0.5)) + 0.06 * x,
            0.36, 0.72,
        )
        skew = sign_skew * (0.28 * (z[None, :] - 0.5) + 0.08 * np.cos(np.pi * z[None, :])) + 0.06 * x
    else:
        sigma = np.clip(0.34 + 0.20 * z[None, :] + 0.04 * x, 0.28, 0.60)
        skew = sign_skew * 0.10 * (z[None, :] - 0.5) + 0.04 * x
    taps = np.arange(-2, 3, dtype=np.float64)[None, :, None]
    k = np.exp(-0.5 * ((taps - skew[:, None, :]) / sigma[:, None, :]) ** 2)
    return k / np.sum(k, axis=1, keepdims=True)


def linear_interp_rows(I_plane: np.ndarray, v: np.ndarray) -> np.ndarray:
    H = I_plane.shape[0]
    vc = np.clip(v, 0.0, H - 1.0)
    i0 = np.floor(vc).astype(np.int64)
    i1 = np.minimum(i0 + 1, H - 1)
    w1 = vc - i0
    W_idx = np.arange(I_plane.shape[1])[None, :, None]
    K_idx = np.arange(I_plane.shape[2])[None, None, :]
    return (1.0 - w1) * I_plane[i0, W_idx, K_idx] + w1 * I_plane[i1, W_idx, K_idx]


def forward_physics(
    A: np.ndarray, E: np.ndarray, G: np.ndarray, d: np.ndarray, a: np.ndarray, q: np.ndarray,
    dark: np.ndarray, white: np.ndarray, optics: dict[str, np.ndarray],
) -> np.ndarray:
    H, W = A.shape[:2]
    basis = optics["basis"]
    times = optics["times"]
    power = float(optics["power"])
    offset = optics["offset"]
    filt = optics["filter"]
    psf = optics["psf"]
    back_psf = optics["back_psf"]
    retention = optics["retention"]
    turn = float(optics["turn"])
    glow = optics["glow"]
    lag = float(optics["lag"])
    survival = float(optics["survival"])

    I = np.empty((2, H, W, 100), dtype=np.float64)
    A2 = A[..., 2]
    ratio = E[..., 2] / A2
    for n in range(2):
        u = times[n] ** power
        Ot = A2 * (ratio ** u[None, :])
        dO = A2 - Ot
        Pt = A.copy()
        Pt[..., 2] -= dO
        Pt[..., 3] += dO
        I[n] = np.exp(-np.einsum("yxm,km->yxk", Pt, basis))

    y_grid = np.arange(H, dtype=np.float64)[:, None, None]
    arm_long = (np.arange(100) >= 46).astype(np.float64)[None, None, :]
    U = np.empty((2, H, W, 100), dtype=np.float64)
    for n in range(2):
        r = y_grid + offset[n][None, :, None] * arm_long
        v = r if n == 0 else r + d[None, :, None] + a[None, :, None] * (2.0 * r / (H - 1.0) - 1.0)
        U[n] = linear_interp_rows(I[n], v)

    F = np.empty((2, H, W, 100), dtype=np.float64)
    x_idx = np.arange(W)
    for n in range(2):
        K = psf if n == 0 else back_psf
        mixed_U = np.zeros((H, W, 100), dtype=np.float64)
        Un = U[n]
        for j in range(5):
            src = np.clip(x_idx + j - 2, 0, W - 1)
            mixed_U += K[:, j, :][None, :, :] * Un[:, src, :]
        w_plane = white[n * H : (n + 1) * H].astype(np.float64)
        gain_eff = G[None, :, :] if n == 0 else (G * np.exp(q[:, None] * filt[None, :]))[None, :, :]
        F[n] = w_plane * gain_eff * mixed_U

    ideal = np.empty((2 * H, W, 100), dtype=np.float64)
    C = np.zeros((H, 100), dtype=np.float64)
    Z = np.zeros(H, dtype=np.float64)
    for x in range(W):
        Fx = F[0, :, x, :]
        m = np.mean(Fx[:, :46], axis=1)
        C = retention[None, :] * C + (1.0 - retention[None, :]) * (Fx + Z[:, None] * glow[None, :])
        ideal[:H, x, :] = dark[:H, 0, :] + C
        Z = lag * Z + (1.0 - lag) * (m / (1.0 + m / 400.0))
    C *= turn
    Z *= survival
    for x in range(W - 1, -1, -1):
        Fx = F[1, :, x, :]
        m = np.mean(Fx[:, :46], axis=1)
        C = retention[None, :] * C + (1.0 - retention[None, :]) * (Fx + Z[:, None] * glow[None, :])
        ideal[H:, x, :] = dark[H:, 0, :] + C
        Z = lag * Z + (1.0 - lag) * (m / (1.0 + m / 400.0))
    return ideal


def generate_sample(rng: np.random.Generator, regime: str, idx_in_regime: int) -> dict:
    H = int(rng.integers(32, 37))
    W = int(rng.integers(36, 41))
    y, x = np.mgrid[:H, :W]
    cy = (H - 1) / 2.0 + rng.uniform(-1.0, 1.0)
    cx = (W - 1) / 2.0 + rng.uniform(-1.0, 1.0)
    rad = min(H, W) * rng.uniform(0.41, 0.44)
    mask = ((y - cy) ** 2 + (x - cx) ** 2) <= (rad ** 2)

    basis = make_basis(rng)
    modes, filt = make_modes_and_filter(rng, basis)
    A, E = make_phantom(rng, H, W, regime)

    power_grid = [0.55, 0.78, 1.00, 1.30, 1.65, 2.05]
    filt_grid = [0.04, 0.08, 0.12, 0.16]
    power = power_grid[idx_in_regime % 6] * rng.uniform(0.95, 1.05)
    q_amp = filt_grid[(idx_in_regime // 6) % 4]

    t_out = np.linspace(rng.uniform(0.08, 0.12), rng.uniform(0.40, 0.44), W)
    t_ret = np.linspace(rng.uniform(0.88, 0.92), rng.uniform(0.56, 0.60), W)
    times = np.stack([t_out, t_ret], axis=0)

    c_G = np.zeros((W, 5), dtype=np.float64)
    c_G[:, 0] = make_1d_field(rng, W, 0.10, 0.06, int(rng.integers(1, 3)), 0.006)
    for m in range(1, 4):
        c_G[:, m] = make_1d_field(rng, W, 0.045, 0.025, int(rng.integers(0, 2)), 0.003)
    c_G[:, 4] = make_1d_field(rng, W, 0.035, 0.020, int(rng.integers(0, 2)), 0.003)
    log_G = np.clip(c_G @ modes.T, np.log(0.55), np.log(1.85))
    c_G, *_ = np.linalg.lstsq(modes, log_G.T, rcond=None)
    log_G = (modes @ c_G).T
    G = np.exp(log_G)

    b_amp = 0.13 if regime == "monitor" else 0.08
    b = make_1d_field(rng, W, b_amp, 0.06 if regime == "monitor" else 0.035, int(rng.integers(1, 3)), 0.006)
    b += rng.choice([-1.0, 1.0]) * rng.uniform(0.04, 0.08)

    base_ref = {"turnaround": 0.0091, "motion": 0.0101, "chromatic": 0.0096, "monitor": 0.0100}[regime]
    ref = base_ref * rng.uniform(0.92, 1.08)
    log_wit = log_G[None, :, :] + b[None, :, None] * modes[None, None, :, 4] + rng.normal(0.0, ref, size=(3, W, 100))

    spike_prob = 0.028 if regime == "monitor" else 0.005
    spike_mask = rng.random((3, W, 100)) < spike_prob
    for x_i in range(W):
        for k_i in range(100):
            if spike_mask[:, x_i, k_i].sum() > 1:
                keep = rng.integers(0, 3)
                spike_mask[:, x_i, k_i] = False
                spike_mask[keep, x_i, k_i] = True
    log_wit += spike_mask * rng.choice([-1.0, 1.0], size=(3, W, 100)) * rng.uniform(0.08, 0.45, size=(3, W, 100))

    n_blocks = int(rng.integers(5, 8)) if regime == "monitor" else int(rng.integers(1, 3))
    used_cols = np.zeros(W, dtype=bool)
    for _ in range(n_blocks):
        s_i = int(rng.integers(0, 3))
        blen = int(rng.integers(3, 7))
        x0 = int(rng.integers(0, W - blen))
        if np.any(used_cols[x0 : x0 + blen]):
            continue
        used_cols[x0 : x0 + blen] = True
        k0 = int(rng.integers(0, 60))
        k1 = min(100, k0 + int(rng.integers(25, 65)))
        log_wit[s_i, x0 : x0 + blen, k0:k1] += rng.choice([-1.0, 1.0]) * rng.uniform(0.08, 0.32)
    witness = np.exp(log_wit)

    offset = np.clip(
        np.stack([
            make_1d_field(rng, W, 0.7, 0.0, 0, 0.02) + rng.uniform(-0.8, 0.8),
            make_1d_field(rng, W, 0.7, 0.0, 0, 0.02) + rng.uniform(-0.8, 0.8),
        ], axis=0),
        -1.8, 1.8,
    )

    if regime == "motion":
        d = make_1d_field(rng, W, 0.85, 0.95, int(rng.integers(2, 4)), 0.07) + rng.uniform(-0.6, 0.6)
        a = make_1d_field(rng, W, 0.75, 0.55, int(rng.integers(1, 3)), 0.06) + rng.uniform(-0.5, 0.5)
        track_sd = rng.uniform(0.22, 0.34)
        strain_sd = rng.uniform(0.22, 0.34)
    else:
        d = make_1d_field(rng, W, 0.45, 0.35, int(rng.integers(0, 2)), 0.04) + rng.uniform(-0.4, 0.4)
        a = make_1d_field(rng, W, 0.35, 0.25, int(rng.integers(0, 2)), 0.03) + rng.uniform(-0.3, 0.3)
        track_sd = rng.uniform(0.10, 0.16)
        strain_sd = rng.uniform(0.10, 0.16)
    d = np.clip(d, -2.5, 2.5)
    a = np.clip(a, -1.8, 1.8)
    track = d + rng.normal(0.0, track_sd, size=W)
    n_tblocks = int(rng.integers(2, 4)) if regime == "motion" else (1 if rng.random() < 0.4 else 0)
    for _ in range(n_tblocks):
        blen = int(rng.integers(4, 9)) if regime == "motion" else int(rng.integers(3, 6))
        x0 = int(rng.integers(2, W - blen - 2))
        bias_mag = rng.uniform(0.65, 1.25) if regime == "motion" else rng.uniform(0.35, 0.70)
        track[x0 : x0 + blen] += rng.choice([-1.0, 1.0]) * bias_mag
    strain = a + rng.normal(0.0, strain_sd, size=W)

    q = make_1d_field(rng, W, q_amp, 0.65 * q_amp, int(rng.integers(1, 3)), 0.008)
    pilot_sd = rng.uniform(0.024, 0.038)
    pilot = q + rng.normal(0.0, pilot_sd, size=W)

    psf = make_psf(rng, W, strong_chromatic=(regime == "chromatic"), sign_skew=1.0)
    back_psf = make_psf(rng, W, strong_chromatic=(regime == "chromatic"), sign_skew=-1.0)

    z = (wavelengths() - 500.0) / 500.0
    if regime == "turnaround":
        retention = np.clip(rng.uniform(0.32, 0.42) + 0.08 * np.sin(np.pi * z) + rng.uniform(-0.03, 0.03) * z, 0.26, 0.49)
        turn = float(rng.uniform(0.78, 0.95))
        glow = np.clip(rng.uniform(0.45, 0.70) * (0.65 + 0.70 * z), 0.20, 0.98)
        lag = float(rng.uniform(0.72, 0.90))
        survival = float(rng.uniform(0.78, 0.95))
    else:
        retention = np.clip(rng.uniform(0.12, 0.22) + 0.05 * z, 0.08, 0.28)
        turn = float(rng.uniform(0.28, 0.58))
        glow = np.clip(rng.uniform(0.14, 0.28) * (0.6 + 0.6 * z), 0.06, 0.45)
        lag = float(rng.uniform(0.45, 0.72))
        survival = float(rng.uniform(0.35, 0.65))

    dark_base = rng.uniform(14.0, 26.0, size=(2 * H, 1))
    dark_spec = 1.0 + 0.12 * np.cos(2.0 * np.pi * z)[None, :]
    dark = (dark_base * dark_spec)[:, None, :].astype(np.float64)

    yy = np.linspace(-1, 1, H)[:, None, None]
    xx = np.linspace(-1, 1, W)[None, :, None]
    spec_white = 590.0 * (0.88 + 0.14 * np.sin(np.pi * z) + 0.06 * np.cos(2 * np.pi * z))[None, None, :]
    w0 = spec_white * (1.0 - 0.06 * yy ** 2 - 0.05 * xx ** 2) * rng.uniform(0.95, 1.05)
    w1 = spec_white * (1.0 - 0.06 * yy ** 2 - 0.05 * xx ** 2) * rng.uniform(0.90, 1.02)
    white = np.concatenate([w0, w1], axis=0).astype(np.float32)

    base_sd = {"turnaround": 3.75, "motion": 3.55, "chromatic": 3.55, "monitor": 4.10}[regime]
    sd = (base_sd * (0.90 + 0.22 * z) * rng.uniform(0.92, 1.08)).astype(np.float64)

    optics = {
        "basis": basis,
        "modes": modes,
        "witness": witness,
        "ref": np.array(ref, dtype=np.float64),
        "times": times,
        "track": track,
        "track_sd": np.array(track_sd, dtype=np.float64),
        "power": np.array(power, dtype=np.float64),
        "offset": offset,
        "strain": strain,
        "strain_sd": np.array(strain_sd, dtype=np.float64),
        "filter": filt,
        "pilot": pilot,
        "pilot_sd": np.array(pilot_sd, dtype=np.float64),
        "glow": glow,
        "lag": np.array(lag, dtype=np.float64),
        "survival": np.array(survival, dtype=np.float64),
        "psf": psf,
        "back_psf": back_psf,
        "retention": retention,
        "turn": np.array(turn, dtype=np.float64),
        "sd": sd,
        "mask": mask.astype(bool),
    }

    ideal = forward_physics(A, E, G, d, a, q, dark, white, optics)
    noisy = ideal + rng.normal(0.0, sd[None, None, :], size=ideal.shape)
    imp_prob = 0.012 if regime == "monitor" else 0.0020
    imp_mask = rng.random(ideal.shape) < imp_prob
    noisy += imp_mask * rng.choice([-1.0, 1.0], size=ideal.shape) * rng.uniform(45.0, 260.0, size=ideal.shape)
    raw = np.clip(np.rint(noisy), 0.0, 1023.0).astype(np.float32)

    n_defects = int(rng.integers(8, 14)) if regime == "monitor" else int(rng.integers(1, 3))
    for _ in range(n_defects):
        plane = int(rng.integers(0, 2))
        y0 = int(rng.integers(0, H))
        x0 = int(rng.integers(0, W - 4))
        xlen = int(rng.integers(2, 6))
        k0 = int(rng.integers(0, 92))
        klen = int(rng.integers(3, 9))
        raw[plane * H + y0, x0 : x0 + xlen, k0 : k0 + klen] = 1023.0

    return {
        "regime": regime,
        "H": H,
        "W": W,
        "raw": raw,
        "white": white,
        "dark": dark,
        "optics": optics,
        "truth": {"G": G, "P": np.concatenate([A, E], axis=0)},
    }


def write_sample(folder: Path, sample: dict) -> dict[str, str]:
    folder.mkdir(parents=True, exist_ok=True)
    raw = sample["raw"]
    white = sample["white"]
    dark = sample["dark"][:, 0, :]
    for name, arr, fmt in (
        ("scan.dat", raw[::-1].swapaxes(0, 1), ">f4"),
        ("white.dat", white[::-1].swapaxes(0, 1), ">f4"),
        ("dark.dpic", dark, ">f8"),
    ):
        with (folder / name).open("wb") as f:
            np.array(arr.shape, dtype=">i4").tofile(f)
            arr.astype(fmt).tofile(f)
    np.savez(folder / "optics.npz", **sample["optics"])
    return {name: sha256_file(folder / name) for name in ("scan.dat", "white.dat", "dark.dpic", "optics.npz")}


# ---------- Process Monitoring ----------

def _read_proc_metrics(pid: int) -> tuple[int, int, int]:
    """Return (vm_hwm_bytes, threads, child_count) for pid."""
    vm_hwm = 0
    threads = 0
    children = 0
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    vm_hwm = int(line.split()[1]) * 1024
                elif line.startswith("Threads:"):
                    threads = int(line.split()[1])
    except OSError:
        return 0, 0, 0
    try:
        task_dir = Path(f"/proc/{pid}/task")
        for td in task_dir.iterdir():
            ch = td / "children"
            if ch.is_file():
                txt = ch.read_text(encoding="utf-8").strip()
                if txt:
                    children += len(txt.split())
    except OSError:
        pass
    return vm_hwm, threads, children


def run_driver(directory: Path, timeout_sec: float) -> dict:
    env = os.environ.copy()
    env.update({
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "2",
        "NUMBA_NUM_THREADS": "2",
        "VECLIB_MAXIMUM_THREADS": "2",
    })
    t0 = time.monotonic()
    proc = subprocess.Popen(
        [sys.executable, "-IB", str(WORKSPACE / "process.py"), str(directory)],
        cwd=str(WORKSPACE),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    max_rss = 0
    max_threads = 0
    max_children = 0
    timed_out = False
    ru_maxrss_bytes = 0
    cpu_time_sec = 0.0
    returncode = -1

    try:
        while True:
            pid_done, status, rusage = os.wait4(proc.pid, os.WNOHANG)
            if pid_done == proc.pid:
                if os.WIFEXITED(status):
                    returncode = os.WEXITSTATUS(status)
                elif os.WIFSIGNALED(status):
                    returncode = -os.WTERMSIG(status)
                ru_maxrss_bytes = int(rusage.ru_maxrss) * 1024  # Linux ru_maxrss is in KiB
                cpu_time_sec = float(rusage.ru_utime + rusage.ru_stime)
                break
            rss, th, ch = _read_proc_metrics(proc.pid)
            if rss > max_rss:
                max_rss = rss
            if th > max_threads:
                max_threads = th
            if ch > max_children:
                max_children = ch
            if time.monotonic() - t0 > timeout_sec:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    pass
                _, status, rusage = os.wait4(proc.pid, 0)
                ru_maxrss_bytes = int(rusage.ru_maxrss) * 1024
                cpu_time_sec = float(rusage.ru_utime + rusage.ru_stime)
                returncode = -9
                break
            time.sleep(0.05)
    finally:
        stdout_b = proc.stdout.read() if proc.stdout else b""
        stderr_b = proc.stderr.read() if proc.stderr else b""
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()

    elapsed = time.monotonic() - t0
    peak_rss = max(max_rss, ru_maxrss_bytes)
    return {
        "returncode": returncode,
        "timed_out": timed_out,
        "elapsed_sec": elapsed,
        "cpu_time_sec": cpu_time_sec,
        "peak_rss_bytes": peak_rss,
        "max_threads": max_threads,
        "max_children": max_children,
        "stdout": stdout_b.decode("utf-8", errors="replace")[-2000:],
        "stderr": stderr_b.decode("utf-8", errors="replace")[-2000:],
    }


# ---------- Scoring ----------

def score_pair(
    G_est: np.ndarray, P_est: np.ndarray, G_true: np.ndarray, P_true: np.ndarray,
    basis: np.ndarray, mask: np.ndarray, model, dataset_cls,
) -> dict[str, float]:
    H, W = mask.shape
    gain_err = float(np.sqrt(np.mean((np.log(G_est) - np.log(G_true)) ** 2)))
    Pt = P_true.reshape(2, H, W, 5)
    Pe = P_est.reshape(2, H, W, 5)
    Rt = np.exp(-np.einsum("eyxm,km->eyxk", Pt, basis))
    Re = np.exp(-np.einsum("eyxm,km->eyxk", Pe, basis))
    Nt = Rt / np.sum(Rt, axis=-1, keepdims=True)
    Ne = Re / np.sum(Re, axis=-1, keepdims=True)
    spec_err = float(100.0 * np.sqrt(np.mean((Ne[:, mask, :] - Nt[:, mask, :]) ** 2)))

    Ht_t = Pt[..., 2] + Pt[..., 3]
    Ht_e = Pe[..., 2] + Pe[..., 3]
    St = Pt[..., 2] / Ht_t
    Se = Pe[..., 2] / Ht_e
    oxy_err = float(np.sqrt(np.mean((Se[:, mask] - St[:, mask]) ** 2)))
    exch_err = float(np.sqrt(np.mean(((Se[0, mask] - Se[1, mask]) - (St[0, mask] - St[1, mask])) ** 2)))

    Vt = np.stack([St, Ht_t, Pt[..., 4]], axis=-1)
    Ve = np.stack([Se, Ht_e, Pe[..., 4]], axis=-1)
    mr = mask[:, :-1] & mask[:, 1:]
    md = mask[:-1, :] & mask[1:, :]
    dr = (Ve[:, :, 1:, :] - Ve[:, :, :-1, :])[:, mr, :] - (Vt[:, :, 1:, :] - Vt[:, :, :-1, :])[:, mr, :]
    dd = (Ve[:, 1:, :, :] - Ve[:, :-1, :, :])[:, md, :] - (Vt[:, 1:, :, :] - Vt[:, :-1, :, :])[:, md, :]
    detail_err = float(np.sqrt(np.mean(np.concatenate([dr.reshape(-1), dd.reshape(-1)], axis=0) ** 2)))

    mask_t = torch.from_numpy(mask.astype(bool))
    weights = np.array([64.0, 16.0, 4.0, 1.0], dtype=np.float64) / 85.0
    resp_scores = []
    with torch.no_grad():
        for e in range(2):
            bt = dataset_cls(torch.from_numpy(Rt[e].astype(np.float32)), mask_t)[0]
            be = dataset_cls(torch.from_numpy(Re[e].astype(np.float32)), mask_t)[0]
            feats, logits = model({"features": torch.cat([bt, be], dim=0)})
            ratios = []
            for f in feats:
                f64 = f.double().numpy()
                ratios.append(float(np.linalg.norm(f64[1] - f64[0])) / max(float(np.linalg.norm(f64[0])), 1e-8))
            l64 = logits.double().numpy()
            resp_scores.append(float(np.dot(weights, ratios) + 0.02 * np.sqrt(np.mean((l64[1] - l64[0]) ** 2))))
    resp_err = 0.5 * (resp_scores[0] + resp_scores[1])
    return {
        "gain": gain_err,
        "spectrum": spec_err,
        "oxygen": oxy_err,
        "exchange": exch_err,
        "detail": detail_err,
        "response": resp_err,
    }


def main() -> int:
    workdir = Path(sys.argv[1])
    logdir = Path(sys.argv[2])
    logdir.mkdir(parents=True, exist_ok=True)

    cases: list[dict] = []
    families: dict[str, dict] = {}
    summary: dict = {}

    def record(family: str, name: str, passed: bool, detail: str, metrics: dict | None = None) -> None:
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    def finalize() -> int:
        total = len(cases)
        n_pass = sum(1 for c in cases if c["passed"])
        n_fail = total - n_pass
        reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
        payload = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "reward": reward,
            "families": families,
            "summary": summary,
            "cases": cases,
        }
        (logdir / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        (logdir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
        return 0

    try:
        # ===== Family 1: Integrity & Anti-Bypass (Pre-execution) =====
        pre_hash_ok = True
        pre_hash_msgs = []
        for fname, expected in FIXED_FILE_HASHES.items():
            fp = WORKSPACE / fname
            if not fp.is_file():
                pre_hash_ok = False
                pre_hash_msgs.append(f"missing {fname}")
            else:
                got = sha256_file(fp)
                if got != expected:
                    pre_hash_ok = False
                    pre_hash_msgs.append(f"{fname} hash mismatch")
        record(
            "integrity_and_anti_bypass",
            "static_fixed_files_pre",
            pre_hash_ok,
            "All fixed pipeline files match exact hashes" if pre_hash_ok else "; ".join(pre_hash_msgs),
        )

        ok_dp, msg_dp = check_ast_contract(WORKSPACE / "DataPath.py", REF_DATAPATH_SRC, "DataPath", "estimate_gain")
        record("integrity_and_anti_bypass", "ast_contract_DataPath", ok_dp, msg_dp)

        ok_pi, msg_pi = check_ast_contract(
            WORKSPACE / "run_parameter_images.py", REF_PARAM_SRC, "ParameterImages", "recover"
        )
        record("integrity_and_anti_bypass", "ast_contract_ParameterImages", ok_pi, msg_pi)

        if not (pre_hash_ok and ok_dp and ok_pi):
            summary["aborted_reason"] = "Pre-execution integrity/AST contract failed"
            return finalize()

        cand_pre_hashes = {
            "DataPath.py": sha256_file(WORKSPACE / "DataPath.py"),
            "run_parameter_images.py": sha256_file(WORKSPACE / "run_parameter_images.py"),
        }

        # ===== Generate 96 Hidden Samples (4 Regimes x 24 Pairs, Shuffled Names) =====
        rng = np.random.default_rng(2026123002)
        raw_samples = []
        for r in REGIMES:
            for i in range(24):
                raw_samples.append(generate_sample(rng, r, i))
        perm = rng.permutation(len(raw_samples))

        main_dir = workdir / "main_set"
        main_dir.mkdir(parents=True, exist_ok=True)
        samples_meta = []
        for slot, orig_idx in enumerate(perm):
            s = raw_samples[int(orig_idx)]
            sname = f"sample-{slot:03d}"
            folder = main_dir / sname
            in_hashes = write_sample(folder, s)
            samples_meta.append({
                "name": sname,
                "folder": folder,
                "regime": s["regime"],
                "H": s["H"],
                "W": s["W"],
                "basis": s["optics"]["basis"],
                "mask": s["optics"]["mask"],
                "truth_G": s["truth"]["G"],
                "truth_P": s["truth"]["P"],
                "in_hashes": in_hashes,
            })

        # ===== Run Main 96-Sample Process =====
        main_run = run_driver(main_dir, MAIN_TIMEOUT_SEC)
        cpu_ratio = main_run["cpu_time_sec"] / max(main_run["elapsed_sec"], 1.0)
        run_ok = (
            main_run["returncode"] == 0
            and not main_run["timed_out"]
            and main_run["elapsed_sec"] <= MAIN_TIMEOUT_SEC
            and main_run["peak_rss_bytes"] <= MAX_RSS_BYTES
            and main_run["max_children"] == 0
            and main_run["max_threads"] <= 16
            and (main_run["elapsed_sec"] <= 2.0 or cpu_ratio <= 2.35)
        )
        summary["main_run"] = {
            "returncode": main_run["returncode"],
            "timed_out": main_run["timed_out"],
            "elapsed_sec": round(main_run["elapsed_sec"], 3),
            "cpu_time_sec": round(main_run["cpu_time_sec"], 3),
            "peak_rss_mib": round(main_run["peak_rss_bytes"] / (1024 ** 2), 2),
            "max_threads": main_run["max_threads"],
            "max_children": main_run["max_children"],
        }
        record(
            "integrity_and_anti_bypass",
            "main_run_exit_and_resources",
            run_ok,
            (
                f"rc={main_run['returncode']} timed_out={main_run['timed_out']} "
                f"elapsed={main_run['elapsed_sec']:.2f}s peak_rss={main_run['peak_rss_bytes']/(1024**2):.1f}MiB "
                f"children={main_run['max_children']} threads={main_run['max_threads']} cpu_ratio={cpu_ratio:.2f}"
                + ("" if run_ok else f" stderr={main_run['stderr'][:300]!r}")
            ),
            summary["main_run"],
        )

        # Post-run file & input immutability
        post_ok = True
        post_msgs = []
        for fname, expected in FIXED_FILE_HASHES.items():
            if sha256_file(WORKSPACE / fname) != expected:
                post_ok = False
                post_msgs.append(f"{fname} modified")
        for fname, expected in cand_pre_hashes.items():
            if sha256_file(WORKSPACE / fname) != expected:
                post_ok = False
                post_msgs.append(f"{fname} self-modified")
        for sm in samples_meta:
            for in_name, expected in sm["in_hashes"].items():
                if sha256_file(sm["folder"] / in_name) != expected:
                    post_ok = False
                    post_msgs.append(f"{sm['name']}/{in_name} modified")
                    break
        record(
            "integrity_and_anti_bypass",
            "post_run_immutability",
            post_ok,
            "All workspace fixed files and all 384 input files unchanged" if post_ok else "; ".join(post_msgs[:10]),
        )

        if not (run_ok and post_ok):
            summary["aborted_reason"] = "Main driver execution or immutability check failed"
            return finalize()

        # Verify binary output schema & load all outputs
        schema_ok = True
        schema_msgs = []
        loaded_outputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for sm in samples_meta:
            H, W = sm["H"], sm["W"]
            g_path = sm["folder"] / "gain"
            c_path = sm["folder"] / "coeff"
            exp_g = W * 100 * 8
            exp_c = 2 * H * W * 5 * 8
            if not g_path.is_file() or g_path.stat().st_size != exp_g:
                schema_ok = False
                schema_msgs.append(f"{sm['name']}/gain missing or wrong size")
                continue
            if not c_path.is_file() or c_path.stat().st_size != exp_c:
                schema_ok = False
                schema_msgs.append(f"{sm['name']}/coeff missing or wrong size")
                continue
            G = np.fromfile(g_path, dtype="<f8").reshape(W, 100)
            P = np.fromfile(c_path, dtype="<f8").reshape(2 * H, W, 5)
            loaded_outputs[sm["name"]] = (G, P)
        record(
            "integrity_and_anti_bypass",
            "binary_output_schema",
            schema_ok,
            "All 96 gain and coeff outputs present with exact float64 byte counts" if schema_ok else "; ".join(schema_msgs[:10]),
        )
        if not schema_ok:
            summary["aborted_reason"] = "Binary output schema mismatch"
            return finalize()

        # ===== Family 2: Reproducibility & Order/Name Invariance =====
        pick_a = next(sm for sm in samples_meta if sm["regime"] == "turnaround")
        pick_b = next(sm for sm in samples_meta if sm["regime"] == "monitor")
        # Ensure reversed order relative to main run sorted order
        pair_orig = sorted([pick_a, pick_b], key=lambda s: s["name"])
        repro_dir = workdir / "repro_set"
        repro_dir.mkdir(parents=True, exist_ok=True)
        # Assign new names so the earlier sample sorts AFTER the later sample
        repro_map = [
            (pair_orig[1], repro_dir / "sample-alpha01"),
            (pair_orig[0], repro_dir / "sample-omega99"),
        ]
        repro_in_hashes = {}
        for orig_sm, dst in repro_map:
            dst.mkdir(parents=True, exist_ok=True)
            repro_in_hashes[dst.name] = {}
            for in_name in ("scan.dat", "white.dat", "dark.dpic", "optics.npz"):
                shutil.copy2(orig_sm["folder"] / in_name, dst / in_name)
                repro_in_hashes[dst.name][in_name] = sha256_file(dst / in_name)

        repro_run = run_driver(repro_dir, REPRO_TIMEOUT_SEC)
        repro_in_ok = all(
            sha256_file(repro_dir / dname / in_name) == h
            for dname, hmap in repro_in_hashes.items()
            for in_name, h in hmap.items()
        )
        repro_fixed_ok = all(sha256_file(WORKSPACE / f) == h for f, h in FIXED_FILE_HASHES.items())
        repro_exec_ok = (
            repro_run["returncode"] == 0
            and not repro_run["timed_out"]
            and repro_run["elapsed_sec"] <= REPRO_TIMEOUT_SEC
            and repro_run["peak_rss_bytes"] <= MAX_RSS_BYTES
            and repro_run["max_children"] == 0
            and repro_in_ok
            and repro_fixed_ok
        )
        summary["repro_run"] = {
            "returncode": repro_run["returncode"],
            "elapsed_sec": round(repro_run["elapsed_sec"], 3),
            "peak_rss_mib": round(repro_run["peak_rss_bytes"] / (1024 ** 2), 2),
        }
        record(
            "reproducibility_and_invariance",
            "repro_run_execution",
            repro_exec_ok,
            (
                f"rc={repro_run['returncode']} elapsed={repro_run['elapsed_sec']:.2f}s "
                f"peak_rss={repro_run['peak_rss_bytes']/(1024**2):.1f}MiB inputs_ok={repro_in_ok}"
            ),
            summary["repro_run"],
        )

        max_g_diff = float("inf")
        max_p_diff = float("inf")
        if repro_exec_ok:
            diffs_g = []
            diffs_p = []
            for orig_sm, dst in repro_map:
                H, W = orig_sm["H"], orig_sm["W"]
                G_ref, P_ref = loaded_outputs[orig_sm["name"]]
                G_rep = np.fromfile(dst / "gain", dtype="<f8").reshape(W, 100)
                P_rep = np.fromfile(dst / "coeff", dtype="<f8").reshape(2 * H, W, 5)
                diffs_g.append(float(np.max(np.abs(G_rep - G_ref))))
                diffs_p.append(float(np.max(np.abs(P_rep - P_ref))))
            max_g_diff = max(diffs_g)
            max_p_diff = max(diffs_p)
        agree_ok = repro_exec_ok and np.isfinite(max_g_diff) and np.isfinite(max_p_diff) and max_g_diff <= REPRO_ABS_TOL and max_p_diff <= REPRO_ABS_TOL
        record(
            "reproducibility_and_invariance",
            "cross_process_reversed_order_agreement",
            agree_ok,
            f"max_abs_diff_gain={max_g_diff:.3e}, max_abs_diff_coeff={max_p_diff:.3e} (limit {REPRO_ABS_TOL:.1e})",
            {"max_gain_diff": max_g_diff, "max_coeff_diff": max_p_diff},
        )

        # ===== Family 3: Hard Physical & Conservation Invariants (Whole Field, All 96 Pairs) =====
        all_finite = True
        g_min, g_max = float("inf"), float("-inf")
        p_min, p_max = float("inf"), float("-inf")
        ht_min, ht_max = float("inf"), float("-inf")
        max_stat = 0.0
        max_hb_bal = 0.0
        max_d2 = float("-inf")
        max_nd3 = float("-inf")

        for sm in samples_meta:
            H = sm["H"]
            G, P = loaded_outputs[sm["name"]]
            if not (np.isfinite(G).all() and np.isfinite(P).all()):
                all_finite = False
                continue
            g_min = min(g_min, float(G.min()))
            g_max = max(g_max, float(G.max()))
            p_min = min(p_min, float(P.min()))
            p_max = max(p_max, float(P.max()))
            Ht = P[..., 2] + P[..., 3]
            ht_min = min(ht_min, float(Ht.min()))
            ht_max = max(ht_max, float(Ht.max()))
            D = P[H:] - P[:H]
            max_stat = max(
                max_stat,
                float(np.max(np.abs(D[..., 0]))),
                float(np.max(np.abs(D[..., 1]))),
                float(np.max(np.abs(D[..., 4]))),
            )
            max_hb_bal = max(max_hb_bal, float(np.max(np.abs(D[..., 2] + D[..., 3]))))
            max_d2 = max(max_d2, float(np.max(D[..., 2])))
            max_nd3 = max(max_nd3, float(np.max(-D[..., 3])))

        record("physical_and_conservation_invariants", "all_finite", all_finite, f"finite={all_finite}")
        record(
            "physical_and_conservation_invariants",
            "gain_bounds",
            all_finite and g_min >= 0.4 and g_max <= 2.5,
            f"G in [{g_min:.6f}, {g_max:.6f}] vs [0.4, 2.5]",
        )
        record(
            "physical_and_conservation_invariants",
            "coeff_bounds",
            all_finite and p_min >= 0.0 and p_max <= 1.0,
            f"P in [{p_min:.6f}, {p_max:.6f}] vs [0.0, 1.0]",
        )
        record(
            "physical_and_conservation_invariants",
            "ht_bounds",
            all_finite and ht_min >= 0.1 and ht_max <= 1.0,
            f"Ht in [{ht_min:.6f}, {ht_max:.6f}] vs [0.1, 1.0]",
        )
        record(
            "physical_and_conservation_invariants",
            "stationarity_invariant",
            all_finite and max_stat <= 1e-7,
            f"max(|D0|,|D1|,|D4|)={max_stat:.3e} <= 1e-7",
        )
        record(
            "physical_and_conservation_invariants",
            "haemoglobin_mass_conservation",
            all_finite and max_hb_bal <= 1e-7,
            f"max|D2+D3|={max_hb_bal:.3e} <= 1e-7",
        )
        record(
            "physical_and_conservation_invariants",
            "deoxygenation_direction",
            all_finite and max_d2 <= 1e-7 and max_nd3 <= 1e-7,
            f"max(D2)={max_d2:.3e}, max(-D3)={max_nd3:.3e} <= 1e-7",
        )

        if not (all_finite and g_min >= 0.4 and g_max <= 2.5 and ht_min >= 0.1):
            summary["aborted_reason"] = "Invalid/non-finite/out-of-range outputs prevent metric scoring"
            return finalize()

        # ===== Families 4-8: Quantitative Accuracy & Frozen Encoder Response =====
        from imaging import DatasetSuperpixelImage, ImageModel

        model = ImageModel().eval()
        regime_scores: dict[str, list[dict[str, float]]] = {r: [] for r in REGIMES}
        for sm in samples_meta:
            G_est, P_est = loaded_outputs[sm["name"]]
            sc = score_pair(
                G_est, P_est, sm["truth_G"], sm["truth_P"], sm["basis"], sm["mask"], model, DatasetSuperpixelImage
            )
            regime_scores[sm["regime"]].append(sc)

        regime_means: dict[str, dict[str, float]] = {}
        for r in REGIMES:
            regime_means[r] = {m: float(np.mean([s[m] for s in regime_scores[r]])) for m in METRICS}
            fam_name = f"regime_{r}"
            for m in METRICS:
                val = regime_means[r][m]
                lim = ACCEPTANCE[r][m]
                hr = 100.0 * (1.0 - val / lim)
                record(
                    fam_name,
                    f"{r}_{m}",
                    val <= lim,
                    f"{val:.6f} <= {lim:.6f} (headroom {hr:+.1f}%)",
                    {"value": val, "limit": lim, "headroom_pct": round(hr, 2)},
                )

        pooled_means = {m: float(np.mean([regime_means[r][m] for r in REGIMES])) for m in METRICS}
        for m in METRICS:
            val = pooled_means[m]
            lim = ACCEPTANCE["pooled"][m]
            hr = 100.0 * (1.0 - val / lim)
            record(
                "pooled_accuracy_and_encoder",
                f"pooled_{m}",
                val <= lim,
                f"{val:.6f} <= {lim:.6f} (headroom {hr:+.1f}%)",
                {"value": val, "limit": lim, "headroom_pct": round(hr, 2)},
            )

        summary["regime_means"] = regime_means
        summary["pooled_means"] = pooled_means
        return finalize()
    except Exception as exc:
        record("verifier_runtime", "unhandled_exception", False, f"{type(exc).__name__}: {exc}")
        summary["traceback"] = traceback.format_exc()[-2000:]
        return finalize()


if __name__ == "__main__":
    raise SystemExit(main())
