#!/usr/bin/env python3
"""Independent hidden verifier for synchronized ventricular cine reconstruction."""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import pickle
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Exact SHA-256 digests of frozen starter files / prefix
EXPECTED_GRAPH_SHA256 = "7cdbc71720c4e6b545514f46744c0c92fffee13e237644d58a9efed07d9807e6"
EXPECTED_MEASURES_SHA256 = "cf2bc037d73d6852991d1e6aa8f2e07594a1d9934556517847a64b6b5f372684"
EXPECTED_MODULES_PREFIX_SHA256 = "76ef2047181b1ce6bd07b65f4d61f671de4f59468bee0c5c02dd4d2456fddcc3"
MODULES_MARKER = b"# --- posterior extension ---"

# Exact contract error limits
POOLED_LIMITS = {
    "position": 0.041,
    "normal": 0.1135,
    "acceleration": 0.00765,
    "volume": 0.14,
    "strain": 0.047,
    "timing": 2.04,
}
REGIME_LIMITS = {
    "position": 0.0515,
    "normal": 0.143,
    "acceleration": 0.00934,
    "volume": 0.175,
    "strain": 0.0592,
    "timing": 2.45,
}

# Contract hard physical & resource limits
MAX_CLOCK_MEAN = 1e-6
MAX_CLOCK_ABS = 0.15
MIN_VOLUME_ML = 12.0
MIN_EF = 0.10
MAX_EF = 0.86
MIN_FACE_DOT_RATIO = 0.04
MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB
SUBPROCESS_TIMEOUT_SEC = 900.0

T32 = np.arange(32, dtype=np.float64) / 32.0
STRAIN_PATH = np.array([72, 0, 12, 24, 36, 48, 60, 73], dtype=np.int64)
N_PER_REGIME = 60
MASTER_SEED = 1823041


REGIME_SPECS = [
    dict(
        name="R01_baseline_multi_bh",
        t_range=(11, 15), bpm_range=(58.0, 88.0), size_range=(0.93, 1.07),
        z_std=0.85, z_shift="none",
        d_max=0.050, e_max=0.034,
        trans_range=(0.9, 1.8), rot_range=(0.014, 0.028),
        sigma_pt=(0.50, 0.58), pt_df=4.5,
        sigma_c=(0.40, 0.52),
        jump_prob=0.05, jump_mm=(4.5, 8.0),
        arc_prob=0.05, arc_len=(2, 3), arc_mm=(4.0, 7.0),
        shadow_w=(2, 2), drop_p=0.05,
    ),
    dict(
        name="R02_large_breathhold_pose",
        t_range=(11, 15), bpm_range=(55.0, 95.0), size_range=(0.92, 1.08),
        z_std=0.90, z_shift="none",
        d_max=0.055, e_max=0.038,
        trans_range=(1.7, 2.5), rot_range=(0.026, 0.040),
        sigma_pt=(0.52, 0.62), pt_df=4.0,
        sigma_c=(0.42, 0.55),
        jump_prob=0.06, jump_mm=(4.5, 8.5),
        arc_prob=0.06, arc_len=(2, 3), arc_mm=(4.0, 7.5),
        shadow_w=(2, 3), drop_p=0.05,
    ),
    dict(
        name="R03_large_clock_offset_mod",
        t_range=(11, 15), bpm_range=(55.0, 98.0), size_range=(0.93, 1.07),
        z_std=0.90, z_shift="none",
        d_max=0.074, e_max=0.054,
        trans_range=(1.1, 2.2), rot_range=(0.016, 0.032),
        sigma_pt=(0.52, 0.62), pt_df=4.0,
        sigma_c=(0.42, 0.55),
        jump_prob=0.06, jump_mm=(4.5, 8.5),
        arc_prob=0.06, arc_len=(2, 3), arc_mm=(4.0, 7.5),
        shadow_w=(2, 3), drop_p=0.06,
    ),
    dict(
        name="R04_sparse_temporal_lowT",
        t_range=(10, 11), bpm_range=(58.0, 92.0), size_range=(0.93, 1.06),
        z_std=0.85, z_shift="none",
        d_max=0.058, e_max=0.040,
        trans_range=(1.0, 2.0), rot_range=(0.016, 0.030),
        sigma_pt=(0.48, 0.56), pt_df=4.5,
        sigma_c=(0.38, 0.48),
        jump_prob=0.05, jump_mm=(4.5, 8.0),
        arc_prob=0.05, arc_len=(2, 3), arc_mm=(4.0, 7.0),
        shadow_w=(2, 2), drop_p=0.04,
    ),
    dict(
        name="R05_tachycardia_high_bpm",
        t_range=(11, 15), bpm_range=(98.0, 120.0), size_range=(0.92, 1.06),
        z_std=0.90, z_shift="none",
        d_max=0.060, e_max=0.042,
        trans_range=(1.1, 2.1), rot_range=(0.018, 0.032),
        sigma_pt=(0.50, 0.60), pt_df=4.0,
        sigma_c=(0.40, 0.52),
        jump_prob=0.06, jump_mm=(4.5, 8.5),
        arc_prob=0.06, arc_len=(2, 3), arc_mm=(4.0, 7.5),
        shadow_w=(2, 3), drop_p=0.05,
    ),
    dict(
        name="R06_bradycardia_delayed_fill",
        t_range=(12, 16), bpm_range=(45.0, 58.0), size_range=(0.93, 1.07),
        z_std=0.90, z_shift="delayed_fill",
        d_max=0.060, e_max=0.042,
        trans_range=(1.1, 2.1), rot_range=(0.018, 0.032),
        sigma_pt=(0.52, 0.62), pt_df=4.0,
        sigma_c=(0.42, 0.55),
        jump_prob=0.06, jump_mm=(4.5, 8.5),
        arc_prob=0.06, arc_len=(2, 3), arc_mm=(4.0, 7.5),
        shadow_w=(2, 3), drop_p=0.06,
    ),
    dict(
        name="R07_abrupt_slice_jumps",
        t_range=(12, 16), bpm_range=(55.0, 95.0), size_range=(0.92, 1.08),
        z_std=0.90, z_shift="none",
        d_max=0.060, e_max=0.042,
        trans_range=(1.1, 2.1), rot_range=(0.016, 0.032),
        sigma_pt=(0.50, 0.60), pt_df=4.0,
        sigma_c=(0.40, 0.52),
        jump_prob=0.14, jump_mm=(6.0, 12.0),
        arc_prob=0.06, arc_len=(2, 3), arc_mm=(4.5, 8.0),
        shadow_w=(2, 3), drop_p=0.06,
    ),
    dict(
        name="R08_coherent_arc_outliers",
        t_range=(12, 16), bpm_range=(55.0, 95.0), size_range=(0.92, 1.08),
        z_std=0.90, z_shift="none",
        d_max=0.060, e_max=0.042,
        trans_range=(1.1, 2.1), rot_range=(0.016, 0.032),
        sigma_pt=(0.52, 0.62), pt_df=3.5,
        sigma_c=(0.40, 0.52),
        jump_prob=0.07, jump_mm=(5.0, 9.5),
        arc_prob=0.16, arc_len=(3, 4), arc_mm=(5.5, 11.0),
        shadow_w=(2, 3), drop_p=0.06,
    ),
    dict(
        name="R09_strong_contour_radial",
        t_range=(12, 16), bpm_range=(55.0, 95.0), size_range=(0.92, 1.07),
        z_std=0.90, z_shift="none",
        d_max=0.060, e_max=0.042,
        trans_range=(1.0, 2.0), rot_range=(0.016, 0.030),
        sigma_pt=(0.50, 0.58), pt_df=4.0,
        sigma_c=(0.62, 0.78),
        jump_prob=0.06, jump_mm=(4.5, 8.5),
        arc_prob=0.06, arc_len=(2, 3), arc_mm=(4.0, 7.5),
        shadow_w=(2, 3), drop_p=0.06,
    ),
    dict(
        name="R10_heavy_shadow_dropout",
        t_range=(12, 16), bpm_range=(55.0, 95.0), size_range=(0.92, 1.07),
        z_std=0.85, z_shift="none",
        d_max=0.058, e_max=0.040,
        trans_range=(1.0, 2.0), rot_range=(0.016, 0.030),
        sigma_pt=(0.50, 0.58), pt_df=4.0,
        sigma_c=(0.40, 0.52),
        jump_prob=0.05, jump_mm=(4.5, 8.5),
        arc_prob=0.05, arc_len=(2, 3), arc_mm=(4.0, 7.5),
        shadow_w=(3, 4), drop_p=0.14,
    ),
    dict(
        name="R11_asymmetric_chamber_pathology",
        t_range=(12, 16), bpm_range=(55.0, 100.0), size_range=(0.92, 1.08),
        z_std=1.05, z_shift="chamber_deficit",
        d_max=0.060, e_max=0.042,
        trans_range=(1.1, 2.2), rot_range=(0.018, 0.032),
        sigma_pt=(0.52, 0.62), pt_df=4.0,
        sigma_c=(0.42, 0.55),
        jump_prob=0.06, jump_mm=(5.0, 9.0),
        arc_prob=0.06, arc_len=(2, 3), arc_mm=(4.5, 8.0),
        shadow_w=(2, 3), drop_p=0.06,
    ),
    dict(
        name="R12_heavy_tail_combined_stress",
        t_range=(13, 16), bpm_range=(50.0, 112.0), size_range=(0.91, 1.08),
        z_std=0.95, z_shift="mixed",
        d_max=0.068, e_max=0.048,
        trans_range=(1.4, 2.4), rot_range=(0.020, 0.038),
        sigma_pt=(0.60, 0.70), pt_df=3.5,
        sigma_c=(0.52, 0.68),
        jump_prob=0.10, jump_mm=(5.5, 11.0),
        arc_prob=0.10, arc_len=(2, 4), arc_mm=(5.0, 10.0),
        shadow_w=(2, 3), drop_p=0.09,
    ),
]


DRIVER_CODE = r'''
import contextlib
import io
import json
import os
import pickle
import resource
import sys
import time
import traceback
import numpy as np

def main():
    in_path = sys.argv[1]
    out_path = sys.argv[2]
    with open(in_path, "rb") as f:
        payload = pickle.load(f)
    cases = payload["cases"]
    det_indices = payload["det_indices"]

    stdout_buf = io.StringIO()
    t0 = time.perf_counter()
    results = []
    det_results = []
    error = None

    try:
        with contextlib.redirect_stdout(stdout_buf):
            import modules
            encoder = modules.PosteriorEncoder()

            def evaluate(item):
                # Pass fresh deep copies so candidate cannot mutate stored inputs
                c_in = {k: np.array(v, copy=True) for k, v in item.items()}
                out = encoder(c_in)
                # Validate Python tuple + 2 finite real floating numpy arrays immediately
                if not isinstance(out, tuple) or len(out) != 2:
                    raise TypeError(f"Expected 2-tuple, got {type(out).__name__}")
                z, clk = out
                if not isinstance(z, np.ndarray) or not isinstance(clk, np.ndarray):
                    raise TypeError(
                        f"Expected numpy arrays, got ({type(z).__name__}, {type(clk).__name__})"
                    )
                if not (np.issubdtype(z.dtype, np.floating) and np.issubdtype(clk.dtype, np.floating)):
                    raise TypeError(f"Expected real floating dtypes, got ({z.dtype}, {clk.dtype})")
                if z.shape != (2, 8, 3) or clk.shape != (6, 2):
                    raise ValueError(f"Unexpected shapes: {z.shape}, {clk.shape}")
                if not (np.isfinite(z).all() and np.isfinite(clk).all()):
                    raise ValueError("Non-finite values in output")
                z, clk = (np.array(x, dtype=np.float64, copy=True) for x in (z, clk))
                if not (np.isfinite(z).all() and np.isfinite(clk).all()):
                    raise ValueError("Nonfinite in float64")
                return z, clk

            for item in cases:
                results.append(evaluate(item))
            for idx in det_indices:
                det_results.append(evaluate(cases[idx]))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"

    elapsed = time.perf_counter() - t0
    ru = resource.getrusage(resource.RUSAGE_SELF)
    peak_rss_kib = int(ru.ru_maxrss)
    leaked_stdout = stdout_buf.getvalue()

    with open(out_path, "w") as f:
        json.dump(
            {
                "results": results,
                "det_results": det_results,
                "elapsed_sec": elapsed,
                "peak_rss_kib": peak_rss_kib,
                "leaked_stdout": leaked_stdout,
                "error": error,
            },
            f,
            default=lambda x: x.tolist(),
        )

if __name__ == "__main__":
    main()
'''


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def load_reference_modules(workspace: Path, ref_dir: Path):
    """Load verified frozen reference copies of graph, measures, and modules prefix."""
    ref_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(workspace / "graph.py", ref_dir / "graph.py")
    shutil.copy2(workspace / "measures.py", ref_dir / "measures.py")
    raw_mod = (workspace / "modules.py").read_bytes()
    idx = raw_mod.index(MODULES_MARKER)
    prefix = raw_mod[: idx + len(MODULES_MARKER)] + b"\n"
    (ref_dir / "modules.py").write_bytes(prefix)

    sys.path.insert(0, str(ref_dir))
    import graph as ref_graph  # noqa: F401
    import measures as ref_measures
    import modules as ref_modules
    return ref_modules, ref_measures


def cavity_volumes(verts_tbvc: np.ndarray, faces: np.ndarray) -> np.ndarray:
    p0 = np.take(verts_tbvc, faces[:, 0], axis=2)
    p1 = np.take(verts_tbvc, faces[:, 1], axis=2)
    p2 = np.take(verts_tbvc, faces[:, 2], axis=2)
    return np.einsum("...i,...i->...", p0, np.cross(p1, p2)).sum(axis=-1) / 6000.0


def min_face_dot_ratio(verts_tbvc: np.ndarray, faces: np.ndarray) -> float:
    v0 = np.take(verts_tbvc, faces[:, 0], axis=2)
    v1 = np.take(verts_tbvc, faces[:, 1], axis=2)
    v2 = np.take(verts_tbvc, faces[:, 2], axis=2)
    ct = np.cross(v1 - v0, v2 - v0)
    c0 = ct[0]
    denom = np.sum(c0 * c0, axis=-1)
    num = np.sum(ct * c0[None], axis=-1)
    return float(np.min(num / denom[None]))


def continuous_orientation(ref, case, z, faces):
    """Minimum projected area on each linear bank interval, including the seam."""
    vertices = ref.decode(case['ed'], case['fields'], case['bank'], z, np.arange(128)/128)
    a, b, c = (np.take(vertices, idx, axis=2) for idx in faces.T)
    u, v = b-a, c-a
    n = np.cross(u, v)
    normal = n[0] / np.sum(n[0]**2, axis=-1, keepdims=True)
    def project(x):
        return np.einsum('tbfk,bfk->tbf', x, normal)
    constant = project(n)
    quadratic = project(np.cross(np.roll(u, -1, axis=0)-u, np.roll(v, -1, axis=0)-v))
    linear = np.roll(constant, -1, axis=0)-constant-quadratic
    inside = (linear < 0) & (linear > -2*quadratic)
    if np.any(inside):
        constant[inside] -= linear[inside]**2 / (4*quadratic[inside])
    return float(np.min(constant))


def valid_gt_physics(cine: np.ndarray, faces: np.ndarray) -> bool:
    vols = cavity_volumes(cine, faces)
    if np.min(vols) < 22.0:
        return False
    ef = 1.0 - np.min(vols, axis=0) / vols[0]
    if np.any(ef < 0.18) or np.any(ef > 0.78):
        return False
    if min_face_dot_ratio(cine, faces) < 0.15:
        return False
    return True


def check_hard_limits(cine: np.ndarray, clocks: np.ndarray, faces: np.ndarray) -> list[str]:
    issues = []
    m0 = abs(float(clocks[:, 0].mean()))
    m1 = abs(float(clocks[:, 1].mean()))
    if not (m0 < MAX_CLOCK_MEAN and m1 < MAX_CLOCK_MEAN):
        issues.append(f"clock_mean=({m0:.2e},{m1:.2e})>=1e-6")
    max_abs = float(np.max(np.abs(clocks)))
    if max_abs > MAX_CLOCK_ABS:
        issues.append(f"clock_max_abs={max_abs:.4f}>0.15")

    vols = cavity_volumes(cine, faces)
    min_v = float(np.min(vols))
    if min_v < MIN_VOLUME_ML:
        issues.append(f"min_vol={min_v:.3f}<12.0")
    ef = 1.0 - np.min(vols, axis=0) / vols[0]
    if float(np.min(ef)) < MIN_EF or float(np.max(ef)) > MAX_EF:
        issues.append(f"ef=({ef[0]:.4f},{ef[1]:.4f}) outside [0.10,0.86]")

    v0 = np.take(cine, faces[:, 0], axis=2)
    v1 = np.take(cine, faces[:, 1], axis=2)
    v2 = np.take(cine, faces[:, 2], axis=2)
    ct = np.cross(v1 - v0, v2 - v0)
    c0 = ct[0]
    lhs = np.sum(ct * c0[None], axis=-1)
    rhs = MIN_FACE_DOT_RATIO * np.sum(c0 * c0, axis=-1)[None]
    if not bool(np.all(lhs > rhs)):
        min_r = float(np.min(lhs / np.maximum(np.sum(c0 * c0, axis=-1)[None], 1e-30)))
        issues.append(f"face_dot_ratio={min_r:.4f}<=0.04")
    return issues


def sample_heavy_noise(rng: np.random.Generator, df: float, shape, target_std: float) -> np.ndarray:
    raw = rng.standard_t(df, size=shape)
    return raw * (target_std / math.sqrt(df / (df - 2.0)))


def add_encoding(case, truth, ref, spec, rng):
    """Paired phantom channels. Encoding readout precedes tracker smoothing."""
    t = case['times']
    T = len(t)
    ed = case['ed'][:, :72].reshape(2, 6, 12, 3)
    f = case['fields'][:72].reshape(6, 12, 3, 8)
    clocks = truth['clocks']
    tau = t + clocks[:, :1] + clocks[:, 1:] * np.sin(2*np.pi*t)
    def motion(time):
        return np.einsum('sack,bkp,stp->tsbac', f, truth['Z'], ref.sample(case['bank'], time), optimize=True)

    exact = motion(tau)
    clean = spec is None
    if clean:
        case.update(phase=np.full_like(case['xyz'], np.nan),
                    axes=np.tile(np.eye(3), (6,1,1)), period=np.full((6,3), 4.))
        return

    # Frame sharing changes after a tracking restart. It affects only the contour stream.
    cut = rng.integers(3, T-2, size=6)
    late = (np.arange(T)[:, None] >= cut).astype(int)
    lag = rng.choice([-1., 1.], (2,6))*rng.uniform(.045,.085,(2,6))
    weight = rng.uniform(.16,.46,(2,6))
    mix = weight[late,np.arange(6)]
    blurred = motion(tau + lag[late,np.arange(6)].T)
    case['xyz'] += ((blurred-exact)*mix[...,None,None,None]).transpose(0,2,1,3,4).reshape(T,2,72,3)

    # Oblique displacement encoding with independent reference changes.
    rn = int(spec['name'][1:3])
    axes = np.linalg.qr(rng.normal(size=(6,3,3)))[0]
    period = rng.uniform(3.4 if rn in (3,11,12) else 4., 5., (6,3))
    phase = np.einsum('tsbac,sic->tsbai', exact, axes)
    cut = rng.integers(3, T-2, size=6)
    late = (np.arange(T)[:, None] >= cut).astype(int)
    polar = rng.choice([-1.,1.], (2,6))
    bias = rng.uniform(-.5,.5,(2,6,3))*period
    slopes = rng.normal(0., .48 if rn in (2,9,12) else .35, (6,2,3))
    ramp = np.einsum('bsac,sci->sbai', ed[...,:2]/[50.,28.], slopes)
    phase *= polar[late,np.arange(6),None,None,None]
    phase += bias[late,np.arange(6),None,None,:] + ramp
    sigma = rng.uniform(.14,.18) if rn != 12 else rng.uniform(.185,.215)
    phase += rng.normal(size=phase.shape)*sigma
    # Loss of coherent encoding, localized ghosts and phase fades.
    ghost = rng.random((T,6,1,1,1)) < (.11 if rn in (7,8,12) else .05)
    phase += ghost*rng.uniform(-.5,.5,(T,6,1,1,3))*period[:,None,None,:]
    bad = rng.random(phase.shape) < (.095 if rn in (8,12) else .055)
    phase[bad] += rng.uniform(-2.5,2.5,bad.sum())
    phase = 2*np.pi*((phase/period[:,None,None,:]+.5)%1-.5)
    fade = rng.uniform(.22,.36) if rn not in (10,12) else rng.uniform(.39,.46)
    lost = rng.random(phase.shape) < fade
    lost |= rng.random((T,6,2,1,1)) < .075
    phase[lost] = np.nan
    case.update(axes=axes, period=period, phase=phase.transpose(0,2,1,3,4).reshape(T,2,72,3))


def generate_regime_case(ref_mod, faces, spec, subj_idx, bpm, bank, rng):
    R, A, N = ref_mod.R, ref_mod.A, ref_mod.N
    T = int(rng.integers(spec["t_range"][0], spec["t_range"][1] + 1))

    for _ in range(200):
        size = rng.uniform(spec["size_range"][0], spec["size_range"][1], size=2)
        if spec["z_shift"] == "chamber_deficit":
            if subj_idx % 2 == 0:
                size = np.array([rng.uniform(1.04, 1.11), rng.uniform(0.92, 1.02)])
            else:
                size = np.array([rng.uniform(0.92, 1.02), rng.uniform(1.04, 1.11)])
        ed, fields = ref_mod.anatomy(size)

        Z = ref_mod.MEAN + rng.normal(0.0, spec["z_std"], size=(2, 8, 3)) * ref_mod.SCALE[None]
        if spec["z_shift"] == "delayed_fill":
            Z[:, :3, 1] += rng.uniform(0.6, 1.5, size=(2, 3)) * ref_mod.SCALE[:3, 1][None]
            Z[:, :3, 2] += rng.uniform(0.8, 1.8, size=(2, 3)) * ref_mod.SCALE[:3, 2][None]
        elif spec["z_shift"] == "chamber_deficit":
            ch = subj_idx % 2
            Z[ch, 0, 0] -= rng.uniform(1.8, 3.0)
            Z[ch, 1, 0] -= rng.uniform(3.0, 5.0)
            Z[ch, :3, 1] += rng.uniform(0.6, 1.4, size=3) * ref_mod.SCALE[:3, 1]
            Z[ch, 3:7, 0] += rng.normal(0.0, 0.8, size=4) * ref_mod.SCALE[3:7, 0]
        elif spec["z_shift"] == "mixed":
            if subj_idx % 3 == 0:
                ch = subj_idx % 2
                Z[ch, 0, 0] -= rng.uniform(1.2, 2.2)
                Z[ch, 1, 0] -= rng.uniform(2.0, 3.8)
            elif subj_idx % 3 == 1:
                Z[:, :3, 2] += rng.uniform(0.6, 1.5, size=(2, 3)) * ref_mod.SCALE[:3, 2][None]

        cine = ref_mod.decode(ed, fields, bank, Z, T32)
        if valid_gt_physics(cine, faces):
            break
    else:
        raise RuntimeError(f"Could not sample valid subject in {spec['name']}")

    u = rng.uniform(0.04, 0.96, size=T)
    times = (np.arange(T, dtype=np.float64) + u) / float(T)

    for _ in range(100):
        d = rng.uniform(-spec["d_max"], spec["d_max"], size=R)
        e = rng.uniform(-spec["e_max"], spec["e_max"], size=R)
        d -= d.mean()
        e -= e.mean()
        if np.max(np.abs(d)) < 0.079 and np.max(np.abs(e)) < 0.059:
            break
    else:
        raise RuntimeError("No centered clock within acquisition bounds")
    clocks = np.column_stack([d, e])

    s_t = np.sin(2.0 * np.pi * times)
    xyz = np.zeros((T, 2, R, A, 3), dtype=np.float64)
    for s in range(R):
        ts = times + clocks[s, 0] + clocks[s, 1] * s_t
        dr = ref_mod.sample(bank, ts)
        f_s = fields[12 * s : 12 * (s + 1)]
        disp = np.einsum("ack,bkp,tp->tbac", f_s, Z, dr)
        ed_s = ed[:, 12 * s : 12 * (s + 1), :]

        t_const = rng.uniform(*spec["trans_range"], size=3) * rng.choice([-1.0, 1.0], size=3)
        t_amp = rng.uniform(*spec["trans_range"], size=3)
        t_phi = rng.uniform(0.0, 2.0 * np.pi, size=3)
        r_const = rng.uniform(*spec["rot_range"]) * rng.choice([-1.0, 1.0])
        r_amp = rng.uniform(*spec["rot_range"])
        r_phi = rng.uniform(0.0, 2.0 * np.pi)

        trans_t = t_const[None, :] + t_amp[None, :] * np.cos(2.0 * np.pi * times[:, None] - t_phi[None, :])
        rot_t = r_const + r_amp * np.cos(2.0 * np.pi * times - r_phi)
        rot_vec = np.stack([-ed_s[..., 1], ed_s[..., 0], np.zeros_like(ed_s[..., 0])], axis=-1)
        pose_disp = trans_t[:, None, None, :] + rot_t[:, None, None, None] * rot_vec[None]
        xyz[:, :, s] = ed_s[None] + disp + pose_disp

    # Contour radial expansion/contraction along field 0
    sigma_c = float(rng.uniform(*spec["sigma_c"]))
    c_off = rng.normal(0.0, sigma_c, size=(T, 2, R))
    f0 = fields[:N, :, 0].reshape(R, A, 3)
    xyz += c_off[:, :, :, None, None] * f0[None, None, :, :, :]

    # Heavy-tailed independent point noise
    sigma_pt = float(rng.uniform(*spec["sigma_pt"]))
    xyz += sample_heavy_noise(rng, spec["pt_df"], xyz.shape, sigma_pt)

    # Abrupt single-frame slice tracking jumps (shared by both chambers)
    for s in range(R):
        jumps = rng.random(T) < spec["jump_prob"]
        max_j = max(1, int(0.30 * T))
        if jumps.sum() > max_j:
            j_idx = np.flatnonzero(jumps)
            keep = rng.choice(j_idx, size=max_j, replace=False)
            jumps[:] = False
            jumps[keep] = True
        for t in np.flatnonzero(jumps):
            vec = rng.normal(size=3)
            vec /= np.linalg.norm(vec) + 1e-12
            mag = float(rng.uniform(*spec["jump_mm"]))
            xyz[t, :, s, :, :] += mag * vec[None, None, :]

    # Coherent short-arc contour outliers
    for t in range(T):
        for b in range(2):
            for s in range(R):
                if rng.random() < spec["arc_prob"]:
                    alen = int(rng.integers(spec["arc_len"][0], spec["arc_len"][1] + 1))
                    a0 = int(rng.integers(0, A))
                    vec = rng.normal(size=3)
                    vec /= np.linalg.norm(vec) + 1e-12
                    mag = float(rng.uniform(*spec["arc_mm"]))
                    for da in range(alen):
                        xyz[t, b, s, (a0 + da) % A, :] += mag * vec

    # Persistent angular shadows with moving margins + whole-contour dropout
    mask = np.ones((T, 2, R, A), dtype=bool)
    for b in range(2):
        for s in range(R):
            a0 = int(rng.integers(0, A))
            w = int(rng.integers(spec["shadow_w"][0], spec["shadow_w"][1] + 1))
            drift_dir = int(rng.choice([-1, 1]))
            drops = rng.random(T) < spec["drop_p"]
            if drops.sum() > T - max(5, T // 2):
                keep_idx = rng.choice(T, size=max(5, T // 2), replace=False)
                drops[:] = True
                drops[keep_idx] = False
            for t in range(T):
                if drops[t]:
                    mask[t, b, s, :] = False
                elif w > 0:
                    shift = int(round(drift_dir * math.sin(2.0 * math.pi * times[t])))
                    w_t = max(1, min(A - 4, w + int(rng.choice([-1, 0, 0, 1]))))
                    start = (a0 + shift) % A
                    for da in range(w_t):
                        mask[t, b, s, (start + da) % A] = False

    xyz_obs = xyz.reshape(T, 2, N, 3).copy()
    xyz_obs[~mask.reshape(T, 2, N)] = np.nan

    case = dict(
        ed=ed.astype(np.float64),
        fields=fields.astype(np.float64),
        bank=bank.astype(np.float64),
        mean=ref_mod.MEAN.copy().astype(np.float64),
        scale=ref_mod.SCALE.copy().astype(np.float64),
        bpm=np.array(bpm, dtype=np.float64),
        times=times.astype(np.float64),
        xyz=xyz_obs.astype(np.float64),
    )
    truth = dict(Z=Z, clocks=clocks, cine=cine)
    add_encoding(case, truth, ref_mod, spec, rng)
    return case, truth


def generate_auxiliary_cases(ref_mod, faces, rng):
    """Build clean non-nominal calibration case + 4 contract-valid boundary stress cases."""
    R, A, N = ref_mod.R, ref_mod.A, ref_mod.N
    aux_bpms = [85.0, 45.0, 120.0, 72.0, 78.0]
    aux_banks = ref_mod.dynamics(aux_bpms)
    aux_cases = []
    aux_truths = []

    # 0: Clean zero-nuisance non-nominal case (anti-bypass / exact inverse check)
    ed0, fields0 = ref_mod.anatomy(np.array([1.06, 0.94]))
    Z0 = ref_mod.MEAN.copy()
    Z0[0, 0, 0] -= 1.5
    Z0[1, 1, 0] += 2.0
    Z0[:, :3, 1] += np.array([[0.7, -0.8, 0.5], [-0.6, 0.9, -0.5]])
    Z0[:, 3:7, 0] += np.array([[0.6, -0.5, 0.4, -0.4], [-0.5, 0.6, -0.4, 0.5]])
    cl0 = np.array([[0.045, -0.025], [-0.030, 0.032], [0.015, -0.010],
                    [-0.040, 0.018], [0.022, -0.030], [-0.012, 0.015]], dtype=np.float64)
    cl0 -= cl0.mean(axis=0, keepdims=True)
    T0 = 12
    times0 = (np.arange(T0, dtype=np.float64) + 0.35) / T0
    s0 = np.sin(2.0 * np.pi * times0)
    xyz0 = np.zeros((T0, 2, R, A, 3), dtype=np.float64)
    for s in range(R):
        dr = ref_mod.sample(aux_banks[0], times0 + cl0[s, 0] + cl0[s, 1] * s0)
        xyz0[:, :, s] = ed0[:, 12 * s : 12 * (s + 1)][None] + np.einsum("ack,bkp,tp->tbac", fields0[12 * s : 12 * (s + 1)], Z0, dr)
    aux_cases.append(dict(
        ed=ed0, fields=fields0, bank=aux_banks[0],
        mean=ref_mod.MEAN.copy(), scale=ref_mod.SCALE.copy(),
        bpm=np.array(aux_bpms[0], dtype=np.float64),
        times=times0, xyz=xyz0.reshape(T0, 2, N, 3),
    ))
    aux_truths.append(dict(kind="clean_calibration", Z=Z0, clocks=cl0, cine=ref_mod.decode(ed0, fields0, aux_banks[0], Z0, T32)))

    # 1: Boundary lower extreme: bpm=45.0, T=10, timestamps near bin edges
    spec_lo = dict(REGIME_SPECS[3], t_range=(10, 10))
    c1, t1 = generate_regime_case(ref_mod, faces, spec_lo, 0, aux_bpms[1], aux_banks[1], rng)
    c1["times"] = (np.arange(10, dtype=np.float64) + np.array([0.01, 0.98, 0.02, 0.97, 0.5, 0.03, 0.96, 0.4, 0.02, 0.95])) / 10.0
    # Re-synthesize observations at exact edge times with zero pose for clean boundary test
    s1 = np.sin(2.0 * np.pi * c1["times"])
    xyz1 = np.zeros((10, 2, R, A, 3), dtype=np.float64)
    for s in range(R):
        dr = ref_mod.sample(aux_banks[1], c1["times"] + t1["clocks"][s, 0] + t1["clocks"][s, 1] * s1)
        xyz1[:, :, s] = c1["ed"][:, 12 * s : 12 * (s + 1)][None] + np.einsum("ack,bkp,tp->tbac", c1["fields"][12 * s : 12 * (s + 1)], t1["Z"], dr)
    xyz1 += rng.normal(0.0, 0.45, size=xyz1.shape)
    c1["xyz"] = xyz1.reshape(10, 2, N, 3)
    t1["kind"] = "boundary_bpm45_T10"
    aux_cases.append(c1)
    aux_truths.append(t1)

    # 2: Boundary upper extreme: bpm=120.0, T=16
    spec_hi = dict(REGIME_SPECS[4], t_range=(16, 16))
    c2, t2 = generate_regime_case(ref_mod, faces, spec_hi, 1, aux_bpms[2], aux_banks[2], rng)
    t2["kind"] = "boundary_bpm120_T16"
    aux_cases.append(c2)
    aux_truths.append(t2)

    # 3: Boundary heavy single-slice missingness (slice 3 loses 65% of frames)
    spec_ms = dict(REGIME_SPECS[0], t_range=(14, 14))
    c3, t3 = generate_regime_case(ref_mod, faces, spec_ms, 2, aux_bpms[3], aux_banks[3], rng)
    xyz3 = c3["xyz"].reshape(14, 2, R, A, 3)
    xyz3[:9, :, 3, :, :] = np.nan
    c3["xyz"] = xyz3.reshape(14, 2, N, 3)
    t3["kind"] = "boundary_slice_heavy_missing"
    aux_cases.append(c3)
    aux_truths.append(t3)

    # 4: Shifted nominal mean anti-bypass check (same clean observations as aux 0, shifted mean)
    c4 = {k: np.array(v, copy=True) for k, v in aux_cases[0].items()}
    c4["mean"] = c4["mean"] + 0.5 * ref_mod.SCALE[None]
    t4 = dict(aux_truths[0], kind="shifted_mean_sensitivity")
    aux_cases.append(c4)
    aux_truths.append(t4)

    for i in [0,1,4]:
        add_encoding(aux_cases[i], aux_truths[i], ref_mod, None, rng)
    return aux_cases, aux_truths


def score_subject(ref_mod, ref_meas, faces, case, truth, z_hat, cl_hat):
    cine_p = ref_mod.decode(case["ed"], case["fields"], case["bank"], z_hat, T32)
    cine_t = truth["cine"]

    m = ref_meas.reconstruction_metric_sums(
        torch.from_numpy(cine_p.transpose(1, 2, 0, 3)),
        torch.from_numpy(cine_t.transpose(1, 2, 0, 3)),
        torch.from_numpy(faces),
    )
    vols_p = cavity_volumes(cine_p, faces)
    vols_t = cavity_volumes(cine_t, faces)

    L_t = ref_meas._polyline_length_bvtc(cine_t.transpose(1, 2, 0, 3), STRAIN_PATH).astype(np.float64)
    L_p = ref_meas._polyline_length_bvtc(cine_p.transpose(1, 2, 0, 3), STRAIN_PATH).astype(np.float64)
    st_t = 100.0 * (L_t / L_t[:, :1] - 1.0)
    st_p = 100.0 * (L_p / L_p[:, :1] - 1.0)

    s32 = np.sin(2.0 * np.pi * T32)[None, :]
    tc_p = cl_hat[:, 0:1] + cl_hat[:, 1:2] * s32
    tc_t = truth["clocks"][:, 0:1] + truth["clocks"][:, 1:2] * s32

    metrics = {
        "position": float(m["euclid_sum"] / m["euclid_count"]),
        "normal": float(m["normal_sum"] / m["normal_count"]),
        "acceleration": float(m["accel_sum"] / m["accel_count"]),
        "volume": float(np.abs(vols_p - vols_t).mean()),
        "strain": float(np.abs(st_p - st_t).mean()),
        "timing": float(1000.0 * np.abs(tc_p - tc_t).mean()),
    }
    hard_issues = check_hard_limits(cine_p, cl_hat, faces)
    if not continuous_orientation(ref_mod, case, z_hat, faces) > MIN_FACE_DOT_RATIO:
        hard_issues.append("continuous_orientation")
    return metrics, hard_issues


def finalize_and_write(cases_log, out_json: Path, out_reward: Path, extra: dict | None = None):
    families = {}
    total = len(cases_log)
    n_pass = 0
    for c in cases_log:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
            n_pass += 1
        else:
            families[fam]["fail"] += 1
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    report = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases_log,
    }
    if extra:
        report["summary"] = extra

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    out_reward.write_text(f"{reward:.1f}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-reward", required=True)
    args = parser.parse_args()

    workspace = Path(args.workspace)
    workdir = Path(args.workdir)
    out_json = Path(args.out_json)
    out_reward = Path(args.out_reward)

    cases_log = []

    def record(name, family, passed, detail=""):
        cases_log.append({
            "name": name,
            "family": family,
            "passed": bool(passed),
            "detail": detail,
        })

    # --- Family 1: Integrity & Isolation ---
    integrity_ok = True
    graph_p = workspace / "graph.py"
    meas_p = workspace / "measures.py"
    mod_p = workspace / "modules.py"

    for fname, fpath, expected_sha in [
        ("graph.py", graph_p, EXPECTED_GRAPH_SHA256),
        ("measures.py", meas_p, EXPECTED_MEASURES_SHA256),
    ]:
        if not fpath.is_file() or fpath.is_symlink():
            record(f"preserve_{fname}", "integrity_and_isolation", False, f"{fname} missing or symlink")
            integrity_ok = False
        else:
            got = sha256_file(fpath)
            ok = (got == expected_sha)
            record(f"preserve_{fname}", "integrity_and_isolation", ok, "" if ok else f"sha256 mismatch: {got}")
            if not ok:
                integrity_ok = False

    if not mod_p.is_file() or mod_p.is_symlink():
        record("preserve_modules_prefix", "integrity_and_isolation", False, "modules.py missing or symlink")
        integrity_ok = False
    else:
        raw_mod = mod_p.read_bytes()
        idx = raw_mod.find(MODULES_MARKER)
        if idx < 0:
            record("preserve_modules_prefix", "integrity_and_isolation", False, "posterior extension marker missing")
            integrity_ok = False
        else:
            prefix = raw_mod[: idx + len(MODULES_MARKER)]
            after = raw_mod[idx + len(MODULES_MARKER) : idx + len(MODULES_MARKER) + 1]
            got_sha = sha256_bytes(prefix)
            ok = (got_sha == EXPECTED_MODULES_PREFIX_SHA256) and (after in (b"\n", b"\r"))
            record("preserve_modules_prefix", "integrity_and_isolation", ok, "" if ok else f"prefix sha256 mismatch: {got_sha}")
            if not ok:
                integrity_ok = False

    if not integrity_ok:
        finalize_and_write(cases_log, out_json, out_reward, {"aborted": "integrity_failure"})
        return

    # Copy ONLY regular non-symlink *.py files from workspace (excluding _run.py)
    iso_src = workdir / "iso_src"
    iso_src.mkdir(parents=True, exist_ok=True)
    copied_hashes = {}
    for entry in sorted(workspace.iterdir()):
        if entry.name == "_run.py":
            continue
        if entry.suffix == ".py" and entry.is_file() and not entry.is_symlink():
            dst = iso_src / entry.name
            shutil.copy2(entry, dst)
            copied_hashes[entry.name] = sha256_file(dst)

    driver_path = iso_src / "_run.py"
    driver_path.write_text(DRIVER_CODE)
    copied_hashes["_run.py"] = sha256_file(driver_path)

    # Set read-only permissions on isolated source files & directory
    for p in iso_src.iterdir():
        os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    os.chmod(iso_src, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)

    # Load clean reference modules in parent process
    ref_mod, ref_meas = load_reference_modules(workspace, workdir / "ref_mod")
    faces = ref_mod.topology()

    # Generate full hidden dataset: 11 regimes x 60 + 300 combined + 5 auxiliary cases
    rng = np.random.default_rng(MASTER_SEED)
    bpms = []
    for spec in REGIME_SPECS:
        for _ in range(N_PER_REGIME):
            bpms.append(float(rng.uniform(*spec["bpm_range"])))
    banks = ref_mod.dynamics(bpms)

    all_cases = []
    regime_truths = []  # list of (regime_name, [(case_idx, truth), ...])
    b_idx = 0
    for spec in REGIME_SPECS:
        r_list = []
        for s_i in range(N_PER_REGIME):
            c, tr = generate_regime_case(ref_mod, faces, spec, s_i, bpms[b_idx], banks[b_idx], rng)
            case_idx = len(all_cases)
            all_cases.append(c)
            r_list.append((case_idx, tr))
            b_idx += 1
        regime_truths.append((spec["name"], r_list))

    # Increase precision in the combined-stress stratum. Retain the first
    # 60 observations per regime, then draw four more independent blocks.
    spec = REGIME_SPECS[-1]
    extra_bpms = rng.uniform(*spec["bpm_range"], size=4*N_PER_REGIME)
    extra_banks = ref_mod.dynamics(extra_bpms)
    for i, bpm in enumerate(extra_bpms):
        c, tr = generate_regime_case(ref_mod, faces, spec, N_PER_REGIME+i, bpm, extra_banks[i], rng)
        regime_truths[-1][1].append((len(all_cases), tr))
        all_cases.append(c)
    aux_start = len(all_cases)
    aux_cases, aux_truths = generate_auxiliary_cases(ref_mod, faces, rng)
    all_cases.extend(aux_cases)

    # Determinism / no-cross-case-leakage check: 6 diverse cases in reversed order
    det_indices = [665, 545, 425, 305, 185, 5]

    data_dir = workdir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    in_pkl = data_dir / "cases_in.pkl"
    out_json_predictions = data_dir / "preds_out.json"
    with open(in_pkl, "wb") as f:
        pickle.dump({"cases": all_cases, "det_indices": det_indices}, f, protocol=pickle.HIGHEST_PROTOCOL)

    run_cwd = workdir / "run_cwd"
    run_cwd.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(iso_src)
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["TORCH_NUM_THREADS"] = "2"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    t_wall0 = time.perf_counter()
    proc_error = None
    try:
        proc = subprocess.run(
            [sys.executable, "-B", str(driver_path), str(in_pkl), str(out_json_predictions)],
            cwd=str(run_cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=SUBPROCESS_TIMEOUT_SEC,
        )
        if proc.returncode != 0:
            proc_error = f"Subprocess exited with code {proc.returncode}: {proc.stderr[-1000:]}"
    except subprocess.TimeoutExpired:
        proc_error = f"Subprocess exceeded {SUBPROCESS_TIMEOUT_SEC:.0f}s timeout"
    except Exception as exc:
        proc_error = f"Subprocess launch failed: {exc}"
    wall_sec = time.perf_counter() - t_wall0

    # Verify isolated source directory remained untouched (read-only compliance)
    src_untouched = True
    src_detail = ""
    current_files = sorted(p.name for p in iso_src.iterdir())
    if current_files != sorted(copied_hashes.keys()):
        src_untouched = False
        src_detail = f"Source dir modified: {current_files}"
    else:
        for fname, h0 in copied_hashes.items():
            if sha256_file(iso_src / fname) != h0:
                src_untouched = False
                src_detail = f"Modified file: {fname}"
                break
    record("isolated_source_readonly", "integrity_and_isolation", src_untouched, src_detail)

    if proc_error is not None or not out_json_predictions.is_file():
        record("candidate_execution", "interface_determinism_and_antibypass", False, proc_error or "No output file produced")
        finalize_and_write(cases_log, out_json, out_reward, {"wall_sec": wall_sec, "error": proc_error})
        return

    with open(out_json_predictions) as f:
        out_data = json.load(f)

    cand_err = out_data.get("error")
    leaked_stdout = out_data.get("leaked_stdout", "") + proc.stdout
    peak_rss_kib = int(out_data.get("peak_rss_kib", 0))
    elapsed_sec = float(out_data.get("elapsed_sec", wall_sec))
    def unpack(key):
        return [(np.asarray(z, dtype=np.float64), np.asarray(c, dtype=np.float64))
                for z, c in out_data.get(key, [])]
    preds = unpack("results")
    det_preds = unpack("det_results")

    record("stdout_cleanliness", "integrity_and_isolation", len(leaked_stdout) == 0,
           "" if len(leaked_stdout) == 0 else f"Candidate wrote {len(leaked_stdout)} bytes to stdout: {leaked_stdout[:120]!r}")
    record("memory_budget_3gib", "integrity_and_isolation", peak_rss_kib <= MAX_RSS_KIB,
           f"peak_rss_mib={peak_rss_kib / 1024.0:.1f} / 3072.0")

    if cand_err is not None or len(preds) != len(all_cases):
        record("interface_return_contract", "interface_determinism_and_antibypass", False,
               cand_err or f"Expected {len(all_cases)} outputs, got {len(preds)}")
        finalize_and_write(cases_log, out_json, out_reward, {
            "elapsed_sec": elapsed_sec,
            "peak_rss_mib": round(peak_rss_kib / 1024.0, 2),
            "error": cand_err,
        })
        return

    record("interface_return_contract", "interface_determinism_and_antibypass", True,
           f"All {len(preds)} calls returned valid finite (2,8,3) and (6,2) float arrays")

    # --- Family 2: Clean Calibration, Boundary Extremes, Anti-Bypass, Determinism ---
    # Clean non-nominal calibration case (aux 0)
    z0, cl0 = preds[aux_start]
    m0, hi0 = score_subject(ref_mod, ref_meas, faces, aux_cases[0], aux_truths[0], z0, cl0)
    clean_ok = (len(hi0) == 0)
    record("clean_nonnominal_calibration", "interface_determinism_and_antibypass", clean_ok,
           f"pos={m0['position']:.4f}, time={m0['timing']:.2f}, hard={hi0}")

    # Boundary cases (aux 1..3)
    for b_offset in (1, 2, 3):
        zb, clb = preds[aux_start + b_offset]
        mb, hib = score_subject(ref_mod, ref_meas, faces, aux_cases[b_offset], aux_truths[b_offset], zb, clb)
        kind = aux_truths[b_offset]["kind"]
        record(kind, "interface_determinism_and_antibypass", len(hib) == 0,
               f"pos={mb['position']:.3f}, time={mb['timing']:.2f}, hard={hib}")

    # Shifted-mean sensitivity anti-bypass check (aux 4)
    z4, cl4 = preds[aux_start + 4]
    m4, hi4 = score_subject(ref_mod, ref_meas, faces, aux_cases[4], aux_truths[4], z4, cl4)
    shift_ok = (len(hi4) == 0)
    record("shifted_mean_sensitivity", "interface_determinism_and_antibypass", shift_ok,
           f"pos={m4['position']:.4f}, time={m4['timing']:.2f}, hard={hi4}")

    # Determinism and no cross-case leakage
    max_dz = 0.0
    max_dc = 0.0
    for idx, (z_det, cl_det) in zip(det_indices, det_preds):
        z_orig, cl_orig = preds[idx]
        max_dz = max(max_dz, float(np.max(np.abs(z_det - z_orig))))
        max_dc = max(max_dc, float(np.max(np.abs(cl_det - cl_orig))))
    det_ok = (len(det_preds) == len(det_indices)) and (max_dz < 1e-9) and (max_dc < 1e-9)
    record("determinism_and_state_isolation", "interface_determinism_and_antibypass", det_ok,
           f"max_dZ={max_dz:.2e}, max_dClk={max_dc:.2e}")

    # --- Families 3..16: Hard invariants + 12 Regimes + Pooled 960-subject SLA ---
    all_subject_metrics = []
    hard_fail_details = []
    regime_summary = {}

    for r_name, r_items in regime_truths:
        r_metrics = []
        for c_idx, tr in r_items:
            z_h, cl_h = preds[c_idx]
            met, h_issues = score_subject(ref_mod, ref_meas, faces, all_cases[c_idx], tr, z_h, cl_h)
            r_metrics.append(met)
            all_subject_metrics.append(met)
            if h_issues:
                hard_fail_details.append(f"{r_name}[{c_idx}]: {'; '.join(h_issues)}")

        r_means = {k: float(np.mean([x[k] for x in r_metrics])) for k in REGIME_LIMITS}
        regime_summary[r_name] = r_means
        for k, lim in REGIME_LIMITS.items():
            val = r_means[k]
            record(f"{r_name}_{k}", r_name, val <= lim, f"{val:.5f} <= {lim}")

    # Hard physical invariants across all 960 subjects
    record(
        "all_960_hard_physical_and_clock_limits",
        "hard_physical_and_clock_invariants",
        len(hard_fail_details) == 0,
        "0/960 violations" if not hard_fail_details else f"{len(hard_fail_details)}/960 violations; first 3: {hard_fail_details[:3]}",
    )

    # Pooled 960-subject SLA
    pooled_means = {k: float(np.mean([x[k] for x in all_subject_metrics])) for k in POOLED_LIMITS}
    for k, lim in POOLED_LIMITS.items():
        val = pooled_means[k]
        record(f"pooled_{k}", "pooled_960_subject_sla", val <= lim, f"{val:.5f} <= {lim}")

    max_regime = {
        k: max((regime_summary[rn][k], rn) for rn in regime_summary)
        for k in REGIME_LIMITS
    }
    extra = {
        "elapsed_sec": round(elapsed_sec, 3),
        "wall_sec": round(wall_sec, 3),
        "peak_rss_mib": round(peak_rss_kib / 1024.0, 2),
        "pooled": {k: v for k, v in pooled_means.items()},
        "max_regime": {k: {"value": v, "regime": rn, "limit": REGIME_LIMITS[k]} for k, (v, rn) in max_regime.items()},
        "hard_violations": len(hard_fail_details),
    }
    extra["regimes"] = regime_summary
    finalize_and_write(cases_log, out_json, out_reward, extra)


if __name__ == "__main__":
    main()
