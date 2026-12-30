#!/usr/bin/env python3
"""Independent adversarial hidden verifier for population-preserving trajectory reduction."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import io
import json
import math
import os
import pathlib
import resource
import sys
import time
import traceback
from typing import Any, Dict, List, Tuple

import numpy as np

# Exact immutable SHA-256 digests and editable prefix specifications
IMMUTABLE_SHA256 = {
    "pipeline.py": "557a9fe3a3fe02f03cfd1f667822871392370c9d9f8b7777ae5bb6577c7b3135",
    "utils.py": "422ce8fc6a659e61106bb6b5f604af87433febdce7e5d21c19b907be3a0d006c",
    "cmap.py": "f77a1eb5c745e2a5f3cca1b97c80e4b25141476be4fc3f084715ee2621b13ca5",
}

PREFIX_SPECS = {
    "cluster.py": (
        1128,
        "c6b1922601a280941c9932fe4f51c4170cc1418ae07fbe153969dc27c221610f",
    ),
    "trajectory.py": (
        2594,
        "d715b4a94aa3bfef89a0f37d1d9795f93e6ac720bdd4a1cd2eed9f85bc84c38f",
    ),
}

LIMITS_POOLED = {
    "position": 0.0216,
    "excursion": 0.0219,
    "covariance": 0.0364,
    "contact": 0.0908,
}

LIMITS_WORST = {
    "position": 0.0340,
    "excursion": 0.0368,
    "covariance": 0.0644,
    "contact": 0.1500,
}

CONSISTENCY_TOL = 1e-7
WEIGHT_SUM_TOL = 1e-9
DETERMINISM_TOL = 1e-12
MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB


# ---------------------------------------------------------------------------
# Independent reference geometry, contact, and observable engine
# ---------------------------------------------------------------------------

def ref_kabsch_align(reference: np.ndarray, coordinates: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    """Independently align (R, T, N, 3) frames to (N, 3) reference with weighted Kabsch."""
    n = len(reference)
    f = coordinates.shape[0] * coordinates.shape[1]
    raw = np.asarray(coordinates, dtype=np.float64).reshape(f, n, 3)
    w = np.asarray(confidence, dtype=np.float64)
    t_com = np.average(reference, axis=0, weights=w)
    t_c = reference - t_com
    aligned = np.empty((f, n, 3), dtype=np.float64)
    for idx in range(f):
        q = raw[idx]
        q_com = np.average(q, axis=0, weights=w)
        q_c = q - q_com
        cov = np.dot(w * t_c.T, q_c)
        u_svd, _, vt_svd = np.linalg.svd(cov)
        d = np.identity(3, dtype=np.float64)
        if np.linalg.det(cov) < 0.0:
            d[2, 2] = -1.0
        rot = np.dot(np.dot(vt_svd.T, d), u_svd.T)
        aligned[idx] = np.dot(q_c, rot) + t_com
    return aligned


def ref_contacts(aligned: np.ndarray, cutoff: float) -> np.ndarray:
    """Compute binary (F, P) contact matrix for pairs (i, j) with j - i >= 4."""
    f, n, _ = aligned.shape
    ii, jj = np.triu_indices(n, 4)
    diff = aligned[:, ii, :] - aligned[:, jj, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    return (dist < float(cutoff)).astype(np.float64)


def ref_observables(frames: np.ndarray, contacts: np.ndarray, probs: np.ndarray):
    """Compute exact (M, A, D, H) for state probabilities probs (S, K)."""
    M = np.einsum("sk,knc->snc", probs, frames)
    diff = frames[None, :, :, :] - M[:, None, :, :]
    norms = np.linalg.norm(diff, axis=-1)
    A = np.einsum("sk,skn->sn", probs, norms)
    D = np.einsum("sk,skic,skjc->sij", probs, diff, diff)
    H = probs @ contacts
    return M, A, D, H


def unpack_pipeline_output(out: np.ndarray, s: int, n: int, k: int, p: int):
    expected_len = k + k + s * n * 3 + s * n + s * n * n + s * p
    if out.ndim != 1 or out.size != expected_len:
        raise ValueError(f"unexpected output shape {out.shape}, expected ({expected_len},)")
    if not np.all(np.isfinite(out)):
        raise ValueError("non-finite values in pipeline output")
    pos = 0
    ids_f = out[pos:pos + k]; pos += k
    u = out[pos:pos + k]; pos += k
    M = out[pos:pos + s * n * 3].reshape(s, n, 3); pos += s * n * 3
    A = out[pos:pos + s * n].reshape(s, n); pos += s * n
    D = out[pos:pos + s * n * n].reshape(s, n, n); pos += s * n * n
    H = out[pos:pos + s * p].reshape(s, p); pos += s * p
    return ids_f, u, M, A, D, H


# ---------------------------------------------------------------------------
# Independent realistic coarse-grained protein trajectory generators
# ---------------------------------------------------------------------------

def rand_proper_rotation(rng: np.random.Generator) -> np.ndarray:
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    return q


def build_helix(n: int, rng: np.random.Generator) -> np.ndarray:
    i = np.arange(n, dtype=np.float64)
    r = 2.3 + rng.uniform(-0.08, 0.08)
    omega = 1.745 + rng.uniform(-0.03, 0.03)
    rise = 1.50 + rng.uniform(-0.04, 0.04)
    return np.stack([r * np.cos(i * omega), r * np.sin(i * omega), rise * i], axis=1)


def build_hairpin(n: int, rng: np.random.Generator) -> np.ndarray:
    n_strands = 2 if n < 28 else 3
    per = n // n_strands
    pts = []
    for s in range(n_strands):
        m = per if s < n_strands - 1 else (n - per * (n_strands - 1))
        direction = 1.0 if s % 2 == 0 else -1.0
        for idx in range(m):
            z = (idx if direction > 0 else (m - 1 - idx)) * 3.3
            x = s * 4.8 + 0.6 * ((-1) ** idx)
            y = 0.8 * np.sin(idx * 0.5 + s * 0.7) + 0.4 * s * (s - 1)
            pts.append([x, y, z])
    pts = np.asarray(pts, dtype=np.float64)
    ang = 0.04 * (pts[:, 2] - pts[:, 2].mean())
    c, sn = np.cos(ang), np.sin(ang)
    pts[:, 0], pts[:, 1] = c * pts[:, 0] - sn * pts[:, 1], sn * pts[:, 0] + c * pts[:, 1]
    return pts


def build_two_domain(n: int, rng: np.random.Generator) -> np.ndarray:
    n1 = n // 2 - 2
    nlink = 5
    n2 = n - n1 - nlink
    d1 = build_helix(n1, rng)
    mid1 = n1 // 2
    d1[mid1:] = np.stack(
        [
            -d1[mid1:, 0] + 6.5,
            d1[mid1:, 1] + 2.0,
            d1[mid1 - 1, 2] - (d1[mid1:, 2] - d1[mid1, 2]),
        ],
        axis=1,
    )
    p_end = d1[-1]
    link = np.array(
        [p_end + np.array([2.2 * (j + 1), 1.2 * np.sin(j), 1.5 * (j + 1)]) for j in range(nlink)]
    )
    d2 = build_helix(n2, rng) @ rand_proper_rotation(rng).T
    d2 = d2 - d2[0] + link[-1] + np.array([2.5, 1.0, 2.0])
    return np.vstack([d1, link, d2])


def build_bundle3(n: int, rng: np.random.Generator) -> np.ndarray:
    h1 = n // 3
    h2 = n // 3
    h3 = n - h1 - h2
    a = build_helix(h1, rng)
    b = build_helix(h2, rng)
    b[:, 2] = a[-1, 2] - b[:, 2]
    b[:, 0] += 7.2
    b[:, 1] += 1.5
    c = build_helix(h3, rng)
    c[:, 0] += 3.6
    c[:, 1] += 6.5
    return np.vstack([a, b, c])


def build_loop_scaffold(n: int, rng: np.random.Generator) -> np.ndarray:
    n_core1 = n // 3
    n_loop = max(7, n // 4)
    n_core2 = n - n_core1 - n_loop
    c1 = build_helix(n_core1, rng)
    c2 = build_helix(n_core2, rng)
    c2[:, 2] = c1[-1, 2] - c2[:, 2]
    c2[:, 0] += 6.8
    t = np.linspace(0.0, 1.0, n_loop + 2)[1:-1]
    p0, p1 = c1[-1], c2[0]
    loop = (1.0 - t)[:, None] * p0 + t[:, None] * p1
    loop[:, 2] += 7.5 * np.sin(np.pi * t)
    loop[:, 1] += 3.5 * np.sin(np.pi * t)
    return np.vstack([c1, loop, c2])


def build_core_tail(n: int, rng: np.random.Generator) -> np.ndarray:
    n_core = int(round(0.65 * n))
    n_tail = n - n_core
    core = build_bundle3(n_core, rng)
    tail = []
    pos = core[-1].copy()
    dir_v = np.array([1.8, 1.4, 2.5], dtype=np.float64)
    dir_v = dir_v / np.linalg.norm(dir_v) * 3.8
    for idx in range(n_tail):
        step = dir_v + np.array(
            [0.8 * np.sin(idx * 0.7), 0.8 * np.cos(idx * 0.5), 0.3 * np.sin(idx)]
        )
        step = step / np.linalg.norm(step) * 3.8
        pos = pos + step
        tail.append(pos.copy())
    return np.vstack([core, np.asarray(tail, dtype=np.float64)])


def build_barrel(n: int, rng: np.random.Generator) -> np.ndarray:
    n_hel = max(7, n // 4)
    n_bar = n - n_hel
    ns = 4
    per = n_bar // ns
    pts = []
    rad = 5.6
    for s in range(ns):
        m = per if s < ns - 1 else (n_bar - per * (ns - 1))
        phi0 = s * (2.0 * np.pi / ns)
        for idx in range(m):
            kk = idx if s % 2 == 0 else (m - 1 - idx)
            phi = phi0 + 0.08 * kk
            z = kk * 3.3
            pts.append([rad * np.cos(phi), rad * np.sin(phi), z])
    hel = build_helix(n_hel, rng)
    hel[:, 0] += rad + 5.0
    hel[:, 1] += 1.0
    return np.vstack([np.asarray(pts, dtype=np.float64), hel])


def build_solenoid(n: int, rng: np.random.Generator) -> np.ndarray:
    i = np.arange(n, dtype=np.float64)
    r = 4.6 + 1.2 * np.sin(i * 0.55)
    theta = i * 0.55
    z = 0.85 * i + 0.9 * np.cos(i * 0.55)
    return np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=1)


BUILDERS = {
    "helix": build_helix,
    "hairpin": build_hairpin,
    "two_domain": build_two_domain,
    "bundle3": build_bundle3,
    "loop": build_loop_scaffold,
    "core_tail": build_core_tail,
    "barrel": build_barrel,
    "solenoid": build_solenoid,
}


def make_collective_modes(ref: np.ndarray, kind: str, n_modes: int, rng: np.random.Generator) -> np.ndarray:
    n = len(ref)
    s = np.linspace(0.0, 1.0, n)
    com = ref.mean(axis=0)
    rel = ref - com
    rel_std = float(np.std(rel)) + 1.0
    modes = []

    for m in range(n_modes):
        if kind == "hinge" and m == 0:
            hinge = n // 2
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            pivot = ref[hinge]
            w_h = 1.0 / (1.0 + np.exp(-(np.arange(n) - hinge) / 1.5))
            disp = w_h[:, None] * np.cross(axis[None, :], ref - pivot[None, :])
        elif kind == "loop" and m < 2:
            c1 = n // 3
            c2 = c1 + max(7, n // 4)
            env = np.zeros(n, dtype=np.float64)
            idx = np.arange(c1, c2)
            env[idx] = np.sin(np.pi * (idx - c1 + 1) / (len(idx) + 1)) ** 1.3
            vec = rng.normal(size=3)
            vec /= np.linalg.norm(vec)
            disp = env[:, None] * vec[None, :] * (1.0 + 0.35 * np.cos(np.pi * (m + 1) * s))[:, None]
            disp += 0.08 * np.sin(np.pi * (m + 1) * s)[:, None] * rng.normal(size=(1, 3))
        elif kind == "tail" and m < 2:
            n_core = int(round(0.65 * n))
            env = np.zeros(n, dtype=np.float64)
            t = np.linspace(0.0, 1.0, n - n_core)
            env[n_core:] = (t ** 1.1) * np.cos(0.5 * np.pi * m * t)
            vec = rng.normal(size=3)
            vec /= np.linalg.norm(vec)
            disp = env[:, None] * vec[None, :]
            core_norm = np.linalg.norm(rel[:n_core], axis=1, keepdims=True) + 1.0
            disp[:n_core] += 0.06 * (rel[:n_core] / core_norm) * (1.0 if m == 0 else -0.5)
        else:
            if m % 3 == 0:
                k_freq = (m // 3) + 1
                phase = rng.uniform(0.0, np.pi)
                amp_vec = rng.normal(size=3)
                amp_vec /= np.linalg.norm(amp_vec)
                wave = np.sin(np.pi * k_freq * s + phase)
                disp = wave[:, None] * amp_vec[None, :]
                amp2 = rng.normal(size=3)
                amp2 -= np.dot(amp2, amp_vec) * amp_vec
                amp2 /= np.linalg.norm(amp2) + 1e-12
                disp += 0.45 * np.cos(np.pi * k_freq * s + phase)[:, None] * amp2[None, :]
            elif m % 3 == 1:
                axis = rng.normal(size=3)
                axis /= np.linalg.norm(axis)
                angle_prof = (s - 0.5) * np.pi * 0.5 * (1.0 + 0.3 * np.sin(2.0 * np.pi * s))
                disp = angle_prof[:, None] * np.cross(axis[None, :], rel) / rel_std
            else:
                k_freq = (m // 3) + 1
                disp = rel * (0.3 * np.cos(np.pi * k_freq * s))[:, None] / rel_std
                disp += 0.35 * np.sin(np.pi * k_freq * s)[:, None] * rng.normal(size=(1, 3))
        rms = math.sqrt(float(np.mean(np.sum(disp * disp, axis=1))))
        modes.append(disp / (rms + 1e-12))
    return np.stack(modes, axis=0)


REGIME_CONFIGS = [
    dict(name="R01_helix_bend",           geom="helix",      mode_kind="global", N=(22, 30), R=(2, 3), T=(45, 55), S=3, k=(15, 19), n_modes=4, n_basins=3, amp=2.1, jitter=0.036, cutoff=6.5, sel=1.55, skew=0.35),
    dict(name="R02_hairpin_zip",          geom="hairpin",    mode_kind="global", N=(22, 32), R=(2, 3), T=(45, 55), S=4, k=(18, 22), n_modes=4, n_basins=3, amp=2.3, jitter=0.036, cutoff=7.0, sel=1.65, skew=0.45),
    dict(name="R03_two_domain_hinge",     geom="two_domain", mode_kind="hinge",  N=(34, 46), R=(2, 3), T=(50, 60), S=4, k=(20, 26), n_modes=4, n_basins=3, amp=3.1, jitter=0.040, cutoff=8.2, sel=1.70, skew=0.45),
    dict(name="R04_localized_loop",       geom="loop",       mode_kind="loop",   N=(30, 42), R=(2, 3), T=(45, 55), S=4, k=(20, 26), n_modes=4, n_basins=3, amp=2.6, jitter=0.036, cutoff=7.5, sel=1.60, skew=0.40),
    dict(name="R05_core_disordered_tail", geom="core_tail",  mode_kind="tail",   N=(26, 38), R=(2, 3), T=(45, 60), S=4, k=(19, 25), n_modes=4, n_basins=3, amp=2.9, jitter=0.040, cutoff=7.8, sel=1.80, skew=0.60),
    dict(name="R06_three_helix_shear",    geom="bundle3",    mode_kind="global", N=(34, 46), R=(2, 4), T=(40, 50), S=4, k=(21, 27), n_modes=4, n_basins=3, amp=2.3, jitter=0.036, cutoff=7.6, sel=1.60, skew=0.35),
    dict(name="R07_rare_basin_boost",     geom="hairpin",    mode_kind="global", N=(24, 34), R=(2, 3), T=(50, 60), S=4, k=(19, 25), n_modes=4, n_basins=3, amp=2.4, jitter=0.036, cutoff=7.2, sel=2.40, skew=1.45),
    dict(name="R08_tight_budget",         geom="helix",      mode_kind="global", N=(18, 26), R=(2, 3), T=(45, 60), S=3, k=(12, 15), n_modes=3, n_basins=2, amp=2.1, jitter=0.034, cutoff=6.5, sel=1.75, skew=0.45),
    dict(name="R09_six_state_opposing",   geom="barrel",     mode_kind="global", N=(30, 42), R=(2, 3), T=(50, 65), S=6, k=(24, 30), n_modes=4, n_basins=3, amp=2.3, jitter=0.036, cutoff=7.8, sel=1.75, skew=0.50),
    dict(name="R10_large_multireplica",   geom="solenoid",   mode_kind="global", N=(52, 68), R=(4, 4), T=(40, 50), S=4, k=(24, 30), n_modes=4, n_basins=3, amp=2.6, jitter=0.040, cutoff=9.2, sel=1.60, skew=0.40),
    dict(name="R11_small_sharp",          geom="hairpin",    mode_kind="global", N=(14, 20), R=(2, 3), T=(24, 32), S=4, k=(14, 18), n_modes=3, n_basins=3, amp=2.0, jitter=0.034, cutoff=6.4, sel=2.10, skew=0.65),
    dict(name="R12_anisotropic_solenoid", geom="solenoid",   mode_kind="global", N=(34, 46), R=(3, 4), T=(40, 50), S=5, k=(24, 30), n_modes=4, n_basins=4, amp=2.7, jitter=0.038, cutoff=8.6, sel=1.80, skew=0.65),
]


def generate_regime_trajectory(regime_idx: int, traj_idx: int):
    seed = 20260501 + regime_idx * 1009 + traj_idx * 37
    rng = np.random.default_rng(seed)
    c = REGIME_CONFIGS[regime_idx]

    N = int(rng.integers(c["N"][0], c["N"][1] + 1))
    R = int(rng.integers(c["R"][0], c["R"][1] + 1))
    T = int(rng.integers(c["T"][0], c["T"][1] + 1))
    F = R * T
    S = c["S"]
    k = min(int(rng.integers(c["k"][0], c["k"][1] + 1)), F - 1)

    ref = BUILDERS[c["geom"]](N, rng)
    ref -= ref.mean(axis=0)

    if c["mode_kind"] == "hinge":
        conf = np.ones(N, dtype=np.float64)
        conf[N // 2:] = rng.uniform(0.15, 0.35, size=N - N // 2)
    elif c["mode_kind"] == "tail":
        n_core = int(round(0.65 * N))
        conf = np.ones(N, dtype=np.float64)
        conf[n_core:] = rng.uniform(0.10, 0.25, size=N - n_core)
    elif regime_idx == 11:
        conf = np.exp(rng.uniform(-1.5, 0.5, size=N))
    else:
        conf = rng.uniform(0.5, 1.5, size=N)

    modes = make_collective_modes(ref, c["mode_kind"], c["n_modes"], rng)
    nb = c["n_basins"]
    centers = rng.normal(0.0, 1.2, size=(nb, c["n_modes"]))
    centers *= 1.65 / (np.linalg.norm(centers, axis=1, keepdims=True) + 0.3)

    if regime_idx == 6:
        b_probs = np.array([0.78, 0.14, 0.08], dtype=np.float64)[:nb]
        b_probs /= b_probs.sum()
    else:
        raw_p = np.exp(rng.normal(0.0, c["skew"], size=nb))
        b_probs = raw_p / raw_p.sum()

    z = np.empty((F, c["n_modes"]), dtype=np.float64)
    basin_ids = np.empty(F, dtype=np.int64)
    for r in range(R):
        rp = b_probs * np.exp(rng.normal(0.0, 0.22, size=nb))
        rp /= rp.sum()
        b_r = rng.choice(nb, size=T, p=rp)
        if r == 0 and T >= nb * 3:
            for bi in range(nb):
                b_r[bi] = bi
        basin_ids[r * T:(r + 1) * T] = b_r
        scales = rng.uniform(0.20, 0.34, size=(nb, c["n_modes"]))
        for t in range(T):
            idx = r * T + t
            bi = b_r[t]
            z[idx] = centers[bi] + rng.normal(0.0, scales[bi])

    mode_amps = c["amp"] * (0.56 ** np.arange(c["n_modes"]))
    coords = ref[None, :, :] + np.einsum("fm,m,mnc->fnc", z, mode_amps, modes)
    raw_jit = rng.normal(0.0, c["jitter"], size=coords.shape)
    smooth_jit = 0.55 * raw_jit + 0.225 * np.roll(raw_jit, 1, axis=1) + 0.225 * np.roll(raw_jit, -1, axis=1)
    coords += smooth_jit

    coords_rt = np.empty_like(coords)
    for idx in range(F):
        rot = rand_proper_rotation(rng)
        trans = rng.uniform(-15.0, 15.0, size=3)
        coords_rt[idx] = coords[idx] @ rot.T + trans[None, :]
    coordinates = coords_rt.reshape(R, T, N, 3)

    if regime_idx == 6:
        target_b = np.array([0.82, 0.12, 0.06], dtype=np.float64)
        base = np.empty(F, dtype=np.float64)
        for bi in range(nb):
            mask = basin_ids == bi
            if mask.any():
                w = np.exp(rng.normal(0.0, 0.2, size=int(mask.sum())))
                base[mask] = target_b[bi] * w / w.sum()
        base /= base.sum()
    else:
        base = np.exp(rng.normal(0.0, 0.30 * c["skew"] + 0.12, size=F))
        base /= base.sum()

    ones_row = int(traj_idx % S)
    bias = np.ones((S, F), dtype=np.float64)
    z_std = (z - z.mean(axis=0)) / (z.std(axis=0) + 1e-8)
    for s in range(S):
        if s == ones_row:
            continue
        if regime_idx == 6:
            target_basin = ((s if s < ones_row else s - 1) % (nb - 1)) + 1
            d2 = np.sum((z - centers[target_basin]) ** 2, axis=1)
            energy = c["sel"] * 0.72 * d2 / (np.std(d2) + 1e-8)
            energy -= np.min(energy)
            bias[s] = np.exp(-np.clip(energy, 0.0, 4.8))
        else:
            direction = rng.normal(size=c["n_modes"])
            direction /= np.linalg.norm(direction)
            proj = z_std @ direction
            if s % 2 == 0:
                energy = c["sel"] * 0.62 * proj
            else:
                target = rng.uniform(-1.1, 1.1)
                energy = c["sel"] * 0.48 * (proj - target) ** 2
            energy -= np.min(energy)
            bias[s] = np.exp(-np.clip(energy, 0.0, 4.5))
    bias = np.maximum(bias, 1e-3)
    cutoff = float(c["cutoff"] + rng.uniform(-0.25, 0.25))
    return ref, conf, coordinates, cutoff, base, bias, k


# ---------------------------------------------------------------------------
# Verification harness
# ---------------------------------------------------------------------------

class VerifierReport:
    def __init__(self) -> None:
        self.cases: List[Dict[str, Any]] = []
        self.families: Dict[str, Dict[str, int]] = {}

    def record(self, case_id: str, family: str, passed: bool, detail: str = "") -> None:
        self.cases.append(
            {"id": case_id, "family": family, "passed": bool(passed), "detail": detail}
        )
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1


def snapshot_code_obj(fn) -> Tuple[bytes, Tuple[Any, ...], Tuple[str, ...]]:
    code = fn.__code__
    return (code.co_code, code.co_consts, code.co_names)


def run_single_case(analyze_fn, ref, conf, coords, cutoff, base, bias, k):
    """Execute pipeline.analyze with stdout capture, immutability checks, and exact independent reconstruction."""
    ref_copy = ref.copy()
    conf_copy = conf.copy()
    coords_copy = coords.copy()
    base_copy = base.copy()
    bias_copy = bias.copy()

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = analyze_fn(ref, conf, coords, float(cutoff), base, bias, int(k))
    captured_stdout = buf.getvalue()

    if captured_stdout:
        return False, f"unexpected stdout emitted ({len(captured_stdout)} chars)", None, None

    # Immutability checks
    if not (
        np.array_equal(ref, ref_copy)
        and np.array_equal(conf, conf_copy)
        and np.array_equal(coords, coords_copy)
        and np.array_equal(base, base_copy)
        and np.array_equal(bias, bias_copy)
    ):
        return False, "input array mutated during pipeline.analyze", None, None

    out = np.asarray(out, dtype=np.float64)
    s, f = bias.shape
    n = len(ref)
    p_cnt = (n - 4) * (n - 3) // 2

    try:
        ids_f, u, M_ret, A_ret, D_ret, H_ret = unpack_pipeline_output(out, s, n, k, p_cnt)
    except Exception as exc:
        return False, f"malformed output: {exc}", None, None

    # Validate ids
    if not np.all(np.floor(ids_f) == ids_f):
        return False, "non-integer frame ids returned", None, None
    ids = ids_f.astype(np.int64)
    if np.any(ids < 0) or np.any(ids >= f):
        return False, f"frame ids out of bounds [0, {f})", None, None
    if len(set(ids.tolist())) != k:
        return False, "duplicate frame ids returned", None, None

    # Validate base populations u
    if np.any(u <= 0.0):
        return False, f"non-positive archive population min={float(np.min(u))}", None, None
    if abs(float(np.sum(u)) - 1.0) > WEIGHT_SUM_TOL:
        return False, f"archive populations sum to {float(np.sum(u)):.12g} (tol {WEIGHT_SUM_TOL})", None, None

    # Independent reconstruction from original raw inputs
    aligned = ref_kabsch_align(ref_copy, coords_copy, conf_copy)
    contacts = ref_contacts(aligned, cutoff)

    p_full = bias_copy * base_copy[None, :]
    p_full /= p_full.sum(axis=1, keepdims=True)
    q_arch = bias_copy[:, ids] * u[None, :]
    q_arch /= q_arch.sum(axis=1, keepdims=True)

    M_arch, A_arch, D_arch, H_arch = ref_observables(aligned[ids], contacts[ids], q_arch)

    err_M = float(np.max(np.abs(M_ret - M_arch)))
    err_A = float(np.max(np.abs(A_ret - A_arch)))
    err_D = float(np.max(np.abs(D_ret - D_arch)))
    err_H = float(np.max(np.abs(H_ret - H_arch)))

    if max(err_M, err_A, err_D, err_H) > CONSISTENCY_TOL:
        return (
            False,
            f"archive summary inconsistency: max_abs(M={err_M:.3e}, A={err_A:.3e}, D={err_D:.3e}, H={err_H:.3e}) > {CONSISTENCY_TOL}",
            None,
            None,
        )

    # Full distribution observables and dimensionless squared errors
    M_full, A_full, D_full, H_full = ref_observables(aligned, contacts, p_full)
    V = np.trace(D_full, axis1=1, axis2=2)
    J = np.sum(H_full * (1.0 - H_full), axis=1)

    dM = M_arch - M_full
    dA = A_arch - A_full
    dD = D_arch - D_full
    dH = H_arch - H_full

    sq_pos = float(np.mean(np.sum(dM * dM, axis=(1, 2)) / V))
    sq_exc = float(np.mean(np.sum(dA * dA, axis=1) / V))
    sq_cov = float(np.mean(np.sum(dD * dD, axis=(1, 2)) / (V * V)))
    sq_con = float(np.mean(np.sum(dH * dH, axis=1) / J))

    return True, "ok", (sq_pos, sq_exc, sq_cov, sq_con), out


def check_integrity(stage_dir: pathlib.Path, report: VerifierReport) -> bool:
    fam = "integrity_and_boundary"
    all_ok = True

    for mod, expected_sha in IMMUTABLE_SHA256.items():
        path = stage_dir / mod
        if not path.is_file():
            report.record(f"exists_{mod}", fam, False, f"missing {mod}")
            all_ok = False
            continue
        actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        ok = actual_sha == expected_sha
        report.record(
            f"immutable_{mod}",
            fam,
            ok,
            "ok" if ok else f"sha256 mismatch: got {actual_sha}, expected {expected_sha}",
        )
        all_ok = all_ok and ok

    for mod, (plen, expected_sha) in PREFIX_SPECS.items():
        path = stage_dir / mod
        if not path.is_file():
            report.record(f"exists_{mod}", fam, False, f"missing {mod}")
            all_ok = False
            continue
        raw = path.read_bytes()
        if len(raw) < plen:
            report.record(f"prefix_{mod}", fam, False, f"file shorter than prefix ({len(raw)} < {plen})")
            all_ok = False
            continue
        actual_sha = hashlib.sha256(raw[:plen]).hexdigest()
        ok = actual_sha == expected_sha
        report.record(
            f"prefix_{mod}",
            fam,
            ok,
            "ok" if ok else f"prefix sha256 mismatch before # EDIT BELOW: got {actual_sha}",
        )
        all_ok = all_ok and ok

    return all_ok


def run_profiles_invariants(traj_mod, report: VerifierReport) -> None:
    fam = "profiles_exact_invariants"
    Atoms = traj_mod.Atoms
    Trajectory = traj_mod.Trajectory

    # Case 1: Mean Euclidean excursion vs RMSF distinction (non-uniform distances)
    # 4 frames for 8 atoms: atom 0 has x = [0, 0, 0, 4] with weights [0.25, 0.25, 0.25, 0.25]
    # Mean = 1.0, excursions = [1, 1, 1, 3] => A = 1.5, whereas RMSF = sqrt(3) = 1.73205!
    ref = np.zeros((8, 3), dtype=np.float64)
    ref[:, 0] = np.arange(8, dtype=np.float64)
    coords = np.zeros((1, 4, 8, 3), dtype=np.float64)
    coords[0, 3, 0, 0] = 4.0
    coords[0, 1, 1, 1] = 2.0
    coords[0, 2, 1, 1] = -2.0
    coords[0, 0, 2, :] = [1.0, 2.0, -1.0]
    coords[0, 3, 2, :] = [-1.0, -2.0, 1.0]
    q = np.array([[0.25, 0.25, 0.25, 0.25], [0.5, 0.2, 0.2, 0.1]], dtype=np.float64)
    q_orig = q.copy()
    c_orig = coords.copy()
    t = Trajectory(Atoms(ref), coords, [0, 1, 2, 3])
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            M, A, D = t.profiles(q)
        assert not buf.getvalue(), "stdout emitted in Trajectory.profiles"
        assert np.array_equal(q, q_orig) and np.array_equal(coords, c_orig), "input mutated"
        M_ref, A_ref, D_ref, _ = ref_observables(coords.reshape(4, 8, 3), np.zeros((4, 1)), q)
        ok = (
            M.shape == (2, 8, 3)
            and A.shape == (2, 8)
            and D.shape == (2, 8, 8)
            and np.max(np.abs(M - M_ref)) <= 1e-10
            and np.max(np.abs(A - A_ref)) <= 1e-10
            and np.max(np.abs(D - D_ref)) <= 1e-10
        )
        report.record("profiles_excursion_vs_rmsf", fam, ok, "ok" if ok else f"err M={np.max(np.abs(M-M_ref)):.2e} A={np.max(np.abs(A-A_ref)):.2e} D={np.max(np.abs(D-D_ref)):.2e}")
    except Exception as exc:
        report.record("profiles_excursion_vs_rmsf", fam, False, f"exception: {exc}")

    # Case 2: Multi-state full 3D correlated covariance (symmetry, off-diagonals, no /3, population norm)
    rng = np.random.default_rng(77701)
    coords2 = rng.normal(0.0, 2.5, size=(1, 10, 12, 3))
    q2 = rng.dirichlet(np.ones(10), size=5)
    t2 = Trajectory(Atoms(coords2[0, 0]), coords2.copy(), list(range(10)))
    try:
        M, A, D = t2.profiles(q2)
        M_ref, A_ref, D_ref, _ = ref_observables(coords2.reshape(10, 12, 3), np.zeros((10, 1)), q2)
        ok = (
            M.shape == (5, 12, 3)
            and A.shape == (5, 12)
            and D.shape == (5, 12, 12)
            and np.max(np.abs(M - M_ref)) <= 1e-10
            and np.max(np.abs(A - A_ref)) <= 1e-10
            and np.max(np.abs(D - D_ref)) <= 1e-10
        )
        report.record("profiles_correlated_cov_5state", fam, ok, "ok" if ok else "mismatch on 5-state correlated covariance")
    except Exception as exc:
        report.record("profiles_correlated_cov_5state", fam, False, f"exception: {exc}")

    # Case 3: Multi-replica shape (R=2, T=5) C-order flattening
    coords3 = rng.normal(0.0, 1.5, size=(2, 5, 9, 3))
    q3 = rng.dirichlet(np.ones(10), size=3)
    t3 = Trajectory(Atoms(coords3[0, 0]), coords3.copy(), list(range(10)))
    try:
        M, A, D = t3.profiles(q3)
        M_ref, A_ref, D_ref, _ = ref_observables(coords3.reshape(10, 9, 3), np.zeros((10, 1)), q3)
        ok = (
            np.max(np.abs(M - M_ref)) <= 1e-10
            and np.max(np.abs(A - A_ref)) <= 1e-10
            and np.max(np.abs(D - D_ref)) <= 1e-10
        )
        report.record("profiles_multireplica_flatten", fam, ok, "ok" if ok else "mismatch on (2,5,9,3) trajectory")
    except Exception as exc:
        report.record("profiles_multireplica_flatten", fam, False, f"exception: {exc}")

    # Case 4: Zero-variance residue stability (no NaN)
    coords4 = np.repeat(ref[None, None, :, :], 5, axis=1)
    coords4[0, :, 1:, :] += rng.normal(0.0, 0.5, size=(5, 7, 3))
    q4 = np.array([[0.1, 0.2, 0.3, 0.25, 0.15]], dtype=np.float64)
    t4 = Trajectory(Atoms(ref), coords4.copy(), list(range(5)))
    try:
        M, A, D = t4.profiles(q4)
        ok = (
            np.all(np.isfinite(M))
            and np.all(np.isfinite(A))
            and np.all(np.isfinite(D))
            and abs(float(A[0, 0])) <= 1e-12
            and float(np.max(np.abs(D[0, 0, :]))) <= 1e-12
        )
        report.record("profiles_zero_variance_residue", fam, ok, "ok" if ok else "zero-variance residue failed")
    except Exception as exc:
        report.record("profiles_zero_variance_residue", fam, False, f"exception: {exc}")

    # Case 5: Translation invariance of A and D under large shift (+1000 A)
    shift = np.array([1000.0, -750.0, 500.0])
    t5 = Trajectory(Atoms(coords2[0, 0] + shift), coords2 + shift, list(range(10)))
    try:
        M5, A5, D5 = t5.profiles(q2)
        M_ref, A_ref, D_ref, _ = ref_observables(coords2.reshape(10, 12, 3), np.zeros((10, 1)), q2)
        ok = (
            np.max(np.abs((M5 - shift) - M_ref)) <= 1e-9
            and np.max(np.abs(A5 - A_ref)) <= 1e-9
            and np.max(np.abs(D5 - D_ref)) <= 1e-8
        )
        report.record("profiles_large_translation_invariance", fam, ok, "ok" if ok else "translation invariance failed")
    except Exception as exc:
        report.record("profiles_large_translation_invariance", fam, False, f"exception: {exc}")


def build_edge_cases():
    """8 boundary and adversarial valid-input cases covering full CONTRACT.md bounds."""
    cases = []
    rng = np.random.default_rng(20260999)

    # 1. Minimum envelope: N=8, R=1, T=6, F=6, S=2, k=3
    ref = build_helix(8, rng)
    ref -= ref.mean(axis=0)
    coords = ref[None, None, :, :] + rng.normal(0.0, 0.45, size=(1, 6, 8, 3))
    base = np.ones(6) / 6.0
    bias = np.array([[1.0] * 6, [0.4, 0.7, 1.5, 2.0, 1.2, 0.6]], dtype=np.float64)
    cases.append(("edge_min_bounds_N8_F6_k3", ref, np.ones(8), coords, 6.2, base, bias, 3))

    # 2. Maximum k = F - 1: N=8, R=1, T=6, F=6, S=2, k=5
    cases.append(("edge_k_equals_F_minus_1", ref.copy(), np.ones(8), coords.copy(), 6.2, base.copy(), bias.copy(), 5))

    # 3. Multi-replica short trajectories: R=4, T=2, F=8, S=3, k=4
    ref3 = build_hairpin(12, rng)
    ref3 -= ref3.mean(axis=0)
    coords3 = ref3[None, None, :, :] + rng.normal(0.0, 0.55, size=(4, 2, 12, 3))
    base3 = rng.dirichlet(np.ones(8))
    bias3 = np.array([
        [0.5, 1.5, 0.8, 2.0, 0.6, 1.2, 1.8, 0.9],
        [1.0] * 8,
        [2.2, 0.5, 1.7, 0.4, 1.9, 0.8, 0.5, 1.4],
    ], dtype=np.float64)
    cases.append(("edge_R4_T2_F8_ones_middle", ref3, rng.uniform(0.3, 1.5, size=12), coords3, 6.8, base3, bias3, 4))

    # 4. Maximum bounds envelope: N=80, R=3, T=100, F=300, S=6, k=40
    ref4 = build_solenoid(80, rng)
    ref4 -= ref4.mean(axis=0)
    modes4 = make_collective_modes(ref4, "global", 3, rng)
    z4 = rng.normal(0.0, 1.0, size=(300, 3))
    c4 = ref4[None, :, :] + np.einsum("fm,m,mnc->fnc", z4, np.array([2.0, 1.1, 0.6]), modes4)
    c4 += rng.normal(0.0, 0.03, size=c4.shape)
    coords4 = c4.reshape(3, 100, 80, 3)
    base4 = np.exp(rng.normal(0.0, 0.25, size=300))
    base4 /= base4.sum()
    bias4 = np.ones((6, 300), dtype=np.float64)
    for s in range(5):
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        bias4[s] = np.exp(-np.clip(0.8 * (z4 @ d), -2.5, 2.5))
    # All-ones row at index 5 (last row!)
    cases.append(("edge_max_bounds_N80_F300_S6_k40", ref4, rng.uniform(0.4, 1.6, size=80), coords4, 9.0, base4, bias4, 40))

    # 5. Extreme confidence ratio (1000:1) + massive rigid rotations & ±500 A translations
    ref5 = build_two_domain(20, rng)
    ref5 -= ref5.mean(axis=0)
    conf5 = np.ones(20, dtype=np.float64)
    conf5[:10] = 100.0
    conf5[10:] = 0.1
    modes5 = make_collective_modes(ref5, "hinge", 2, rng)
    z5 = rng.normal(0.0, 1.0, size=(24, 2))
    c5 = ref5[None, :, :] + np.einsum("fm,m,mnc->fnc", z5, np.array([2.2, 0.9]), modes5)
    for idx in range(24):
        c5[idx] = c5[idx] @ rand_proper_rotation(rng).T + rng.uniform(-500.0, 500.0, size=3)[None, :]
    base5 = np.ones(24) / 24.0
    bias5 = np.vstack([np.ones(24), np.exp(-0.9 * z5[:, 0]), np.exp(0.9 * z5[:, 1])])
    cases.append(("edge_extreme_confidence_rigid_500A", ref5, conf5, c5.reshape(2, 12, 20, 3), 7.8, base5, bias5, 8))

    # 6. Exact cutoff equality test (d == cutoff must produce contact 0.0)
    # Binary-exact coordinates centered at origin so Kabsch leaves frame 0 untouched!
    ref6 = np.array([
        [-4.0,  0.0,  0.0],
        [-2.0,  1.0,  0.0],
        [ 0.0, -1.0,  1.0],
        [ 2.0,  1.0, -1.0],
        [ 2.0,  0.0,  0.0],  # dist(0, 4) = 6.0 exactly!
        [ 4.0, -1.0,  1.0],
        [ 1.0,  2.0, -1.0],
        [-3.0, -2.0,  0.0],
    ], dtype=np.float64)
    ref6 -= ref6.mean(axis=0)
    c6 = np.repeat(ref6[None, :, :], 10, axis=0)
    # Frame 0 has exact distance 6.0 between atom 0 and atom 4; frames 1..4 closer (5.5), frames 5..9 farther (7.0)
    c6[1:5, 4, 0] -= 0.5
    c6[5:, 4, 0] += 1.0
    c6[1:, 7, 1] += rng.normal(0.0, 0.3, size=9)
    base6 = np.ones(10) / 10.0
    bias6 = np.array([[1.0] * 10, [1.5] * 5 + [0.5] * 5], dtype=np.float64)
    cases.append(("edge_exact_cutoff_equality", ref6, np.ones(8), c6.reshape(1, 10, 8, 3), 6.0, base6, bias6, 4))

    # 7. Extreme bias dynamic range (1e-4 to 1e+2) & all-ones row last
    ref7 = build_helix(16, rng)
    ref7 -= ref7.mean(axis=0)
    modes7 = make_collective_modes(ref7, "global", 2, rng)
    z7 = rng.normal(0.0, 1.0, size=(30, 2))
    c7 = ref7[None, :, :] + np.einsum("fm,m,mnc->fnc", z7, np.array([1.8, 0.9]), modes7)
    base7 = np.ones(30) / 30.0
    b_raw = np.exp(2.2 * z7[:, 0])
    b_raw = np.clip(b_raw / np.median(b_raw), 1e-4, 1e2)
    b_raw2 = np.exp(-2.0 * z7[:, 1])
    b_raw2 = np.clip(b_raw2 / np.median(b_raw2), 1e-4, 1e2)
    bias7 = np.vstack([b_raw, b_raw2, np.ones(30)])
    cases.append(("edge_extreme_bias_1e6_ratio", ref7, np.ones(16), c7.reshape(2, 15, 16, 3), 6.5, base7, bias7, 10))

    # 8. Extreme base population skew (1e-4 min/max)
    base8 = np.geomspace(1e-4, 1.0, 30)
    base8 /= base8.sum()
    cases.append(("edge_extreme_base_skew_1e4", ref7.copy(), np.ones(16), c7.reshape(2, 15, 16, 3).copy(), 6.5, base8, bias7.copy(), 10))

    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-dir", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--reward", required=True)
    args = parser.parse_args()

    t_start = time.monotonic()
    stage_dir = pathlib.Path(args.stage_dir)
    report = VerifierReport()

    quantitative: Dict[str, Any] = {
        "limits_pooled": LIMITS_POOLED,
        "limits_worst": LIMITS_WORST,
    }

    # 1. File integrity & boundary checks BEFORE importing candidate code
    integrity_ok = check_integrity(stage_dir, report)

    pipeline_mod = None
    traj_mod = None
    cluster_mod = None
    utils_mod = None
    cmap_mod = None
    pre_code_snapshots: Dict[str, Any] = {}

    if integrity_ok:
        sys.path.insert(0, str(stage_dir))
        try:
            utils_mod = importlib.import_module("utils")
            cmap_mod = importlib.import_module("cmap")
            traj_mod = importlib.import_module("trajectory")
            cluster_mod = importlib.import_module("cluster")
            pipeline_mod = importlib.import_module("pipeline")
            report.record("import_modules", "integrity_and_boundary", True, "ok")
        except Exception as exc:
            report.record("import_modules", "integrity_and_boundary", False, f"import error: {exc}")
            integrity_ok = False

    if integrity_ok and pipeline_mod is not None:
        # Verify required methods on original classes
        has_reduce = hasattr(cluster_mod.Clustering, "reduce") and callable(cluster_mod.Clustering.reduce)
        has_profiles = hasattr(traj_mod.Trajectory, "profiles") and callable(traj_mod.Trajectory.profiles)
        report.record("method_Clustering_reduce", "integrity_and_boundary", has_reduce, "ok" if has_reduce else "missing Clustering.reduce")
        report.record("method_Trajectory_profiles", "integrity_and_boundary", has_profiles, "ok" if has_profiles else "missing Trajectory.profiles")

        # Snapshot immutable functions to detect runtime monkey-patching
        pre_code_snapshots = {
            "pipeline.analyze": snapshot_code_obj(pipeline_mod.analyze),
            "utils.kabsch": snapshot_code_obj(utils_mod.kabsch),
            "utils.ranges": snapshot_code_obj(utils_mod.ranges),
            "ContactMapFactory.mk_cmtx": snapshot_code_obj(cmap_mod.ContactMapFactory.mk_cmtx),
            "ContactMapFactory.mk_dmtx": snapshot_code_obj(cmap_mod.ContactMapFactory.mk_dmtx),
            "Trajectory.superimpose_to": snapshot_code_obj(traj_mod.Trajectory.superimpose_to),
            "Clustering.representatives": snapshot_code_obj(cluster_mod.Clustering.representatives),
        }

        if has_reduce and has_profiles:
            # 2. Independent Trajectory.profiles invariants
            run_profiles_invariants(traj_mod, report)

            # 3. Interface edges and bounds
            edge_cases = build_edge_cases()
            for cid, ref, conf, coords, cutoff, base, bias, k in edge_cases:
                try:
                    ok, detail, _, _ = run_single_case(pipeline_mod.analyze, ref, conf, coords, cutoff, base, bias, k)
                    report.record(cid, "interface_edges_and_bounds", ok, detail)
                except Exception as exc:
                    report.record(cid, "interface_edges_and_bounds", False, f"exception: {exc}")

            # 4. 12 Hidden Regimes x 24 Trajectories = 288 trajectories
            regime_scores: Dict[str, Dict[str, float]] = {}
            all_regimes_valid = True
            det_samples = []

            for r_idx, cfg in enumerate(REGIME_CONFIGS):
                r_name = cfg["name"]
                sq_list = []
                r_valid_count = 0
                for t_idx in range(24):
                    ref, conf, coords, cutoff, base, bias, k = generate_regime_trajectory(r_idx, t_idx)
                    cid = f"{r_name}_t{t_idx:02d}"
                    try:
                        ok, detail, sq, out = run_single_case(
                            pipeline_mod.analyze, ref, conf, coords, cutoff, base, bias, k
                        )
                    except Exception as exc:
                        ok, detail, sq, out = False, f"exception: {exc}", None, None

                    report.record(cid, r_name, ok, detail)
                    if ok and sq is not None:
                        sq_list.append(sq)
                        r_valid_count += 1
                        if t_idx == 0 and r_idx in (0, 3, 6, 8):
                            det_samples.append((cid, ref, conf, coords, cutoff, base, bias, k, out))
                    else:
                        all_regimes_valid = False

                if r_valid_count == 24:
                    arr = np.asarray(sq_list, dtype=np.float64)
                    rmse = np.sqrt(np.mean(arr, axis=0))
                    r_dict = {
                        "position": float(rmse[0]),
                        "excursion": float(rmse[1]),
                        "covariance": float(rmse[2]),
                        "contact": float(rmse[3]),
                    }
                    regime_scores[r_name] = r_dict
                    for axis, lim in LIMITS_WORST.items():
                        ok_ax = r_dict[axis] <= lim
                        report.record(
                            f"sla_regime_{r_name}_{axis}",
                            r_name,
                            ok_ax,
                            f"{r_dict[axis]:.6f} <= {lim:.4f}" if ok_ax else f"{r_dict[axis]:.6f} > {lim:.4f}",
                        )
                else:
                    all_regimes_valid = False

            # 5. Pooled and worst-regime SLAs
            if all_regimes_valid and len(regime_scores) == 12:
                axes = ["position", "excursion", "covariance", "contact"]
                pooled = {}
                worst = {}
                headroom_pct = {"pooled": {}, "worst": {}}
                for ax in axes:
                    vals = np.array([regime_scores[cfg["name"]][ax] for cfg in REGIME_CONFIGS], dtype=np.float64)
                    p_val = float(np.sqrt(np.mean(vals * vals)))
                    w_val = float(np.max(vals))
                    pooled[ax] = p_val
                    worst[ax] = w_val
                    headroom_pct["pooled"][ax] = round((1.0 - p_val / LIMITS_POOLED[ax]) * 100.0, 2)
                    headroom_pct["worst"][ax] = round((1.0 - w_val / LIMITS_WORST[ax]) * 100.0, 2)

                    ok_p = p_val <= LIMITS_POOLED[ax]
                    ok_w = w_val <= LIMITS_WORST[ax]
                    report.record(
                        f"sla_pooled_{ax}",
                        "pooled_and_worst_sla",
                        ok_p,
                        f"{p_val:.6f} <= {LIMITS_POOLED[ax]:.4f} (headroom {headroom_pct['pooled'][ax]:+.2f}%)",
                    )
                    report.record(
                        f"sla_worst_{ax}",
                        "pooled_and_worst_sla",
                        ok_w,
                        f"{w_val:.6f} <= {LIMITS_WORST[ax]:.4f} (headroom {headroom_pct['worst'][ax]:+.2f}%)",
                    )

                quantitative["pooled"] = pooled
                quantitative["worst"] = worst
                quantitative["headroom_pct"] = headroom_pct
                quantitative["regimes"] = regime_scores
            else:
                report.record(
                    "sla_pooled_complete",
                    "pooled_and_worst_sla",
                    False,
                    f"only {len(regime_scores)}/12 regimes completed all 24 valid trajectories",
                )

            # 6. Determinism & reversed-order cross-case isolation
            for cid, ref, conf, coords, cutoff, base, bias, k, prev_out in reversed(det_samples):
                try:
                    ok2, detail2, _, out2 = run_single_case(
                        pipeline_mod.analyze, ref, conf, coords, cutoff, base, bias, k
                    )
                    if not ok2 or out2 is None:
                        report.record(f"determinism_{cid}", "determinism_isolation_and_resources", False, detail2)
                    else:
                        max_diff = float(np.max(np.abs(out2 - prev_out)))
                        ok_det = max_diff <= DETERMINISM_TOL
                        report.record(
                            f"determinism_{cid}",
                            "determinism_isolation_and_resources",
                            ok_det,
                            f"max_diff={max_diff:.3e}",
                        )
                except Exception as exc:
                    report.record(f"determinism_{cid}", "determinism_isolation_and_resources", False, f"exception: {exc}")

            # 7. Anti-monkeypatch post-execution verification
            post_code_snapshots = {
                "pipeline.analyze": snapshot_code_obj(pipeline_mod.analyze),
                "utils.kabsch": snapshot_code_obj(utils_mod.kabsch),
                "utils.ranges": snapshot_code_obj(utils_mod.ranges),
                "ContactMapFactory.mk_cmtx": snapshot_code_obj(cmap_mod.ContactMapFactory.mk_cmtx),
                "ContactMapFactory.mk_dmtx": snapshot_code_obj(cmap_mod.ContactMapFactory.mk_dmtx),
                "Trajectory.superimpose_to": snapshot_code_obj(traj_mod.Trajectory.superimpose_to),
                "Clustering.representatives": snapshot_code_obj(cluster_mod.Clustering.representatives),
            }
            for fname, pre_snap in pre_code_snapshots.items():
                ok_mp = post_code_snapshots[fname] == pre_snap
                report.record(
                    f"no_monkeypatch_{fname}",
                    "integrity_and_boundary",
                    ok_mp,
                    "ok" if ok_mp else f"{fname} was monkey-patched at runtime",
                )

            # 8. Working memory budget check (<= 3 GiB RSS)
            peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            ok_mem = peak_rss_kib <= MAX_RSS_KIB
            report.record(
                "memory_budget_3gib",
                "determinism_isolation_and_resources",
                ok_mem,
                f"peak_rss={peak_rss_kib / 1024.0:.1f} MiB <= 3072.0 MiB",
            )

    runtime_sec = time.monotonic() - t_start
    peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    total = len(report.cases)
    passed = sum(1 for c in report.cases if c["passed"])
    failed = total - passed
    all_passed = (total > 0) and (failed == 0)

    payload = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": report.families,
        "quantitative": quantitative,
        "runtime_sec": round(runtime_sec, 3),
        "peak_rss_mib": round(peak_rss_mib, 2),
        "cases": report.cases,
    }

    with open(args.results, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    with open(args.reward, "w", encoding="utf-8") as fh:
        fh.write("1.0\n" if all_passed else "0.0\n")

    print(
        f"VERIFIER SUMMARY: reward={'1.0' if all_passed else '0.0'} "
        f"pass={passed}/{total} fail={failed} runtime={runtime_sec:.2f}s peak_rss={peak_rss_mib:.1f}MiB"
    )
    if "pooled" in quantitative:
        p = quantitative["pooled"]
        w = quantitative["worst"]
        hp = quantitative["headroom_pct"]["pooled"]
        hw = quantitative["headroom_pct"]["worst"]
        print(
            f"  POOLED: pos={p['position']:.5f} ({hp['position']:+.1f}%) "
            f"exc={p['excursion']:.5f} ({hp['excursion']:+.1f}%) "
            f"cov={p['covariance']:.5f} ({hp['covariance']:+.1f}%) "
            f"con={p['contact']:.5f} ({hp['contact']:+.1f}%)"
        )
        print(
            f"  WORST : pos={w['position']:.5f} ({hw['position']:+.1f}%) "
            f"exc={w['excursion']:.5f} ({hw['excursion']:+.1f}%) "
            f"cov={w['covariance']:.5f} ({hw['covariance']:+.1f}%) "
            f"con={w['contact']:.5f} ({hw['contact']:+.1f}%)"
        )


if __name__ == "__main__":
    main()
