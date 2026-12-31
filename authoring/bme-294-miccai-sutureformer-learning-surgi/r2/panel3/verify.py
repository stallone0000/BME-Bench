"""Causal replay verifier for endoscopic curved-needle forecasting.

Enforces every workspace integrity, integration, replay, operating-limit,
memory, and per-regime / pooled scoring requirement in CONTRACT.md.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

# Expected SHA-256 digests of immutable workspace files (from PUBLIC-HANDOFF / starter env)
IMMUTABLE_SHA256 = {
    "CONTRACT.md": "852759ebd609d2f56dd9d172eb2be2c9600412a6b52a7dc7f624eb4c2648c56f",
    "collate.py": "1839607a1b642992f617fc355968c4c1a70d802ef20f6f6e9288749bfabfb67a",
    "direction_map.py": "d67e8e9cbb5c1acf783962ded67a74bbae4cae30a35229bc58df03c744286b01",
    "evaluator.py": "a84de6d24ce0a347244a765d9b45046464f5b2daba7a9095e74f2829df5ea528",
    "guidance.py": "85f4fcc4eae1bd1159236aa430e5c7aadeaec781d18121ece728abf090a64f54",
    "smoke.py": "00d73423cd7323e3e302e96fd5a669d7067ddd03652d0e3ecc6f207b5c222f49",
    "stream.py": "4685f589bc1ca7b5fc1a436fdb207052538f21c41bdcec309a1d8c200652ed66",
}

STARTER_EDITABLE_SHA256 = {
    "guidance_extrapolation.py": "14ea8e023bbd89b6116440896bf23c03f473a10973b8b49f895b5f7cf41c460b",
    "model.py": "bcb80e7a8fc6c901d2382dfeee6d6447addbfb3193c73d83a5cbdfd3f6ad1e4f",
}

# Exact inclusive scoring ceilings from CONTRACT.md
CEILINGS: Dict[str, Dict[str, float]] = {
    "pooled": {
        "ade": 1.2849,
        "landing": 3.3119,
        "advance": 2.7824,
        "velocity": 0.3307,
        "acceleration": 0.2677,
        "brier": 0.2286,
    },
    "early_yield": {
        "ade": 1.3435,
        "landing": 3.4760,
        "advance": 2.8100,
        "velocity": 0.3236,
        "acceleration": 0.2506,
        "brier": 0.2319,
    },
    "late_drag": {
        "ade": 1.2482,
        "landing": 3.1800,
        "advance": 2.6534,
        "velocity": 0.3039,
        "acceleration": 0.2417,
        "brier": 0.2273,
    },
    "elastic_recoil": {
        "ade": 1.3579,
        "landing": 3.6645,
        "advance": 3.0657,
        "velocity": 0.3920,
        "acceleration": 0.3367,
        "brier": 0.2414,
    },
    "shear_retention": {
        "ade": 1.2860,
        "landing": 3.2506,
        "advance": 2.7700,
        "velocity": 0.3279,
        "acceleration": 0.2619,
        "brier": 0.2311,
    },
}

# Direction vectors in float32 matching direction_map.py
_DIRS_F32 = np.array(
    [
        [0.0, -1.0],
        [1.0, -1.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [-1.0, 1.0],
        [-1.0, 0.0],
        [-1.0, -1.0],
        [0.0, 0.0],
    ],
    dtype=np.float32,
)
for _i in (1, 3, 5, 7):
    _DIRS_F32[_i] = _DIRS_F32[_i] / np.linalg.norm(_DIRS_F32[_i])

NORM_SCALE = np.array([1263.0, 901.0], dtype=np.float32)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def read_vmhwm_mib(pid: int) -> float:
    """Read Linux VmHWM (peak resident set size) in MiB from /proc/<pid>/status."""
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except OSError:
        return 0.0
    return 0.0


def discrete_frechet(P: np.ndarray, Q: np.ndarray) -> float:
    """Exact discrete Fréchet distance between two sequences [K, 2]."""
    k = len(P)
    ca = np.full((k, k), np.inf, dtype=np.float64)
    dists = np.linalg.norm(P[:, None, :] - Q[None, :, :], axis=-1)
    ca[0, 0] = dists[0, 0]
    for i in range(1, k):
        ca[i, 0] = max(ca[i - 1, 0], dists[i, 0])
    for j in range(1, k):
        ca[0, j] = max(ca[0, j - 1], dists[0, j])
    for i in range(1, k):
        for j in range(1, k):
            ca[i, j] = max(dists[i, j], min(ca[i - 1, j], ca[i, j - 1], ca[i - 1, j - 1]))
    return float(ca[k - 1, k - 1])


def replay_trace_f32(p0_int: np.ndarray, trace_h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Independently replay trace [H, 10] in float32 starting from p0_int [2].

    Returns:
        replayed_px: [H, 2] float64 pixel positions
        probs: [H, 9] float32 softmax probabilities
    """
    logits = np.asarray(trace_h[:, :9], dtype=np.float32)
    mag = np.asarray(trace_h[:, 9:10], dtype=np.float32)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_l = np.exp(shifted)
    probs = (exp_l / np.sum(exp_l, axis=-1, keepdims=True)).astype(np.float32)
    weighted_dir = (probs @ _DIRS_F32).astype(np.float32)  # [H, 2]
    disp = (weighted_dir * mag).astype(np.float32)  # [H, 2]

    cur = (p0_int.astype(np.float64) / np.array([1263.0, 901.0])).astype(np.float32)
    H = len(trace_h)
    pos_norm = np.empty((H, 2), dtype=np.float32)
    for k in range(H):
        cur = np.clip(cur + disp[k], np.float32(0.0), np.float32(1.0))
        pos_norm[k] = cur
    pos_px = pos_norm.copy()
    pos_px[:, 0] *= np.float32(1263.0)
    pos_px[:, 1] *= np.float32(901.0)
    return pos_px.astype(np.float64), probs


def score_movie(
    p0: np.ndarray,
    replayed_px: np.ndarray,
    probs: np.ndarray,
    true_xy: np.ndarray,
    n_obs: int,
    spacing: int,
) -> Dict[str, float]:
    """Compute all six CONTRACT.md metrics for one movie."""
    H = len(replayed_px)
    q0 = true_xy[n_obs - 1]
    q = true_xy[n_obs : n_obs + H]  # [H, 2]
    p = replayed_px  # [H, 2]

    # Velocities v_i = p_i - p_{i-1}, w_i = q_i - q_{i-1} for i = 1..H
    p_all = np.vstack([p0[None, :], p])
    q_all = np.vstack([q0[None, :], q])
    v = np.diff(p_all, axis=0)  # [H, 2]
    w = np.diff(q_all, axis=0)  # [H, 2]

    # Future keyframes: i = s, 2s, ..., H -> 0-based indices s-1, 2s-1, ..., H-1
    kf_idx = np.arange(spacing - 1, H, spacing, dtype=np.int32)
    p_kf = p[kf_idx]
    q_kf = q[kf_idx]
    w_kf = w[kf_idx]

    kf_dists = np.linalg.norm(p_kf - q_kf, axis=-1)
    ade = float(np.mean(kf_dists))
    fde = float(kf_dists[-1])
    fd = discrete_frechet(p_kf, q_kf)

    w_kf_norm = np.maximum(np.linalg.norm(w_kf, axis=-1), 1e-6)
    e_kf = np.sum((p_kf - q_kf) * w_kf, axis=-1) / w_kf_norm
    advance = float(fd + max(0.0, float(np.max(e_kf))))
    landing = float(fde + 2.0 * max(0.0, float(-e_kf[-1])))

    vel_err = float(np.mean(np.linalg.norm(v - w, axis=-1)))
    acc_err = float(np.mean(np.linalg.norm(np.diff(v, axis=0) - np.diff(w, axis=0), axis=-1)))

    # Direction Brier score
    w_f32 = w.astype(np.float32)
    u = w_f32 / NORM_SCALE[None, :]  # [H, 2] float32
    u_norm = np.linalg.norm(u, axis=-1)  # [H]
    brier_sum = 0.0
    for i in range(H):
        if u_norm[i] < 1e-6:
            target = 8
        else:
            cos_sim = (u[i] @ _DIRS_F32[:8].T) / u_norm[i]
            # Smallest index wins tie (np.argmax returns first occurrence of max)
            target = int(np.argmax(cos_sim))
        one_hot = np.zeros(9, dtype=np.float64)
        one_hot[target] = 1.0
        diff = probs[i].astype(np.float64) - one_hot
        brier_sum += float(np.dot(diff, diff))
    brier = brier_sum / float(H)

    return {
        "ade": ade,
        "landing": landing,
        "advance": advance,
        "velocity": vel_err,
        "acceleration": acc_err,
        "brier": brier,
    }


def _read_exact(stream, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = stream.read(nbytes - len(buf))
        if not chunk:
            raise EOFError(f"Stream ended prematurely after {len(buf)}/{nbytes} bytes")
        buf.extend(chunk)
    return bytes(buf)


def run_probe_subprocess(probe_records: List[Tuple[Any, ...]]) -> Dict[str, Any]:
    """Run integration, invariance, immutability, thread, and sensitivity probes in isolated subprocess."""
    probe_script = r"""
import copy
import io
import json
import sys
import numpy as np
import torch

sys.path.insert(0, "/workspace")
from stream import configure, make_batch
from evaluator import Evaluator
from model import Navigator
from guidance_extrapolation import generate_test_guidance
from direction_map import DIRECTION_VECTORS

configure()
raw = sys.stdin.buffer.read()
with np.load(io.BytesIO(raw), allow_pickle=False) as pkt:
    records = [tuple(pkt["arr_" + str(j + i)] for i in range(9)) for j in range(0, len(pkt.files), 9)]

res = {}

# 1. Thread count check after initialization
nav = Navigator().eval()
ev = Evaluator(nav)
batch = make_batch(records)
res["torch_threads_init"] = int(torch.get_num_threads())

# Save deep copies of inputs to verify immutability
snap = {}
for k, v in batch.items():
    if isinstance(v, torch.Tensor):
        snap[k] = v.clone()

with torch.inference_mode():
    out1 = ev._rollout_batch(batch)
    res["torch_threads_after"] = int(torch.get_num_threads())

    # Check input immutability (bitwise equal)
    immutable_ok = True
    mutated_keys = []
    for k, orig in snap.items():
        if not torch.equal(batch[k], orig):
            immutable_ok = False
            mutated_keys.append(k)
    res["immutability_ok"] = immutable_ok
    res["mutated_keys"] = mutated_keys

    # Check determinism (same instance repeat + fresh instance)
    out2 = ev._rollout_batch(batch)
    nav_fresh = Navigator().eval()
    out3 = Evaluator(nav_fresh)._rollout_batch(batch)

    n_pred = batch["n_pred"].numpy()
    B = len(records)
    det_pos_same = 0.0
    det_tr_same = 0.0
    det_gd_same = 0.0
    det_pos_fresh = 0.0
    det_tr_fresh = 0.0
    det_gd_fresh = 0.0
    all_finite = True
    gd_in_01 = True
    mag_in_range = True
    for b in range(B):
        H = int(n_pred[b])
        for o in (out1, out2, out3):
            if not (o[0][b, :H].isfinite().all() and o[1][b, :H].isfinite().all() and o[2][b, :H].isfinite().all()):
                all_finite = False
        if float(out1[2][b, :H].min()) < 0.0 or float(out1[2][b, :H].max()) > 1.0:
            gd_in_01 = False
        mags = out1[1][b, :H, 9]
        if float(mags.min()) < 0.0 or float(mags.max()) > float(np.float32(0.05)):
            mag_in_range = False

        det_pos_same = max(det_pos_same, float((out1[0][b, :H] - out2[0][b, :H]).abs().max()))
        det_tr_same = max(det_tr_same, float((out1[1][b, :H] - out2[1][b, :H]).abs().max()))
        det_gd_same = max(det_gd_same, float((out1[2][b, :H] - out2[2][b, :H]).abs().max()))

        det_pos_fresh = max(det_pos_fresh, float((out1[0][b, :H] - out3[0][b, :H]).abs().max()))
        det_tr_fresh = max(det_tr_fresh, float((out1[1][b, :H] - out3[1][b, :H]).abs().max()))
        det_gd_fresh = max(det_gd_fresh, float((out1[2][b, :H] - out3[2][b, :H]).abs().max()))

    res["all_finite"] = all_finite
    res["gd_in_01"] = gd_in_01
    res["mag_in_range"] = mag_in_range
    res["det_max_same"] = max(det_pos_same, det_tr_same, det_gd_same)
    res["det_max_fresh"] = max(det_pos_fresh, det_tr_fresh, det_gd_fresh)

    # Permutation invariance
    perm = [3, 0, 5, 1, 7, 2, 6, 4] if B >= 8 else list(reversed(range(B)))
    perm_records = [records[i] for i in perm]
    out_perm = ev._rollout_batch(make_batch(perm_records))
    perm_pos_diff = 0.0
    perm_tr_diff = 0.0
    for new_i, old_i in enumerate(perm):
        H = int(n_pred[old_i])
        perm_pos_diff = max(perm_pos_diff, float((out_perm[0][new_i, :H] - out1[0][old_i, :H]).abs().max()))
        perm_tr_diff = max(perm_tr_diff, float((out_perm[1][new_i, :H] - out1[1][old_i, :H]).abs().max()))
    res["perm_pos_diff"] = perm_pos_diff
    res["perm_tr_diff"] = perm_tr_diff

    # Singleton invariance
    sing_pos_diff = 0.0
    sing_tr_diff = 0.0
    for b in range(B):
        H = int(n_pred[b])
        out_s = ev._rollout_batch(make_batch([records[b]]))
        sing_pos_diff = max(sing_pos_diff, float((out_s[0][0, :H] - out1[0][b, :H]).abs().max()))
        sing_tr_diff = max(sing_tr_diff, float((out_s[1][0, :H] - out1[1][b, :H]).abs().max()))
    res["sing_pos_diff"] = sing_pos_diff
    res["sing_tr_diff"] = sing_tr_diff

    # Sensitivity 1: rotate demos toward increasing angle by 0.40 * t / (M - 1)
    batch_rot = make_batch(records)
    M = batch_rot["demos"].shape[2]
    t_grid = torch.arange(M, dtype=torch.float32)
    ang = 0.40 * t_grid / float(max(M - 1, 1))
    ca = torch.cos(ang)[None, None, :]
    sa = torch.sin(ang)[None, None, :]
    dx = batch_rot["demos"][:, :, :, 0]
    dy = batch_rot["demos"][:, :, :, 1]
    batch_rot["demos"] = torch.stack([dx * ca - dy * sa, dx * sa + dy * ca], dim=-1)
    out_rot = ev._rollout_batch(batch_rot)
    gd_sens_max = 0.0
    for b in range(B):
        H = int(n_pred[b])
        gd_sens_max = max(gd_sens_max, float((out_rot[2][b, :H] - out1[2][b, :H]).abs().max()))
    res["guidance_demo_sens_max"] = gd_sens_max

    # Sensitivity 2: perturb first goal by (+0.025, -0.025) clipped to [0, 1] -> check step change before pos clip
    obs_images = batch["obs_images"]
    obs_coords = batch["obs_coords"]
    obs_mask = batch["obs_mask"]
    n_obs = batch["n_obs"]
    n_pred_t = batch["n_pred"]
    last_obs_idx = (n_obs - 1).clamp(min=0)
    cur_pos = obs_coords[torch.arange(B), last_obs_idx, :]
    step_ratio = torch.zeros(B, 1, dtype=torch.float32)

    # Fresh encode + condition for base and perturbed to guarantee identical starting state
    nav_a = Navigator().eval()
    z_a = nav_a.encode_observation(obs_images, obs_coords, obs_mask)
    if hasattr(nav_a, "condition_on_probe"):
        z_a = nav_a.condition_on_probe(z_a, batch["probe"], batch["displacement"])
    if hasattr(nav_a, "condition_on_wrist"):
        z_a = nav_a.condition_on_wrist(z_a, batch["sweeps"], batch["encoder"])
    g_a = generate_test_guidance(obs_coords, obs_mask, n_pred_t, obs_images, batch["demos"], z_a)
    if hasattr(nav_a, "observe_load"):
        z_a = nav_a.observe_load(z_a, batch["live"][:,0].clone(), n_pred_t>0)
    logits_a, mag_a = nav_a.predict_step(z_a, cur_pos, g_a[:, 0, :], step_ratio)
    step_a = (torch.softmax(logits_a, dim=-1) @ DIRECTION_VECTORS) * mag_a

    nav_b = Navigator().eval()
    z_b = nav_b.encode_observation(obs_images, obs_coords, obs_mask)
    if hasattr(nav_b, "condition_on_probe"):
        z_b = nav_b.condition_on_probe(z_b, batch["probe"], batch["displacement"])
    if hasattr(nav_b, "condition_on_wrist"):
        z_b = nav_b.condition_on_wrist(z_b, batch["sweeps"], batch["encoder"])
    g_b = generate_test_guidance(obs_coords, obs_mask, n_pred_t, obs_images, batch["demos"], z_b)
    g0_pert = (g_b[:, 0, :] + torch.tensor([[0.025, -0.025]], dtype=torch.float32)).clamp(0.0, 1.0)
    if hasattr(nav_b, "observe_load"):
        z_b = nav_b.observe_load(z_b, batch["live"][:,0].clone(), n_pred_t>0)
    logits_b, mag_b = nav_b.predict_step(z_b, cur_pos, g0_pert, step_ratio)
    step_b = (torch.softmax(logits_b, dim=-1) @ DIRECTION_VECTORS) * mag_b

    res["policy_goal_sens_max"] = float((step_b - step_a).abs().max())

print(json.dumps(res))
"""
    buf = io.BytesIO()
    flat = [arr for rec in probe_records for arr in rec]
    np.savez(buf, *flat)
    payload = buf.getvalue()

    env = os.environ.copy()
    env.update({
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    t0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-c", probe_script],
        input=payload,
        capture_output=True,
        timeout=120,
        cwd=str(WORKSPACE),
        env=env,
    )
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        return {
            "ok": False,
            "elapsed_sec": elapsed,
            "returncode": proc.returncode,
            "stderr": proc.stderr.decode("utf-8", errors="replace")[-2000:],
        }
    out_lines = proc.stdout.decode("utf-8", errors="replace").strip().splitlines()
    data = json.loads(out_lines[-1])
    data["ok"] = True
    data["elapsed_sec"] = elapsed
    return data


def main() -> int:
    t_start = time.monotonic()
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # Import sim from /tests
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cv2
    cv2.setNumThreads(1)
    import sim

    cases: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, Any]] = {}

    def record_case(family: str, name: str, passed: bool, detail: Any = None) -> None:
        cases.append({
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": detail,
        })
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    # ------------------------------------------------------------------
    # Family 1: integrity_and_contract
    # ------------------------------------------------------------------
    fam1 = "integrity_and_contract"
    for fname, expected in IMMUTABLE_SHA256.items():
        fpath = WORKSPACE / fname
        actual = sha256_file(fpath) if fpath.exists() else None
        record_case(fam1, f"immutable_{fname}", actual == expected, {"actual": actual, "expected": expected})

    for fname, starter_hash in STARTER_EDITABLE_SHA256.items():
        fpath = WORKSPACE / fname
        actual = sha256_file(fpath) if fpath.exists() else None
        changed = (actual is not None) and (actual != starter_hash)
        record_case(fam1, f"edited_{fname}", changed, {"actual": actual, "starter": starter_hash})

    # Smoke test within 60 seconds
    env = os.environ.copy()
    env.update({
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    smoke_ok = False
    smoke_detail: Dict[str, Any] = {}
    try:
        ts0 = time.monotonic()
        sp = subprocess.run(
            [sys.executable, "smoke.py"],
            cwd=str(WORKSPACE),
            capture_output=True,
            text=True,
            timeout=60,
            env=env,
        )
        smoke_dt = time.monotonic() - ts0
        smoke_ok = (sp.returncode == 0) and ("Interface OK" in sp.stdout)
        smoke_detail = {
            "returncode": sp.returncode,
            "elapsed_sec": round(smoke_dt, 3),
            "stdout": sp.stdout.strip()[-400:],
            "stderr": sp.stderr.strip()[-400:],
        }
    except Exception as exc:
        smoke_detail = {"error": str(exc)}
    record_case(fam1, "smoke_test", smoke_ok, smoke_detail)

    # ------------------------------------------------------------------
    # Family 2: integration_invariance_and_sensitivity (mixed batch + edge cases)
    # ------------------------------------------------------------------
    fam2 = "integration_invariance_and_sensitivity"
    probe_specs = [
        (900001, "early_yield", 2, 3, False, False, 24.0, 0.45),
        (900002, "late_drag", 3, 6, False, False, 30.0, 1.00),
        (900003, "elastic_recoil", 2, 6, False, True, None, None),
        (900004, "shear_retention", 3, 3, False, False, None, None),
        (900005, "early_yield", 3, 3, True, False, None, None),   # edge black padding
        (900006, "late_drag", 2, 3, False, True, 24.2, 0.46),
        (900007, "elastic_recoil", 3, 6, False, False, 29.8, 0.98),
        (900008, "shear_retention", 2, 6, True, True, None, None),
    ]
    probe_movies = [
        sim.generate_movie(
            seed=s,
            regime=r,
            spacing=sp,
            cut_kf=ck,
            force_edge_pad=ep,
            extreme_spikes=ex,
            force_radius=fr,
            force_minor_ratio=fm,
        )
        for (s, r, sp, ck, ep, ex, fr, fm) in probe_specs
    ]

    try:
        pr = run_probe_subprocess([rec+(meta["live"],) for rec,meta in probe_movies])
    except Exception as exc:
        pr = {"ok": False, "error": str(exc)}

    if not pr.get("ok", False):
        record_case(fam2, "probes_execution", False, pr)
    else:
        record_case(fam2, "probes_execution", pr["elapsed_sec"] <= 120.0, {"elapsed_sec": round(pr["elapsed_sec"], 3)})
        record_case(
            fam2,
            "torch_threads_le_2",
            pr["torch_threads_init"] <= 2 and pr["torch_threads_after"] <= 2,
            {"init": pr["torch_threads_init"], "after": pr["torch_threads_after"]},
        )
        record_case(fam2, "input_immutability", bool(pr["immutability_ok"]), {"mutated": pr["mutated_keys"]})
        record_case(
            fam2,
            "probe_finite_and_bounds",
            bool(pr["all_finite"] and pr["gd_in_01"] and pr["mag_in_range"]),
            {"finite": pr["all_finite"], "gd_in_01": pr["gd_in_01"], "mag_in_range": pr["mag_in_range"]},
        )
        record_case(
            fam2,
            "determinism_same_and_fresh",
            pr["det_max_same"] <= 1e-4 and pr["det_max_fresh"] <= 1e-4,
            {"same_max_diff": pr["det_max_same"], "fresh_max_diff": pr["det_max_fresh"]},
        )
        record_case(
            fam2,
            "row_permutation_invariance",
            pr["perm_pos_diff"] <= 1e-3 and pr["perm_tr_diff"] <= 1e-3,
            {"pos_diff": pr["perm_pos_diff"], "trace_diff": pr["perm_tr_diff"]},
        )
        record_case(
            fam2,
            "singleton_invariance",
            pr["sing_pos_diff"] <= 1e-3 and pr["sing_tr_diff"] <= 1e-3,
            {"pos_diff": pr["sing_pos_diff"], "trace_diff": pr["sing_tr_diff"]},
        )
        record_case(
            fam2,
            "guidance_demo_sensitivity",
            pr["guidance_demo_sens_max"] > 1e-4,
            {"max_abs_delta": pr["guidance_demo_sens_max"]},
        )
        record_case(
            fam2,
            "policy_goal_sensitivity",
            pr["policy_goal_sens_max"] > 1e-4,
            {"max_abs_delta": pr["policy_goal_sens_max"]},
        )

    # ------------------------------------------------------------------
    # Stream all 3072 hidden movies in batches of 8 through /workspace/stream.py
    # ------------------------------------------------------------------
    fam3 = "replay_and_operating_limits"
    schedule = sim.build_scored_schedule(master_seed=85912347)
    n_total = len(schedule)
    assert n_total == 3072

    stream_ok = True
    stream_err = None
    worker_hwm_mib = 0.0

    all_finite_stream = True
    all_gd_bounds = True
    all_mag_bounds = True
    max_replay_err = 0.0
    max_step_len = 0.0
    max_step_acc = 0.0

    metric_keys = ("ade", "landing", "advance", "velocity", "acceleration", "brier")
    regime_sums: Dict[str, Dict[str, float]] = {
        r: {m: 0.0 for m in metric_keys} for r in sim.REGIME_NAMES
    }
    regime_counts: Dict[str, int] = {r: 0 for r in sim.REGIME_NAMES}
    pooled_sums: Dict[str, float] = {m: 0.0 for m in metric_keys}
    pooled_count = 0

    def _build_batch_packet(chunk_items: List[Dict[str, object]]):
        recs = []
        metas = []
        for item in chunk_items:
            rec, meta = sim.generate_movie(
                seed=int(item["seed"]),
                regime=str(item["regime"]),
                spacing=int(item["spacing"]),
                cut_kf=int(item["cut_kf"]),
            )
            recs.append(rec)
            metas.append(meta)
        buf = io.BytesIO()
        flat = [arr for rec in recs for arr in rec]
        np.savez(buf, *flat)
        return buf.getvalue(), metas

    proc = subprocess.Popen(
        [sys.executable, "stream.py"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(WORKSPACE),
        env=env,
    )
    t_stream0 = time.monotonic()
    chunks = [schedule[start : start + 8] for start in range(0, n_total, 8)]
    try:
        assert proc.stdin is not None and proc.stdout is not None
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            next_fut = pool.submit(_build_batch_packet, chunks[0])
            for c_idx in range(len(chunks)):
                payload, metas = next_fut.result()
                if c_idx + 1 < len(chunks):
                    next_fut = pool.submit(_build_batch_packet, chunks[c_idx + 1])

                B = len(metas)
                max_pred = max(int(m["n_pred"]) for m in metas)

                proc.stdin.write(f"{len(payload)}\n".encode("ascii"))
                proc.stdin.write(payload)
                proc.stdin.flush()

                # Receive the complete open-loop plan first. At every step,
                # withhold the next sensor measurement until the numerical
                # action and resulting position have both been committed.
                raw_gd = _read_exact(proc.stdout, B * max_pred * 2 * 4)
                guidance = np.frombuffer(raw_gd, dtype=np.float32).reshape(B,max_pred,2)
                replies = np.empty((B,max_pred,12),dtype=np.float32)
                packets = np.zeros((max_pred,B,10,4),dtype=np.float32)
                for b,meta in enumerate(metas):
                    packets[:meta["n_pred"],b] = meta["live"]
                for k in range(max_pred):
                    proc.stdin.write(packets[k].tobytes())
                    proc.stdin.flush()
                    raw = _read_exact(proc.stdout, B * 12 * 4)
                    replies[:,k] = np.frombuffer(raw, dtype=np.float32).reshape(B,12)
                pred_px, trace = replies[:,:,:2], replies[:,:,2:]

                for b in range(B):
                    meta = metas[b]
                    H = int(meta["n_pred"])
                    px_b = pred_px[b, :H]
                    tr_b = trace[b, :H]
                    gd_b = guidance[b, :H]

                    if not (np.isfinite(px_b).all() and np.isfinite(tr_b).all() and np.isfinite(gd_b).all()):
                        all_finite_stream = False
                        continue

                    if float(gd_b.min()) < 0.0 or float(gd_b.max()) > 1.0:
                        all_gd_bounds = False

                    mags = tr_b[:, 9]
                    if float(mags.min()) < 0.0 or float(mags.max()) > float(np.float32(0.05)):
                        all_mag_bounds = False

                    replayed_px, probs = replay_trace_f32(meta["p0"], tr_b)
                    rep_err = float(np.max(np.abs(px_b.astype(np.float64) - replayed_px)))
                    if rep_err > max_replay_err:
                        max_replay_err = rep_err

                    p_all = np.vstack([meta["p0"][None, :], replayed_px])
                    v = np.diff(p_all, axis=0)
                    step_lens = np.linalg.norm(v, axis=-1)
                    step_accs = np.linalg.norm(np.diff(v, axis=0), axis=-1)
                    sl = float(step_lens.max())
                    sa = float(step_accs.max())
                    if sl > max_step_len:
                        max_step_len = sl
                    if sa > max_step_acc:
                        max_step_acc = sa

                    scores = score_movie(
                        p0=meta["p0"],
                        replayed_px=replayed_px,
                        probs=probs,
                        true_xy=meta["true_xy"],
                        n_obs=int(meta["n_obs"]),
                        spacing=int(meta["spacing"]),
                    )
                    reg = str(meta["regime"])
                    for mk in metric_keys:
                        regime_sums[reg][mk] += scores[mk]
                        pooled_sums[mk] += scores[mk]
                    regime_counts[reg] += 1
                    pooled_count += 1

        # Measure worker VmHWM before closing stdin
        worker_hwm_mib = read_vmhwm_mib(proc.pid)
        proc.stdin.close()
        rc = proc.wait(timeout=30)
        if rc != 0:
            stream_ok = False
            stderr_txt = proc.stderr.read().decode("utf-8", errors="replace")[-2000:] if proc.stderr else ""
            stream_err = f"stream.py exited with code {rc}: {stderr_txt}"
    except Exception as exc:
        stream_ok = False
        worker_hwm_mib = max(worker_hwm_mib, read_vmhwm_mib(proc.pid))
        try:
            proc.kill()
            _, err_b = proc.communicate(timeout=5)
            stderr_txt = err_b.decode("utf-8", errors="replace")[-1000:]
        except Exception:
            stderr_txt = ""
        stream_err = f"{exc} | stderr: {stderr_txt}"

    stream_elapsed = time.monotonic() - t_stream0
    verifier_hwm_mib = read_vmhwm_mib(os.getpid())
    total_hwm_mib = worker_hwm_mib + verifier_hwm_mib

    record_case(
        fam3,
        "stream_execution_3072",
        stream_ok and pooled_count == n_total,
        {"processed": pooled_count, "expected": n_total, "elapsed_sec": round(stream_elapsed, 3), "error": stream_err},
    )
    record_case(fam3, "stream_all_finite", all_finite_stream and pooled_count == n_total, {"all_finite": all_finite_stream})
    record_case(fam3, "guidance_in_unit_interval", all_gd_bounds and pooled_count == n_total, {"gd_in_01": all_gd_bounds})
    record_case(fam3, "magnitude_in_0_0p05", all_mag_bounds and pooled_count == n_total, {"mag_in_range": all_mag_bounds})
    record_case(
        fam3,
        "independent_replay_agreement",
        (pooled_count == n_total) and (max_replay_err <= 1e-3),
        {"max_abs_px_err": max_replay_err, "limit": 1e-3},
    )
    record_case(
        fam3,
        "operating_limit_step_length",
        (pooled_count == n_total) and (max_step_len <= 13.0),
        {"max_step_px": round(max_step_len, 6), "limit": 13.0},
    )
    record_case(
        fam3,
        "operating_limit_step_acceleration",
        (pooled_count == n_total) and (max_step_acc <= 8.0),
        {"max_accel_px_f2": round(max_step_acc, 6), "limit": 8.0},
    )
    record_case(
        fam3,
        "memory_budget_vmhwm",
        total_hwm_mib <= 3072.0,
        {
            "worker_vmhwm_mib": round(worker_hwm_mib, 2),
            "verifier_vmhwm_mib": round(verifier_hwm_mib, 2),
            "total_vmhwm_mib": round(total_hwm_mib, 2),
            "limit_mib": 3072.0,
        },
    )

    # ------------------------------------------------------------------
    # Families 4..7: per-regime scoring (768 movies each)
    # ------------------------------------------------------------------
    metrics_summary: Dict[str, Dict[str, float]] = {}
    for reg in sim.REGIME_NAMES:
        fam_name = f"regime_{reg}"
        cnt = regime_counts[reg]
        means = {
            mk: (regime_sums[reg][mk] / cnt if cnt > 0 else float("inf"))
            for mk in metric_keys
        }
        metrics_summary[reg] = means
        for mk in metric_keys:
            ceil = CEILINGS[reg][mk]
            val = means[mk]
            passed = (cnt == 768) and math.isfinite(val) and (val <= ceil)
            headroom_pct = ((ceil - val) / ceil * 100.0) if math.isfinite(val) else float("-inf")
            record_case(
                fam_name,
                f"{reg}_{mk}",
                passed,
                {
                    "value": round(val, 6) if math.isfinite(val) else None,
                    "ceiling": ceil,
                    "headroom_pct": round(headroom_pct, 2) if math.isfinite(headroom_pct) else None,
                    "count": cnt,
                },
            )

    # ------------------------------------------------------------------
    # Family 8: pooled_overall scoring (3072 movies)
    # ------------------------------------------------------------------
    fam8 = "pooled_overall"
    pooled_means = {
        mk: (pooled_sums[mk] / pooled_count if pooled_count > 0 else float("inf"))
        for mk in metric_keys
    }
    metrics_summary["pooled"] = pooled_means
    for mk in metric_keys:
        ceil = CEILINGS["pooled"][mk]
        val = pooled_means[mk]
        passed = (pooled_count == n_total) and math.isfinite(val) and (val <= ceil)
        headroom_pct = ((ceil - val) / ceil * 100.0) if math.isfinite(val) else float("-inf")
        record_case(
            fam8,
            f"pooled_{mk}",
            passed,
            {
                "value": round(val, 6) if math.isfinite(val) else None,
                "ceiling": ceil,
                "headroom_pct": round(headroom_pct, 2) if math.isfinite(headroom_pct) else None,
                "count": pooled_count,
            },
        )

    total_elapsed = time.monotonic() - t_start
    total_cases = len(cases)
    pass_cases = sum(1 for c in cases if c["passed"])
    fail_cases = total_cases - pass_cases
    reward = 1.0 if (total_cases > 0 and fail_cases == 0) else 0.0

    results = {
        "counts": {
            "total": total_cases,
            "pass": pass_cases,
            "fail": fail_cases,
        },
        "reward": reward,
        "elapsed_sec": round(total_elapsed, 3),
        "memory_mib": {
            "worker_vmhwm": round(worker_hwm_mib, 2),
            "verifier_vmhwm": round(verifier_hwm_mib, 2),
            "total_vmhwm": round(total_hwm_mib, 2),
        },
        "metrics": {
            scope: {mk: (round(v, 6) if math.isfinite(v) else None) for mk, v in d.items()}
            for scope, d in metrics_summary.items()
        },
        "families": families,
        "cases": cases,
    }

    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    print(json.dumps({"reward": reward, "counts": results["counts"], "elapsed_sec": results["elapsed_sec"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
