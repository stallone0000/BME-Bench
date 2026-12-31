"""Independent verifier for single-cell population dynamics reconstruction."""
import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

torch.set_num_threads(2)

# Expected SHA-256 digests of untouched workspace files
EXPECTED_SHA256 = {
    "CONTRACT.md": "ad842d0877456eac922cd6fa797185133d210cbd7ceb23b3018de1da2116b68e",
    "LICENSE": "b893b0e7231343923cf00715251b2ffbfccdc406d4a648bff40694eca2e81d5e",
    "smoke.py": "a9004571a8365e68ea7ea7690f0e5a2be8c41cf98046ab753aae57bab28f7d40",
    "lib/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "lib/mmd.py": "4e1fa935fc06830d0815f13eb70b84b134cb7bf3eb506a6e582e951a36b22698",
}
MODEL_HEADER_MARKER = b"# Editable encoder below"
EXPECTED_MODEL_PREFIX_SHA256 = "dbbc4e147e8ef083a14453112d09fecb19b5c19645e5d12f1c8e03bd0f7b72a0"

METRIC_NAMES = [
    "early_transport",
    "late_discrepancy",
    "transition_velocity",
    "excess_contribution",
    "missing_contribution",
]
POOLED_LIMITS = np.array([0.0254, 0.00313, 0.01755, 0.001215, 0.00117], dtype=np.float64)
REGIME_LIMITS = np.array([0.02905, 0.00354, 0.0217, 0.001405, 0.00135], dtype=np.float64)

PANELS_PER_REGIME = 32
MASTER_SEED = 20260731
MAX_MEMORY_MIB = 3072.0
MAX_RUNTIME_SEC = 600.0
PANEL_TIMEOUT_SEC = 30.0

# 12 independent adversarial regimes derived strictly from CONTRACT.md
REGIMES = [
    ("R01_baseline_balanced", dict(
        sc_range=(-0.35, 0.35), k_range=(4.5, 7.5), age_mode="uniform",
        days_mode="regular", n_plates=(3, 4), plate_shift=0.40, plate_bias=0.0,
        cell_std=0.42, mu_std=0.80, assay_std=0.060,
        cell_out_p=0.04, cell_out_scale=2.8, aliq_out_p=0.025, aliq_out_scale=1.1,
        mu_age_corr=0.25, noncontractive=False, extrap=0.0, a2_scale=0.04,
    )),
    ("R02_sharp_commitment", dict(
        sc_range=(-0.32, 0.32), k_range=(8.5, 13.0), age_mode="uniform",
        days_mode="regular", n_plates=(3, 4), plate_shift=0.40, plate_bias=0.0,
        cell_std=0.39, mu_std=0.80, assay_std=0.055,
        cell_out_p=0.04, cell_out_scale=2.8, aliq_out_p=0.025, aliq_out_scale=1.1,
        mu_age_corr=0.25, noncontractive=False, extrap=0.0, a2_scale=0.03,
    )),
    ("R03_offcenter_transition", dict(
        sc_range=(0.35, 0.56), k_range=(5.5, 9.0), age_mode="uniform", sc_flip=True,
        days_mode="regular", n_plates=(3, 4), plate_shift=0.40, plate_bias=0.0,
        cell_std=0.40, mu_std=0.80, assay_std=0.057,
        cell_out_p=0.04, cell_out_scale=2.8, aliq_out_p=0.025, aliq_out_scale=1.1,
        mu_age_corr=0.30, noncontractive=False, extrap=0.0, a2_scale=0.04,
    )),
    ("R04_boundary_extrapolation", dict(
        sc_range=(-0.28, 0.28), k_range=(5.0, 8.0), age_mode="interior",
        days_mode="regular", n_plates=(3, 4), plate_shift=0.40, plate_bias=0.0,
        cell_std=0.38, mu_std=0.80, assay_std=0.054,
        cell_out_p=0.04, cell_out_scale=2.8, aliq_out_p=0.025, aliq_out_scale=1.1,
        mu_age_corr=0.25, noncontractive=False, extrap=0.16, a2_scale=0.03,
    )),
    ("R05_uneven_sparse_gap", dict(
        sc_range=(-0.28, 0.28), k_range=(5.5, 8.5), age_mode="uneven",
        days_mode="regular", n_plates=(3, 4), plate_shift=0.40, plate_bias=0.0,
        cell_std=0.39, mu_std=0.80, assay_std=0.056,
        cell_out_p=0.04, cell_out_scale=2.8, aliq_out_p=0.025, aliq_out_scale=1.1,
        mu_age_corr=0.25, noncontractive=False, extrap=0.0, a2_scale=0.04,
    )),
    ("R06_strong_plate_shifts", dict(
        sc_range=(-0.35, 0.35), k_range=(5.0, 8.0), age_mode="uniform",
        days_mode="regular", n_plates=(4, 5), plate_shift=0.95, plate_bias=0.45,
        cell_std=0.40, mu_std=0.80, assay_std=0.057,
        cell_out_p=0.04, cell_out_scale=2.8, aliq_out_p=0.025, aliq_out_scale=1.1,
        mu_age_corr=0.35, noncontractive=False, extrap=0.0, a2_scale=0.04,
    )),
    ("R07_heavy_cell_outliers", dict(
        sc_range=(-0.35, 0.35), k_range=(5.0, 8.0), age_mode="uniform",
        days_mode="regular", n_plates=(3, 4), plate_shift=0.40, plate_bias=0.0,
        cell_std=0.39, mu_std=0.80, assay_std=0.055,
        cell_out_p=0.11, cell_out_scale=4.2, aliq_out_p=0.025, aliq_out_scale=1.1,
        mu_age_corr=0.25, noncontractive=False, extrap=0.0, a2_scale=0.04,
    )),
    ("R08_aliquot_displacements", dict(
        sc_range=(-0.35, 0.35), k_range=(5.0, 8.0), age_mode="uniform",
        days_mode="regular", n_plates=(3, 4), plate_shift=0.40, plate_bias=0.0,
        cell_std=0.39, mu_std=0.80, assay_std=0.055,
        cell_out_p=0.04, cell_out_scale=2.8, aliq_out_p=0.055, aliq_out_scale=1.5,
        mu_age_corr=0.25, noncontractive=False, extrap=0.0, a2_scale=0.04,
    )),
    ("R09_noncontractive_rotational", dict(
        sc_range=(-0.35, 0.35), k_range=(5.0, 8.0), age_mode="uniform",
        days_mode="regular", n_plates=(3, 4), plate_shift=0.40, plate_bias=0.0,
        cell_std=0.37, mu_std=0.72, assay_std=0.052,
        cell_out_p=0.04, cell_out_scale=2.8, aliq_out_p=0.025, aliq_out_scale=1.1,
        mu_age_corr=0.25, noncontractive=True, extrap=0.0, a2_scale=0.03,
    )),
    ("R10_irregular_visits", dict(
        sc_range=(-0.35, 0.35), k_range=(5.0, 8.0), age_mode="uniform",
        days_mode="irregular", n_plates=(3, 5), plate_shift=0.45, plate_bias=0.0,
        cell_std=0.40, mu_std=0.80, assay_std=0.057,
        cell_out_p=0.04, cell_out_scale=2.8, aliq_out_p=0.025, aliq_out_scale=1.1,
        mu_age_corr=0.25, noncontractive=False, extrap=0.0, a2_scale=0.04,
    )),
    ("R11_maturity_correlated_entry", dict(
        sc_range=(-0.35, 0.35), k_range=(5.0, 8.0), age_mode="uniform",
        days_mode="regular", n_plates=(3, 5), plate_shift=0.55, plate_bias=0.35,
        cell_std=0.40, mu_std=0.80, assay_std=0.057,
        cell_out_p=0.04, cell_out_scale=2.8, aliq_out_p=0.025, aliq_out_scale=1.1,
        mu_age_corr=0.80, noncontractive=False, extrap=0.0, a2_scale=0.04,
    )),
    ("R12_compound_stress", dict(
        sc_range=(-0.38, 0.38), k_range=(6.0, 9.5), age_mode="uneven",
        days_mode="irregular", n_plates=(4, 5), plate_shift=0.65, plate_bias=0.30,
        cell_std=0.35, mu_std=0.78, assay_std=0.050,
        cell_out_p=0.07, cell_out_scale=3.2, aliq_out_p=0.042, aliq_out_scale=1.35,
        mu_age_corr=0.55, noncontractive=True, extrap=0.10, a2_scale=0.03,
    )),
]


def get_vmhwm_kib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except Exception:
        return 0
    return 0


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pack_array(arr: np.ndarray) -> bytes:
    dtype_b = str(arr.dtype).encode("ascii")
    shape = arr.shape
    raw = np.ascontiguousarray(arr).tobytes()
    header = struct.pack("<II", len(shape), len(dtype_b)) + dtype_b
    header += struct.pack(f"<{len(shape)}Q", *shape)
    header += struct.pack("<Q", len(raw))
    return header + raw


def unpack_array(buf: bytes, offset: int):
    (ndim, dtype_len) = struct.unpack_from("<II", buf, offset)
    offset += 8
    dtype_str = buf[offset:offset + dtype_len].decode("ascii")
    offset += dtype_len
    shape = struct.unpack_from(f"<{ndim}Q", buf, offset)
    offset += 8 * ndim
    (nbytes,) = struct.unpack_from("<Q", buf, offset)
    offset += 8
    arr = np.frombuffer(buf, dtype=np.dtype(dtype_str), count=int(np.prod(shape)), offset=offset).reshape(shape).copy()
    offset += nbytes
    return arr, dtype_str, shape, offset


def read_exact_fd(fd: int, nbytes: int, deadline: float) -> bytes:
    import select
    chunks = []
    remaining = nbytes
    while remaining > 0:
        rem_t = deadline - time.monotonic()
        if rem_t <= 0:
            raise TimeoutError("Timed out waiting for worker response")
        rlist, _, _ = select.select([fd], [], [], min(rem_t, 1.0))
        if not rlist:
            continue
        chunk = os.read(fd, remaining)
        if not chunk:
            raise EOFError("Worker closed IPC pipe unexpectedly")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_frame_fd(fd: int, timeout: float) -> bytes:
    deadline = time.monotonic() + timeout
    hdr = read_exact_fd(fd, 4, deadline)
    (length,) = struct.unpack("<I", hdr)
    return read_exact_fd(fd, length, deadline)


class PersistentWorker:
    def __init__(self, workspace: str, worker_script: str):
        self.workspace = workspace
        self.worker_script = worker_script
        self.proc = None
        self.r_fd = None
        self.w_fd = None
        self.max_worker_hwm_kib = 0

    def start(self):
        self.r_fd, self.w_fd = os.pipe()
        os.set_inheritable(self.w_fd, True)
        env = os.environ.copy()
        env.update({
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
        })
        self.proc = subprocess.Popen(
            [sys.executable, self.worker_script, "--workspace", self.workspace, "--out-fd", str(self.w_fd)],
            stdin=subprocess.PIPE,
            stdout=None,
            stderr=None,
            pass_fds=(self.w_fd,),
            env=env,
        )
        os.close(self.w_fd)
        self.w_fd = None
        frame = read_frame_fd(self.r_fd, timeout=30.0)
        if frame[:1] == b"E":
            raise RuntimeError(frame[1:].decode("utf-8", errors="replace"))
        if frame != b"R":
            raise RuntimeError(f"Unexpected worker handshake: {frame!r}")

    def _send_frame(self, payload: bytes):
        self.proc.stdin.write(struct.pack("<I", len(payload)) + payload)
        self.proc.stdin.flush()

    def check_interface(self):
        self._send_frame(b"C")
        frame = read_frame_fd(self.r_fd, timeout=15.0)
        if frame[:1] == b"E":
            raise RuntimeError(frame[1:].decode("utf-8", errors="replace"))
        ok_sub, ok_call, hwm = struct.unpack("<BBQ", frame[1:])
        self.max_worker_hwm_kib = max(self.max_worker_hwm_kib, int(hwm))
        return bool(ok_sub), bool(ok_call)

    def run_panel(self, age, days, batch, cells, query, timeout=PANEL_TIMEOUT_SEC):
        payload = (
            b"P"
            + pack_array(np.asarray(age, dtype=np.float64))
            + pack_array(np.asarray(days, dtype=np.float64))
            + pack_array(np.asarray(batch, dtype=np.int64))
            + pack_array(np.asarray(cells, dtype=np.float64))
            + pack_array(np.asarray(query, dtype=np.float64))
        )
        self._send_frame(payload)
        frame = read_frame_fd(self.r_fd, timeout=timeout)
        if frame[:1] == b"E":
            raise RuntimeError(frame[1:].decode("utf-8", errors="replace"))
        if frame[:1] != b"O":
            raise RuntimeError(f"Invalid worker response tag: {frame[:1]!r}")
        (hwm,) = struct.unpack_from("<Q", frame, 1)
        self.max_worker_hwm_kib = max(self.max_worker_hwm_kib, int(hwm))
        arr, dtype_str, shape, _ = unpack_array(frame, 9)
        return arr, dtype_str, shape

    def close(self):
        try:
            if self.proc is not None and self.proc.poll() is None:
                try:
                    self._send_frame(b"Q")
                    self.proc.stdin.close()
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=3.0)
                except Exception:
                    self.proc.kill()
                    self.proc.wait(timeout=3.0)
        finally:
            if self.r_fd is not None:
                try:
                    os.close(self.r_fd)
                except Exception:
                    pass
                self.r_fd = None
            if self.w_fd is not None:
                try:
                    os.close(self.w_fd)
                except Exception:
                    pass
                self.w_fd = None


def random_orthonormal(rng, rows, cols):
    M = rng.normal(size=(rows, cols))
    Q, R = np.linalg.qr(M)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    return Q * signs


def make_operator_params(rng, cfg):
    def rand_mat(scale):
        M = np.zeros((5, 5), dtype=np.float64)
        M[1:, :] = rng.normal(0.0, 1.0, size=(4, 5))
        M /= np.linalg.norm(M) + 1e-12
        return M * scale

    s_c = float(rng.uniform(*cfg["sc_range"]))
    if cfg.get("sc_flip", False) and rng.random() < 0.5:
        s_c = -s_c
    k = float(rng.uniform(*cfg["k_range"]))

    if cfg.get("noncontractive", False):
        rot = np.zeros((5, 5), dtype=np.float64)
        t1 = rng.uniform(0.55, 0.90) * rng.choice([-1.0, 1.0])
        t2 = rng.uniform(0.35, 0.70) * rng.choice([-1.0, 1.0])
        rot[1, 2], rot[2, 1] = -t1, t1
        rot[3, 4], rot[4, 3] = -t2, t2
        U = random_orthonormal(rng, 4, 4)
        R = np.eye(5, dtype=np.float64)
        R[1:, 1:] = U
        rot = R @ rot @ R.T
        diag = np.zeros((5, 5), dtype=np.float64)
        diag[1, 1] = rng.uniform(0.10, 0.22)
        diag[2, 2] = rng.uniform(-0.22, -0.05)
        diag[3, 3] = rng.uniform(0.04, 0.14)
        diag[4, 4] = rng.uniform(-0.25, -0.08)
        A0 = 0.55 * rot + (R @ diag @ R.T) + rand_mat(0.20)
        A0[0, :] = 0.0
    else:
        A0 = rand_mat(rng.uniform(0.45, 0.70))
        for i in range(1, 5):
            A0[i, i] -= rng.uniform(0.10, 0.24)

    A1 = rand_mat(rng.uniform(0.20, 0.36))
    A2 = rand_mat(rng.uniform(0.0, cfg["a2_scale"]))

    u1 = np.zeros(5); u1[1:] = rng.normal(size=4); u1 /= np.linalg.norm(u1)
    v1 = rng.normal(size=5); v1 /= np.linalg.norm(v1)
    u2 = np.zeros(5); u2[1:] = rng.normal(size=4); u2 /= np.linalg.norm(u2)
    v2 = rng.normal(size=5); v2 /= np.linalg.norm(v2)
    A_tr = 0.78 * np.outer(u1, v1) + 0.42 * np.outer(u2, v2) + 0.20 * rand_mat(1.0)
    A_tr[0, :] = 0.0
    A_tr *= rng.uniform(0.48, 0.72) / (np.linalg.norm(A_tr) + 1e-12)

    s_grid = np.linspace(-1.0, 1.0, 201)
    g_grid = np.tanh(k * (s_grid - s_c))
    A_grid = (
        A0[None]
        + s_grid[:, None, None] * A1[None]
        + (s_grid ** 2)[:, None, None] * A2[None]
        + g_grid[:, None, None] * A_tr[None]
    )
    max_norm = float(np.max(np.linalg.norm(A_grid, axis=(1, 2))))
    if max_norm > 1.70:
        scale = 1.70 / max_norm
        A0 *= scale; A1 *= scale; A2 *= scale; A_tr *= scale

    return {"A0": A0, "A1": A1, "A2": A2, "A_tr": A_tr, "s_c": s_c, "k": k}


def eval_A(params, s):
    s = np.asarray(s, dtype=np.float64)
    g = np.tanh(params["k"] * (s - params["s_c"]))
    A = (
        params["A0"][None]
        + s[:, None, None] * params["A1"][None]
        + (s ** 2)[:, None, None] * params["A2"][None]
        + g[:, None, None] * params["A_tr"][None]
    )
    A[:, 0, :] = 0.0
    return A


def generate_panel(regime_idx: int, panel_idx: int, seed_offset: int = 0):
    _, cfg = REGIMES[regime_idx]
    rng = np.random.default_rng([MASTER_SEED + seed_offset, regime_idx, panel_idx])
    N, T, M, D, Q, K = 192, 5, 32, 5, 16, 20

    params = make_operator_params(rng, cfg)
    s_c = params["s_c"]

    extrap = cfg["extrap"]
    lo, hi = -1.0 + extrap, 1.0 - extrap
    mode = cfg["age_mode"]
    if mode == "uniform":
        age = rng.uniform(-1.0, 1.0, size=N)
    elif mode == "interior":
        age = rng.uniform(lo, hi, size=N)
    elif mode == "uneven":
        n1 = N // 3
        n2 = N // 3
        n3 = N - n1 - n2
        a1 = rng.uniform(lo, max(lo + 0.12, s_c - 0.12), size=n1)
        a2 = rng.uniform(min(hi - 0.12, s_c + 0.12), hi, size=n2)
        a3 = rng.uniform(lo, hi, size=n3)
        age = np.clip(np.concatenate([a1, a2, a3]), lo, hi)
    else:
        raise ValueError(mode)
    rng.shuffle(age)
    age = age.astype(np.float64)

    if cfg["days_mode"] == "regular":
        inner = np.array([0.45, 0.95, 1.45]) + rng.uniform(-0.08, 0.08, size=3)
        days = np.concatenate([[0.0], np.sort(inner), [2.0]]).astype(np.float64)
    else:
        inner = np.sort(rng.uniform(0.16, 1.84, size=3))
        while np.min(np.diff(np.concatenate([[0.0], inner, [2.0]]))) < 0.14:
            inner = np.sort(rng.uniform(0.16, 1.84, size=3))
        days = np.concatenate([[0.0], inner, [2.0]]).astype(np.float64)

    batch = np.zeros((N, T), dtype=np.int64)
    plate_offsets = [np.zeros((1, D), dtype=np.float64)]
    for t in range(1, T):
        P_t = int(rng.integers(cfg["n_plates"][0], cfg["n_plates"][1] + 1))
        if cfg["plate_bias"] > 0.0:
            logits = np.zeros((N, P_t), dtype=np.float64)
            centers = np.linspace(-0.8, 0.8, P_t)
            for p in range(P_t):
                logits[:, p] = -cfg["plate_bias"] * 2.0 * (age - centers[p]) ** 2
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            cdf = np.cumsum(probs, axis=1)
            u = rng.random(N)[:, None]
            b_t = np.clip((u > cdf).sum(axis=1).astype(np.int64), 0, P_t - 1)
            for p in range(P_t):
                if np.sum(b_t == p) < 16:
                    idx = rng.choice(N, size=16, replace=False)
                    b_t[idx] = p
        else:
            b_t = rng.integers(0, P_t, size=N, dtype=np.int64)
            for p in range(P_t):
                if np.sum(b_t == p) < 16:
                    b_t[p * 16:(p + 1) * 16] = p
            rng.shuffle(b_t)
        batch[:, t] = b_t
        offs = rng.normal(0.0, cfg["plate_shift"], size=(P_t, D))
        plate_offsets.append(offs)

    trend_v1 = rng.normal(size=D); trend_v1 /= np.linalg.norm(trend_v1)
    trend_v2 = rng.normal(size=D); trend_v2 /= np.linalg.norm(trend_v2)
    corr = cfg["mu_age_corr"]
    mu_std = cfg["mu_std"]
    mu0 = (
        corr * mu_std * (age[:, None] * trend_v1[None, :] + 0.4 * np.tanh(3.0 * (age - s_c))[:, None] * trend_v2[None, :])
        + math.sqrt(max(1.0 - 0.5 * corr ** 2, 0.3)) * rng.normal(0.0, mu_std, size=(N, D))
    )
    cell_std = cfg["cell_std"]
    base_U = random_orthonormal(rng, D, D)
    eig_scales = rng.uniform(0.7, 1.35, size=(N, D)) * cell_std

    # Batched matrix exponential for all (N, T) wells/visits at once
    A_wells = eval_A(params, age)  # (N, 5, 5)
    with torch.no_grad():
        A_t = torch.from_numpy(A_wells)[:, None, :, :] * torch.from_numpy(days)[None, :, None, None]
        Phi_all = torch.linalg.matrix_exp(A_t).numpy()  # (N, T, 5, 5)

    # Independent cell draws per (n, t, m)
    eps0 = rng.normal(size=(N, T, M, D))
    # Apply L_n = base_U * eig_scales[n][None, :] -> z0 = mu0[n] + (eps0 * eig_scales[n]) @ base_U.T
    z0_draws = mu0[:, None, None, :] + np.einsum("ntmd,nd,cd->ntmc", eps0, eig_scales, base_U)
    z_clean = np.einsum("ntij,ntmj->ntmi", Phi_all, z0_draws)
    cells = z_clean + rng.normal(0.0, cfg["assay_std"], size=(N, T, M, D))

    # Add plate offsets (t=0 offset is zero)
    for t in range(1, T):
        cells[:, t, :, :] += plate_offsets[t][batch[:, t]][:, None, :]

    # Individual cell outliers
    out_mask = rng.random((N, T, M)) < cfg["cell_out_p"]
    n_out = int(np.sum(out_mask))
    if n_out > 0:
        cells[out_mask] += rng.normal(0.0, cfg["cell_out_scale"], size=(n_out, D))

    # Whole-aliquot displacements (including at entry t=0; at most 1 per well)
    has_disp = rng.random(N) < (cfg["aliq_out_p"] * T)
    disp_wells = np.nonzero(has_disp)[0]
    if len(disp_wells) > 0:
        disp_ts = rng.integers(0, T, size=len(disp_wells))
        disp_vecs = rng.normal(0.0, cfg["aliq_out_scale"], size=(len(disp_wells), D))
        for w_idx, t_idx, vec in zip(disp_wells, disp_ts, disp_vecs):
            cells[w_idx, t_idx, :, :] += vec[None, :]

    q_base = np.linspace(-0.96, 0.96, Q) + rng.uniform(-0.03, 0.03, size=Q)
    q_base = np.clip(q_base, -1.0, 1.0)
    near_q = np.clip(s_c + rng.uniform(-0.14, 0.14, size=4), -1.0, 1.0)
    q_base[:4] = near_q
    if extrap > 0:
        q_base[4] = rng.uniform(-1.0, -1.0 + 0.45 * extrap)
        q_base[5] = rng.uniform(1.0 - 0.45 * extrap, 1.0)
    rng.shuffle(q_base)
    query = q_base.astype(np.float64)

    A_true = eval_A(params, query)
    mu_q = (
        corr * mu_std * (query[:, None] * trend_v1[None, :] + 0.4 * np.tanh(3.0 * (query - s_c))[:, None] * trend_v2[None, :])
        + math.sqrt(max(1.0 - 0.5 * corr ** 2, 0.3)) * rng.normal(0.0, mu_std, size=(Q, D))
    )
    eig_q = rng.uniform(0.7, 1.35, size=(Q, D)) * cell_std
    eps_q = rng.normal(size=(Q, K, D))
    z0_query = mu_q[:, None, :] + np.einsum("qkd,qd,cd->qkc", eps_q, eig_q, base_U)
    W = random_orthonormal(rng, 14, D)

    return {
        "age": age, "days": days, "batch": batch, "cells": cells, "query": query,
        "A_true": A_true, "z0_query": z0_query, "W": W, "s_c": s_c,
    }


def validate_output(arr: np.ndarray, dtype_str: str, shape: tuple, expected_q: int):
    if dtype_str != "float64":
        return f"dtype must be float64, got {dtype_str}"
    if tuple(shape) != (expected_q, 5, 5):
        return f"shape must be ({expected_q}, 5, 5), got {shape}"
    if not np.isfinite(arr).all():
        return "output contains NaN or Inf"
    if not bool((arr[:, 0, :] == 0.0).all()):
        max_row0 = float(np.max(np.abs(arr[:, 0, :])))
        return f"first row must be exact zero, max |A[:,0,:]|={max_row0:.3e}"
    max_norm = float(np.max(np.linalg.norm(arr, axis=(1, 2))))
    if max_norm > 2.0:
        return f"Frobenius norm exceeds 2.0: max={max_norm:.6f}"
    return None


def score_panel(dyn, mmd, A_pred, A_true, z0_query, W, query, s_c):
    Q, K, D = z0_query.shape
    t0 = torch.zeros((Q * K, 1, 1), dtype=torch.float64)
    ts = torch.tensor([0.62, 1.18, 1.76], dtype=torch.float64).view(1, 3, 1).expand(Q * K, 3, 1)

    A_p_t = torch.from_numpy(np.repeat(A_pred, K, axis=0)).unsqueeze(1)
    A_t_t = torch.from_numpy(np.repeat(A_true, K, axis=0)).unsqueeze(1)
    z0_t = torch.from_numpy(z0_query.reshape(Q * K, 1, D))

    with torch.no_grad():
        traj_p = dyn.decode_trajectory(A_p_t, z0_t, t0, ts).numpy().reshape(Q, K, 3, D, 2)
        traj_t = dyn.decode_trajectory(A_t_t, z0_t, t0, ts).numpy().reshape(Q, K, 3, D, 2)

        # 1. Early transport at day 0.62
        p_early = traj_p[:, :, 0, :, 0]
        r_early = traj_t[:, :, 0, :, 0]
        et_sum = 0.0
        for q in range(Q):
            cost = np.linalg.norm(p_early[q, :, None, :] - r_early[q, None, :, :], axis=-1)
            ri, ci = linear_sum_assignment(cost)
            et_sum += float(cost[ri, ci].mean())
        early_transport = et_sum / Q

        # 2. Late discrepancy at day 1.76
        p_late = torch.from_numpy(traj_p[:, :, 2, :, 0])
        r_late = torch.from_numpy(traj_t[:, :, 2, :, 0])
        late_disc = float(mmd(p_late, r_late).item())

        # 3. Transition velocity at day 1.18 (4 closest queries to s_c, tie-break smaller index)
        dists_sc = np.abs(query - s_c)
        order = sorted(range(Q), key=lambda q: (float(dists_sc[q]), q))[:4]
        vp = traj_p[order, :, 1, :, 1]
        vt = traj_t[order, :, 1, :, 1]
        trans_vel = float(np.sqrt(np.mean((vp - vt) ** 2)))

        # 4 & 5. Excess and Missing contribution at entry
        W_t = torch.from_numpy(W)
        C_p, _ = dyn.contributions(z0_t, A_p_t.squeeze(1), W_t)
        C_t, _ = dyn.contributions(z0_t, A_t_t.squeeze(1), W_t)
        C_p = C_p.numpy()
        C_t = C_t.numpy()
        mask = ~np.eye(14, dtype=bool)
        Cp_off = C_p[:, mask]
        Ct_off = C_t[:, mask]
        d_pos = np.maximum(Cp_off, 0.0) - np.maximum(Ct_off, 0.0)
        d_neg = np.maximum(-Cp_off, 0.0) - np.maximum(-Ct_off, 0.0)
        d_all = np.concatenate([d_pos, d_neg], axis=0)
        excess = float(np.sqrt(np.mean(np.maximum(d_all, 0.0) ** 2)))
        missing = float(np.sqrt(np.mean(np.maximum(-d_all, 0.0) ** 2)))

    return np.array([early_transport, late_disc, trans_vel, excess, missing], dtype=np.float64)


def load_verified_upstream(workspace: Path):
    """Load ONLY the SHA-256-verified Dynamics header and MMDLoss in the parent process."""
    mmd_bytes = (workspace / "lib/mmd.py").read_bytes()
    mmd_mod = types.ModuleType("_verified_mmd")
    exec(compile(mmd_bytes.decode("utf-8"), str(workspace / "lib/mmd.py"), "exec"), mmd_mod.__dict__)

    model_bytes = (workspace / "lib/model.py").read_bytes().replace(b"\r\n", b"\n")
    marker_idx = model_bytes.index(MODEL_HEADER_MARKER) + len(MODEL_HEADER_MARKER)
    prefix_bytes = model_bytes[:marker_idx]
    dyn_mod = types.ModuleType("_verified_dynamics")
    exec(compile(prefix_bytes.decode("utf-8"), "<verified_dynamics>", "exec"), dyn_mod.__dict__)
    return dyn_mod.Dynamics(), mmd_mod.MMDLoss(sigma=1.0, eps=1e-8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--tmp-dir", required=True)
    args = parser.parse_args()

    t_start = time.monotonic()
    workspace = Path(args.workspace)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    worker_script = str(Path(__file__).resolve().parent / "worker.py")

    cases = []
    families = {}

    def record_case(family: str, name: str, passed: bool, detail: str = "", metrics=None):
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    # --- Family F00: Integrity & Contract ---
    integrity_ok = True
    bad_files = []
    for rel, exp_sha in EXPECTED_SHA256.items():
        p = workspace / rel
        if not p.is_file():
            bad_files.append(f"{rel}:missing")
            integrity_ok = False
        else:
            got = sha256_bytes(p.read_bytes())
            if got != exp_sha:
                bad_files.append(f"{rel}:sha_mismatch({got[:12]})")
                integrity_ok = False
    record_case(
        "F00_integrity_and_contract",
        "integrity_supplied_files",
        integrity_ok,
        "ok" if integrity_ok else "; ".join(bad_files),
    )

    model_path = workspace / "lib/model.py"
    header_ok = False
    header_detail = ""
    if not model_path.is_file():
        header_detail = "lib/model.py missing"
    else:
        raw_model = model_path.read_bytes().replace(b"\r\n", b"\n")
        pos = raw_model.find(MODEL_HEADER_MARKER)
        if pos < 0:
            header_detail = "missing '# Editable encoder below' marker"
        else:
            prefix = raw_model[:pos + len(MODEL_HEADER_MARKER)]
            got_sha = sha256_bytes(prefix)
            if got_sha == EXPECTED_MODEL_PREFIX_SHA256:
                header_ok = True
                header_detail = "ok"
            else:
                header_detail = f"prefix sha mismatch ({got_sha[:12]})"
    record_case("F00_integrity_and_contract", "integrity_model_header", header_ok, header_detail)

    worker = PersistentWorker(str(workspace), worker_script)
    worker_started = False
    dyn = None
    mmd = None
    regime_means = []
    regime_details = {}
    pooled_vec = None
    aborted_reason = None

    try:
        if not (integrity_ok and header_ok):
            aborted_reason = "Supplied file or model header integrity check failed"
            record_case("F00_integrity_and_contract", "inheritance_and_interface", False, aborted_reason)
        else:
            dyn, mmd = load_verified_upstream(workspace)
            try:
                worker.start()
                worker_started = True
                ok_sub, ok_call = worker.check_interface()
                record_case(
                    "F00_integrity_and_contract",
                    "inheritance_and_interface",
                    ok_sub and ok_call,
                    f"issubclass(Encoder, Dynamics)={ok_sub}, callable(encode)={ok_call}",
                )
                if not (ok_sub and ok_call):
                    aborted_reason = "Encoder does not subclass Dynamics or lacks encode()"
            except Exception as exc:
                aborted_reason = f"Worker startup/check failed: {exc}"
                record_case("F00_integrity_and_contract", "inheritance_and_interface", False, aborted_reason)

        # --- Family F01: Invariants, Determinism & Edge Cases ---
        if aborted_reason is None:
            try:
                edge_pan = generate_panel(0, 0, seed_offset=9001)
                A1, dt1, sh1 = worker.run_panel(
                    edge_pan["age"], edge_pan["days"], edge_pan["batch"], edge_pan["cells"], edge_pan["query"]
                )
                err1 = validate_output(A1, dt1, sh1, 16)
                A2, dt2, sh2 = worker.run_panel(
                    edge_pan["age"], edge_pan["days"], edge_pan["batch"], edge_pan["cells"], edge_pan["query"]
                )
                err2 = validate_output(A2, dt2, sh2, 16)
                if err1 or err2:
                    record_case("F01_invariants_determinism_and_edges", "determinism_check", False, f"{err1 or err2}")
                else:
                    max_diff = float(np.max(np.abs(A1 - A2)))
                    record_case(
                        "F01_invariants_determinism_and_edges",
                        "determinism_check",
                        max_diff <= 1e-10,
                        f"max_abs_diff={max_diff:.3e}",
                    )

                # Edge: single plate on visit 1, 5 plates on visit 2, boundary & duplicate queries
                edge2 = generate_panel(5, 1, seed_offset=9002)
                edge2["batch"][:, 1] = 0  # P=1 on visit 1
                q_edge = edge2["query"].copy()
                q_edge[0] = -1.0
                q_edge[1] = 1.0
                q_edge[2] = 0.0
                q_edge[3] = 0.0
                Ae, dte, she = worker.run_panel(
                    edge2["age"], edge2["days"], edge2["batch"], edge2["cells"], q_edge
                )
                erre = validate_output(Ae, dte, she, 16)
                if erre:
                    record_case("F01_invariants_determinism_and_edges", "edge_single_plate_and_extreme_queries", False, erre)
                else:
                    dup_diff = float(np.max(np.abs(Ae[2] - Ae[3])))
                    record_case(
                        "F01_invariants_determinism_and_edges",
                        "edge_single_plate_and_extreme_queries",
                        dup_diff <= 1e-9,
                        f"duplicate_query_diff={dup_diff:.3e}",
                    )

                # Edge: reversed query order consistency
                A_rev, dtr, shr = worker.run_panel(
                    edge_pan["age"], edge_pan["days"], edge_pan["batch"], edge_pan["cells"], edge_pan["query"][::-1]
                )
                errr = validate_output(A_rev, dtr, shr, 16)
                if err1 or errr:
                    record_case("F01_invariants_determinism_and_edges", "edge_query_order_consistency", False, f"{err1 or errr}")
                else:
                    rev_diff = float(np.max(np.abs(A_rev - A1[::-1])))
                    record_case(
                        "F01_invariants_determinism_and_edges",
                        "edge_query_order_consistency",
                        rev_diff <= 1e-9,
                        f"rev_max_diff={rev_diff:.3e}",
                    )

                # Edge: permuted well order consistency (age in arbitrary order)
                perm_rng = np.random.default_rng(MASTER_SEED + 9003)
                perm = perm_rng.permutation(len(edge_pan["age"]))
                A_perm, dtp, shp = worker.run_panel(
                    edge_pan["age"][perm],
                    edge_pan["days"],
                    edge_pan["batch"][perm],
                    edge_pan["cells"][perm],
                    edge_pan["query"],
                )
                errp = validate_output(A_perm, dtp, shp, 16)
                if err1 or errp:
                    record_case("F01_invariants_determinism_and_edges", "edge_well_permutation_consistency", False, f"{err1 or errp}")
                else:
                    perm_diff = float(np.mean(np.linalg.norm(A_perm - A1, axis=(1, 2))))
                    record_case(
                        "F01_invariants_determinism_and_edges",
                        "edge_well_permutation_consistency",
                        perm_diff <= 0.08,
                        f"mean_frob_diff={perm_diff:.4e}",
                    )
            except Exception as exc:
                aborted_reason = f"Edge/invariant check exception: {exc}"
                record_case("F01_invariants_determinism_and_edges", "edge_suite_execution", False, aborted_reason)

        # --- Families R01..R12: 12 Regimes x 32 Independent Panels ---
        if aborted_reason is None:
            for r_idx, (r_name, _) in enumerate(REGIMES):
                panel_scores = []
                invariant_failures = []
                runtime_exceeded = False
                for p_idx in range(PANELS_PER_REGIME):
                    elapsed = time.monotonic() - t_start
                    if elapsed > MAX_RUNTIME_SEC - 2.0:
                        runtime_exceeded = True
                        invariant_failures.append(f"panel_{p_idx}:budget_exceeded({elapsed:.1f}s)")
                        break
                    pan = generate_panel(r_idx, p_idx)
                    try:
                        A_pred, dt_str, sh = worker.run_panel(
                            pan["age"], pan["days"], pan["batch"], pan["cells"], pan["query"]
                        )
                    except Exception as exc:
                        invariant_failures.append(f"panel_{p_idx}:exec_error({str(exc)[:120]})")
                        aborted_reason = f"Worker failed on {r_name} panel {p_idx}: {exc}"
                        break

                    val_err = validate_output(A_pred, dt_str, sh, 16)
                    if val_err is not None:
                        invariant_failures.append(f"panel_{p_idx}:{val_err}")
                        continue

                    sc = score_panel(dyn, mmd, A_pred, pan["A_true"], pan["z0_query"], pan["W"], pan["query"], pan["s_c"])
                    panel_scores.append(sc)

                inv_ok = (len(invariant_failures) == 0) and (len(panel_scores) == PANELS_PER_REGIME)
                record_case(
                    r_name,
                    f"{r_name}_invariants_32_panels",
                    inv_ok,
                    "all 32 panels valid" if inv_ok else "; ".join(invariant_failures[:5]),
                )

                if len(panel_scores) == PANELS_PER_REGIME:
                    rmean = np.mean(panel_scores, axis=0)
                    regime_means.append(rmean)
                    regime_details[r_name] = {m: float(rmean[i]) for i, m in enumerate(METRIC_NAMES)}
                    checks = {
                        METRIC_NAMES[i]: bool(rmean[i] <= REGIME_LIMITS[i])
                        for i in range(len(METRIC_NAMES))
                    }
                    all_m_ok = all(checks.values())
                    detail_str = ", ".join(
                        f"{METRIC_NAMES[i]}={rmean[i]:.6f}/{REGIME_LIMITS[i]:.6f}"
                        for i in range(len(METRIC_NAMES))
                    )
                    record_case(r_name, f"{r_name}_sla_limits", all_m_ok, detail_str, metrics=regime_details[r_name])
                else:
                    record_case(r_name, f"{r_name}_sla_limits", False, "incomplete panels")

                if aborted_reason is not None or runtime_exceeded:
                    # Mark remaining regimes failed cleanly
                    for rem_idx in range(r_idx + 1, len(REGIMES)):
                        rem_name = REGIMES[rem_idx][0]
                        record_case(rem_name, f"{rem_name}_invariants_32_panels", False, "skipped after abort/timeout")
                        record_case(rem_name, f"{rem_name}_sla_limits", False, "skipped after abort/timeout")
                    break

        # --- Family F14: Pooled & Resource Gates ---
        if len(regime_means) == len(REGIMES):
            pooled_vec = np.mean(regime_means, axis=0)
            pooled_dict = {METRIC_NAMES[i]: float(pooled_vec[i]) for i in range(len(METRIC_NAMES))}
            pooled_ok = bool(np.all(pooled_vec <= POOLED_LIMITS))
            p_detail = ", ".join(
                f"{METRIC_NAMES[i]}={pooled_vec[i]:.6f}/{POOLED_LIMITS[i]:.6f}"
                for i in range(len(METRIC_NAMES))
            )
            record_case("F14_pooled_and_resource_gates", "pooled_5_metrics", pooled_ok, p_detail, metrics=pooled_dict)
        else:
            record_case("F14_pooled_and_resource_gates", "pooled_5_metrics", False, f"only {len(regime_means)}/12 regimes completed")

        parent_hwm_mib = get_vmhwm_kib() / 1024.0
        worker_hwm_mib = worker.max_worker_hwm_kib / 1024.0
        total_hwm_mib = parent_hwm_mib + worker_hwm_mib
        record_case(
            "F14_pooled_and_resource_gates",
            "memory_budget_3gib",
            total_hwm_mib <= MAX_MEMORY_MIB,
            f"parent={parent_hwm_mib:.1f}MiB + worker={worker_hwm_mib:.1f}MiB = {total_hwm_mib:.1f}MiB <= {MAX_MEMORY_MIB:.1f}MiB",
        )

        elapsed_total = time.monotonic() - t_start
        record_case(
            "F14_pooled_and_resource_gates",
            "runtime_budget_600s",
            elapsed_total <= MAX_RUNTIME_SEC,
            f"elapsed={elapsed_total:.2f}s <= {MAX_RUNTIME_SEC:.1f}s",
        )
    finally:
        if worker_started:
            worker.close()

    total_c = len(cases)
    pass_c = sum(1 for c in cases if c["passed"])
    fail_c = total_c - pass_c
    reward = 1.0 if (total_c > 0 and fail_c == 0) else 0.0

    results = {
        "counts": {"total": total_c, "pass": pass_c, "fail": fail_c},
        "reward": reward,
        "families": families,
        "pooled_metrics": (
            {METRIC_NAMES[i]: float(pooled_vec[i]) for i in range(len(METRIC_NAMES))}
            if pooled_vec is not None else None
        ),
        "pooled_limits": {METRIC_NAMES[i]: float(POOLED_LIMITS[i]) for i in range(len(METRIC_NAMES))},
        "regime_limits": {METRIC_NAMES[i]: float(REGIME_LIMITS[i]) for i in range(len(METRIC_NAMES))},
        "regime_metrics": regime_details,
        "resource_usage": {
            "elapsed_sec": round(time.monotonic() - t_start, 3),
            "parent_vmhwm_mib": round(get_vmhwm_kib() / 1024.0, 2),
            "worker_vmhwm_mib": round(worker.max_worker_hwm_kib / 1024.0, 2),
        },
        "cases": cases,
    }

    (log_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (log_dir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")

    print(
        f"[VERIFIER] reward={reward:.1f} pass={pass_c}/{total_c} fail={fail_c} "
        f"elapsed={results['resource_usage']['elapsed_sec']:.2f}s "
        f"mem={results['resource_usage']['parent_vmhwm_mib'] + results['resource_usage']['worker_vmhwm_mib']:.1f}MiB",
        flush=True,
    )
    if pooled_vec is not None:
        headroom = (1.0 - pooled_vec / POOLED_LIMITS) * 100.0
        print(
            "[VERIFIER] pooled: "
            + ", ".join(f"{METRIC_NAMES[i]}={pooled_vec[i]:.6f} (lim={POOLED_LIMITS[i]:.6f}, hr={headroom[i]:+.1f}%)" for i in range(5)),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
