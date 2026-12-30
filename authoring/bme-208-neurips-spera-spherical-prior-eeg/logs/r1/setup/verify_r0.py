"""Independent hidden verifier for split-bank scalp EEG recovery."""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import resource
import shutil
import sys
import tempfile
import time
import traceback

import numpy as np
import torch


WORKSPACE = pathlib.Path("/workspace")
EEG_DIR = WORKSPACE / "eeg"
LOGS_DIR = pathlib.Path("/logs/verifier")

# Exact SHA-256 digests of the fixed public package files and fixed prefixes up to '# BEGIN EXTENSION\n'.
FIXED_FILES = {
    "__init__.py": ("01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b", 1),
    "config.py": ("5500eaae61dd458f7d5e7abb9214ddd9eef7cb95f4809422d7f1394d09571acc", 1233),
    "layers.py": ("422669e86e08b1ea3891b5a4acddec295ac57d9e626f0ccfb98b46a65e8de331", 7015),
    "views.py": ("45be2235451fb4441d90e1c2180ee251a2997d11548432375ac10fbc3bead894", 2457),
}
FIXED_PREFIXES = {
    "spatial.py": ("93d08abfd4585048334f21cd2f411946b475bf4e188cde5371f9aaaeb3fcb242", 4305),
    "encoder.py": ("7587ebc832c4b3707e72d899d369e1948bac20329edbac9216977c8f87864844", 19204),
}
SUPPLIED_FILES = list(FIXED_FILES.keys()) + list(FIXED_PREFIXES.keys())
MAX_MODULE_BYTES = 1024 * 1024  # 1 MiB
MAX_RSS_KIB = 3 * 1024 * 1024   # 3 GiB

POOLED_CEILINGS = {
    "voltage": 0.500,
    "latent": 0.335,
    "relation": 0.246,
    "power": 0.700,
    "clock": 0.202,
    "contact": 0.700,
}
REGIME_CEILINGS = {
    "voltage": 0.610,
    "latent": 0.412,
    "relation": 0.296,
    "power": 0.761,
    "clock": 0.510,
    "contact": 0.822,
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def module_state_digest(mod: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, param in sorted(mod.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(param.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def record_digest(record: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(record.keys()):
        arr = np.ascontiguousarray(record[k])
        h.update(k.encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def check_fixed_integrity() -> tuple[bool, list[dict]]:
    cases = []
    all_ok = True
    for fn, (exp_hash, exp_len) in FIXED_FILES.items():
        p = EEG_DIR / fn
        if not p.is_file():
            all_ok = False
            cases.append({"name": f"integrity.fixed.{fn}", "passed": False, "detail": "missing file"})
            continue
        raw = p.read_bytes()
        ok = (len(raw) == exp_len) and (sha256_bytes(raw) == exp_hash)
        if not ok:
            all_ok = False
        cases.append({
            "name": f"integrity.fixed.{fn}",
            "passed": ok,
            "detail": "ok" if ok else f"mismatch len={len(raw)} sha={sha256_bytes(raw)[:12]}",
        })

    for fn, (exp_hash, exp_len) in FIXED_PREFIXES.items():
        p = EEG_DIR / fn
        if not p.is_file():
            all_ok = False
            cases.append({"name": f"integrity.prefix.{fn}", "passed": False, "detail": "missing file"})
            continue
        raw = p.read_bytes()
        size_ok = len(raw) < MAX_MODULE_BYTES
        prefix_ok = (len(raw) >= exp_len) and (sha256_bytes(raw[:exp_len]) == exp_hash)
        ok = size_ok and prefix_ok
        if not ok:
            all_ok = False
        detail = "ok"
        if not size_ok:
            detail = f"exceeds 1 MiB: {len(raw)} bytes"
        elif not prefix_ok:
            detail = "fixed prefix above # BEGIN EXTENSION modified"
        cases.append({"name": f"integrity.prefix.{fn}", "passed": ok, "detail": detail})

    return all_ok, cases


def load_independent_reference(tmp_dir: pathlib.Path):
    """Build an isolated read-only import of the verified fixed portions of eeg."""
    pkg_dir = tmp_dir / "_ref_eeg"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    for fn in FIXED_FILES:
        shutil.copyfile(EEG_DIR / fn, pkg_dir / fn)
    for fn, (_, exp_len) in FIXED_PREFIXES.items():
        raw = (EEG_DIR / fn).read_bytes()[:exp_len]
        (pkg_dir / fn).write_bytes(raw + b"    pass\n")
    sys.path.insert(0, str(tmp_dir))
    import _ref_eeg.config as ref_config
    import _ref_eeg.spatial as ref_spatial
    import _ref_eeg.views as ref_views
    return ref_config, ref_spatial, ref_views


def reference_lead_field(ref_config, ref_spatial, coeff: np.ndarray, xyz: np.ndarray, poles: np.ndarray) -> np.ndarray:
    kernel = ref_spatial.PairwiseLegendreBias(ref_config.EEGModelConfig()).requires_grad_(False)
    kernel.coeff.copy_(torch.tensor(coeff, dtype=kernel.coeff.dtype))
    C = xyz.shape[0]
    joint = np.concatenate([xyz, poles], axis=0)[None, :, :]
    with torch.no_grad():
        resp = kernel(torch.tensor(joint, dtype=torch.float32))[0, :C, C:].cpu().numpy().astype(np.float64)
    mean = resp.mean(axis=0, keepdims=True)
    std = resp.std(axis=0, keepdims=True)
    assert np.all(std > 1e-3), f"Degenerate lead_field column std: {std}"
    return (resp - mean) / std


# --- Independent Synthetic Hidden Workload Generator (Strictly per CONTRACT.md) ---

def sample_scalp_coords(rng: np.random.Generator, C: int) -> np.ndarray:
    idx = np.arange(C, dtype=np.float64) + 0.5
    z = -0.25 + 1.23 * (1.0 - idx / C)
    r = np.sqrt(np.maximum(1.0 - z * z, 1e-6))
    phi = np.pi * (3.0 - np.sqrt(5.0)) * np.arange(C) + rng.uniform(0.0, 2.0 * np.pi)
    xyz = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1)
    xyz += rng.normal(0.0, 0.08, size=xyz.shape)
    xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
    return xyz[rng.permutation(C)].astype(np.float64)


def sample_poles(rng: np.random.Generator, K: int) -> np.ndarray:
    idx = np.arange(K, dtype=np.float64) + 0.5
    z = -0.15 + 1.12 * (1.0 - idx / K)
    r = np.sqrt(np.maximum(1.0 - z * z, 1e-6))
    phi = np.pi * (3.0 - np.sqrt(5.0)) * np.arange(K) + rng.uniform(0.0, 2.0 * np.pi)
    poles = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1)
    poles += rng.normal(0.0, 0.12, size=poles.shape)
    poles /= np.linalg.norm(poles, axis=1, keepdims=True)
    return poles[rng.permutation(K)].astype(np.float64)


def make_ocular_maps(rng: np.random.Generator, xyz: np.ndarray) -> np.ndarray:
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    front = np.exp(1.8 * y)
    veog = front * (0.7 + 0.6 * z) + rng.normal(0.0, 0.05, size=len(xyz))
    heog = front * x + rng.normal(0.0, 0.05, size=len(xyz))
    oc = np.stack([veog, heog], axis=-1)
    oc = (oc - oc.mean(axis=0, keepdims=True)) / oc.std(axis=0, keepdims=True)
    return oc.astype(np.float64)


def make_tree_leads(rng: np.random.Generator, C: int, M: int, allowed_sites: np.ndarray, style: str = "alt_chain") -> np.ndarray:
    chosen = rng.choice(allowed_sites, size=M + 1, replace=False)
    M0 = M // 2
    if style == "alt_chain":
        even_edges = [(chosen[i], chosen[i + 1]) for i in range(0, M, 2)]
        odd_edges = [(chosen[i], chosen[i + 1]) for i in range(1, M, 2)]
        if len(even_edges) >= M0:
            bank0 = even_edges[:M0]
            bank1 = even_edges[M0:] + odd_edges
        else:
            bank0 = even_edges + odd_edges[: M0 - len(even_edges)]
            bank1 = odd_edges[M0 - len(even_edges) :]
        rng.shuffle(bank0)
        rng.shuffle(bank1)
        edges = bank0 + bank1
    elif style == "split_hub":
        hub = chosen[0]
        bank0, bank1 = [], []
        M1 = M - M0
        for i in range(1, M + 1):
            e = (hub, chosen[i]) if i <= max(4, M - 1) else (chosen[rng.integers(1, i)], chosen[i])
            if len(bank0) < M0 and (len(bank0) <= len(bank1) or len(bank1) >= M1):
                bank0.append(e)
            else:
                bank1.append(e)
        rng.shuffle(bank0)
        rng.shuffle(bank1)
        edges = bank0 + bank1
    else:
        edges = [(chosen[rng.integers(0, i)], chosen[i]) for i in range(1, M + 1)]
        rng.shuffle(edges)

    inc = np.zeros((M, C), dtype=np.float64)
    for m, (u, v) in enumerate(edges):
        if rng.random() < 0.5:
            inc[m, u] = 1.0
            inc[m, v] = -1.0
        else:
            inc[m, u] = -1.0
            inc[m, v] = 1.0
    return inc


def make_regimes():
    def coeff_smooth(rng):
        c = np.array([0.0, 0.90, 0.65, 0.40, 0.22, 0.10, 0.04, 0.01, 0.0])
        return (c + rng.normal(0.0, 0.04, size=9)).astype(np.float64)

    def coeff_sharp(rng):
        c = np.array([0.0, 0.60, 0.55, 0.48, 0.38, 0.28, 0.20, 0.14, 0.09])
        return (c + rng.normal(0.0, 0.05, size=9)).astype(np.float64)

    def coeff_mixed(rng):
        c = np.array([0.0, 0.85, 0.50, 0.35, -0.15, 0.18, -0.08, 0.06, -0.04])
        return (c + rng.normal(0.0, 0.04, size=9)).astype(np.float64)

    def amp_balanced(scale_n=1.0, scale_o=0.95, mod=0.14):
        def fn(rng, B, K):
            base_n = rng.uniform(0.75, 1.25, size=K)
            base_n = base_n / np.sqrt(np.sum(base_n ** 2)) * scale_n
            a = np.zeros((B, K + 2), dtype=np.float64)
            for k in range(K):
                a[:, k] = base_n[k] * np.exp(rng.normal(0.0, mod, size=B))
            for j in range(2):
                a[:, K + j] = scale_o * rng.uniform(0.75, 1.25) * np.exp(rng.normal(0.0, mod, size=B))
            return a
        return fn

    def sigma_split(lo0, hi0, lo1, hi1):
        def fn(rng, B, M):
            M0 = M // 2
            s = np.zeros((B, M), dtype=np.float64)
            s[:, :M0] = rng.uniform(lo0, hi0, size=(B, M0))
            s[:, M0:] = rng.uniform(lo1, hi1, size=(B, M - M0))
            return s
        return fn

    def target_all(rng, C, P, absent, xyz):
        return np.ones((C, P), dtype=bool)

    def target_absent_heavy(rng, C, P, absent, xyz):
        m = np.zeros((C, P), dtype=bool)
        m[absent, :] = True
        extra = rng.choice(C, size=max(2, C // 3), replace=False)
        m[extra, :] = True
        return m

    def target_sparse(frac=0.45):
        def fn(rng, C, P, absent, xyz):
            m = rng.random((C, P)) < frac
            if m.sum() < 4:
                m.ravel()[:4] = True
            return m
        return fn

    def target_frontal(rng, C, P, absent, xyz):
        m = np.zeros((C, P), dtype=bool)
        order = np.argsort(-xyz[:, 1])
        m[order[: max(4, C // 2)], :] = True
        return m

    return [
        ("R01_nominal_splitbank", dict(
            C=16, K=6, M=6, P=2, L=20, g=5,
            coeff_fn=coeff_smooth,
            freq_neural_fn=lambda rng, K: np.sort(rng.uniform(1.5, 18.0, size=K)),
            freq_ocular_fn=lambda rng: rng.uniform(0.6, 2.2, size=2),
            decay_neural_fn=lambda rng, K: rng.uniform(0.945, 0.980, size=K),
            decay_ocular_fn=lambda rng: rng.uniform(0.96, 0.985, size=2),
            amp_fn=amp_balanced(1.0, 0.95, 0.14),
            sigma_fn=sigma_split(0.15, 0.22, 0.26, 0.36),
            fault=[0.55, 1.85, 0.88],
            rewire_every=2, tree_style="alt_chain", n_absent=2,
            target_fn=target_all,
        )),
        ("R02_ocular_overlap", dict(
            C=18, K=6, M=7, P=2, L=20, g=5,
            coeff_fn=coeff_smooth,
            freq_neural_fn=lambda rng, K: np.sort(np.concatenate([rng.uniform(1.2, 3.8, size=3), rng.uniform(5.5, 18.0, size=K - 3)])),
            freq_ocular_fn=lambda rng: rng.uniform(1.2, 3.6, size=2),
            decay_neural_fn=lambda rng, K: rng.uniform(0.945, 0.980, size=K),
            decay_ocular_fn=lambda rng: rng.uniform(0.95, 0.98, size=2),
            amp_fn=amp_balanced(1.0, 2.2, 0.16),
            sigma_fn=sigma_split(0.15, 0.22, 0.26, 0.36),
            fault=[0.52, 1.80, 0.86],
            rewire_every=2, tree_style="alt_chain", n_absent=2,
            target_fn=target_frontal,
        )),
        ("R03_absent_extrap", dict(
            C=22, K=6, M=7, P=2, L=20, g=5,
            coeff_fn=coeff_mixed,
            freq_neural_fn=lambda rng, K: np.sort(rng.uniform(2.0, 18.0, size=K)),
            freq_ocular_fn=lambda rng: rng.uniform(0.7, 2.0, size=2),
            decay_neural_fn=lambda rng, K: rng.uniform(0.945, 0.980, size=K),
            decay_ocular_fn=lambda rng: rng.uniform(0.96, 0.985, size=2),
            amp_fn=amp_balanced(1.0, 0.95, 0.12),
            sigma_fn=sigma_split(0.15, 0.22, 0.26, 0.36),
            fault=[0.48, 1.25, 0.86],
            rewire_every=2, tree_style="alt_chain", n_absent=7,
            target_fn=target_absent_heavy,
        )),
        ("R04_dynamic_rewire", dict(
            C=20, K=7, M=7, P=3, L=20, g=5,
            coeff_fn=coeff_smooth,
            freq_neural_fn=lambda rng, K: np.sort(rng.uniform(1.8, 18.0, size=K)),
            freq_ocular_fn=lambda rng: rng.uniform(0.8, 2.2, size=2),
            decay_neural_fn=lambda rng, K: rng.uniform(0.945, 0.980, size=K),
            decay_ocular_fn=lambda rng: rng.uniform(0.96, 0.985, size=2),
            amp_fn=amp_balanced(1.0, 1.0, 0.15),
            sigma_fn=sigma_split(0.15, 0.22, 0.26, 0.36),
            fault=[0.55, 1.90, 0.88],
            rewire_every=1, tree_style="alt_chain", n_absent=2,
            target_fn=target_sparse(0.5),
        )),
        ("R05_wide_clock_gap", dict(
            C=14, K=5, M=6, P=2, L=25, g=10,
            coeff_fn=coeff_smooth,
            freq_neural_fn=lambda rng, K: np.sort(rng.uniform(1.5, 15.0, size=K)),
            freq_ocular_fn=lambda rng: rng.uniform(0.8, 2.2, size=2),
            decay_neural_fn=lambda rng, K: rng.uniform(0.95, 0.982, size=K),
            decay_ocular_fn=lambda rng: rng.uniform(0.96, 0.985, size=2),
            amp_fn=amp_balanced(1.0, 0.95, 0.12),
            sigma_fn=sigma_split(0.16, 0.24, 0.30, 0.42),
            fault=[0.60, 2.20, 0.88],
            rewire_every=2, tree_style="alt_chain", n_absent=1,
            target_fn=target_all,
        )),
        ("R06_short_gate_p1", dict(
            C=14, K=5, M=6, P=1, L=10, g=4,
            coeff_fn=coeff_smooth,
            freq_neural_fn=lambda rng, K: np.sort(rng.uniform(3.0, 24.0, size=K)),
            freq_ocular_fn=lambda rng: rng.uniform(1.0, 2.6, size=2),
            decay_neural_fn=lambda rng, K: rng.uniform(0.945, 0.980, size=K),
            decay_ocular_fn=lambda rng: rng.uniform(0.96, 0.985, size=2),
            amp_fn=amp_balanced(1.0, 0.95, 0.12),
            sigma_fn=sigma_split(0.16, 0.23, 0.28, 0.40),
            fault=[0.60, 2.10, 0.86],
            rewire_every=2, tree_style="alt_chain", n_absent=1,
            target_fn=target_all,
        )),
        ("R07_severe_bridge_fault", dict(
            C=14, K=5, M=5, P=2, L=16, g=6,
            coeff_fn=coeff_smooth,
            freq_neural_fn=lambda rng, K: np.sort(rng.uniform(1.5, 16.0, size=K)),
            freq_ocular_fn=lambda rng: rng.uniform(0.8, 2.0, size=2),
            decay_neural_fn=lambda rng, K: rng.uniform(0.945, 0.980, size=K),
            decay_ocular_fn=lambda rng: rng.uniform(0.96, 0.985, size=2),
            amp_fn=amp_balanced(1.0, 0.90, 0.12),
            sigma_fn=sigma_split(0.15, 0.22, 0.26, 0.36),
            fault=[0.75, 2.80, 0.91],
            rewire_every=2, tree_style="alt_chain", n_absent=2,
            target_fn=target_all,
        )),
        ("R08_subtle_persistent", dict(
            C=16, K=5, M=7, P=2, L=20, g=5,
            coeff_fn=coeff_smooth,
            freq_neural_fn=lambda rng, K: np.sort(rng.uniform(2.0, 18.0, size=K)),
            freq_ocular_fn=lambda rng: rng.uniform(0.8, 2.0, size=2),
            decay_neural_fn=lambda rng, K: rng.uniform(0.945, 0.980, size=K),
            decay_ocular_fn=lambda rng: rng.uniform(0.96, 0.985, size=2),
            amp_fn=amp_balanced(1.0, 0.90, 0.10),
            sigma_fn=sigma_split(0.16, 0.23, 0.25, 0.34),
            fault=[0.52, 0.78, 0.94],
            rewire_every=3, tree_style="alt_chain", n_absent=1,
            target_fn=target_all,
        )),
        ("R09_nonstat_bursts", dict(
            C=18, K=7, M=8, P=3, L=20, g=5,
            coeff_fn=coeff_mixed,
            freq_neural_fn=lambda rng, K: np.sort(rng.uniform(1.8, 20.0, size=K)),
            freq_ocular_fn=lambda rng: rng.uniform(0.8, 2.2, size=2),
            decay_neural_fn=lambda rng, K: rng.uniform(0.945, 0.980, size=K),
            decay_ocular_fn=lambda rng: rng.uniform(0.96, 0.985, size=2),
            amp_fn=amp_balanced(1.0, 1.0, 0.45),
            sigma_fn=sigma_split(0.16, 0.23, 0.26, 0.36),
            fault=[0.55, 1.95, 0.88],
            rewire_every=2, tree_style="alt_chain", n_absent=2,
            target_fn=target_sparse(0.6),
        )),
        ("R10_low_snr_hetero", dict(
            C=14, K=5, M=7, P=2, L=20, g=5,
            coeff_fn=coeff_smooth,
            freq_neural_fn=lambda rng, K: np.sort(rng.uniform(1.5, 16.0, size=K)),
            freq_ocular_fn=lambda rng: rng.uniform(0.8, 2.0, size=2),
            decay_neural_fn=lambda rng, K: rng.uniform(0.95, 0.982, size=K),
            decay_ocular_fn=lambda rng: rng.uniform(0.96, 0.985, size=2),
            amp_fn=amp_balanced(1.0, 0.95, 0.12),
            sigma_fn=sigma_split(0.22, 0.36, 0.34, 0.52),
            fault=[0.52, 1.75, 0.88],
            rewire_every=2, tree_style="alt_chain", n_absent=2,
            target_fn=target_all,
        )),
        ("R11_high_dim_sharp", dict(
            C=32, K=10, M=10, P=2, L=20, g=3,
            coeff_fn=coeff_sharp,
            freq_neural_fn=lambda rng, K: np.sort(rng.uniform(2.0, 22.0, size=K)),
            freq_ocular_fn=lambda rng: rng.uniform(0.8, 2.2, size=2),
            decay_neural_fn=lambda rng, K: rng.uniform(0.95, 0.980, size=K),
            decay_ocular_fn=lambda rng: rng.uniform(0.96, 0.985, size=2),
            amp_fn=amp_balanced(1.0, 0.95, 0.14),
            sigma_fn=sigma_split(0.14, 0.20, 0.24, 0.32),
            fault=[0.52, 1.85, 0.88],
            rewire_every=1, tree_style="alt_chain", n_absent=6,
            target_fn=target_sparse(0.45),
        )),
        ("R12_long_compact_minM", dict(
            C=10, K=4, M=4, P=6, L=25, g=7,
            coeff_fn=coeff_mixed,
            freq_neural_fn=lambda rng, K: np.sort(rng.uniform(1.5, 16.0, size=K)),
            freq_ocular_fn=lambda rng: rng.uniform(0.8, 2.2, size=2),
            decay_neural_fn=lambda rng, K: rng.uniform(0.95, 0.982, size=K),
            decay_ocular_fn=lambda rng: rng.uniform(0.96, 0.985, size=2),
            amp_fn=amp_balanced(1.0, 1.0, 0.20),
            sigma_fn=sigma_split(0.15, 0.22, 0.28, 0.38),
            fault=[0.65, 2.30, 0.90],
            rewire_every=1, tree_style="alt_chain", n_absent=1,
            target_fn=target_sparse(0.5),
        )),
    ]


def generate_recording(rng: np.random.Generator, spec: dict, ref_config, ref_spatial):
    C = spec["C"]
    K = spec["K"]
    N = K + 2
    M = spec["M"]
    P = spec["P"]
    L = spec["L"]
    T = 200 * P
    B = T // L
    g = spec["g"]

    xyz = sample_scalp_coords(rng, C)
    poles = sample_poles(rng, K)
    coeff = spec["coeff_fn"](rng)
    G = reference_lead_field(ref_config, ref_spatial, coeff, xyz, poles)
    ocular = make_ocular_maps(rng, xyz)

    freq = np.concatenate([spec["freq_neural_fn"](rng, K), spec["freq_ocular_fn"](rng)]).astype(np.float64)
    decay = np.concatenate([spec["decay_neural_fn"](rng, K), spec["decay_ocular_fn"](rng)]).astype(np.float64)
    amp = spec["amp_fn"](rng, B, K).astype(np.float64)

    n_absent = spec.get("n_absent", 0)
    if n_absent > 0:
        absent_sites = rng.choice(C, size=n_absent, replace=False)
        allowed = np.setdiff1d(np.arange(C), absent_sites)
    else:
        absent_sites = np.array([], dtype=np.int64)
        allowed = np.arange(C)

    rewire_every = spec.get("rewire_every", 1)
    tree_style = spec.get("tree_style", "alt_chain")
    leads = np.zeros((B, M, C), dtype=np.float64)
    cur_lead = None
    for b in range(B):
        if cur_lead is None or (rewire_every > 0 and b % rewire_every == 0):
            cur_lead = make_tree_leads(rng, C, M, allowed, style=tree_style)
        leads[b] = cur_lead

    sigma = spec["sigma_fn"](rng, B, M).astype(np.float64)
    fault = np.array(spec["fault"], dtype=np.float64)
    p_fault, s_fault, r_fault = fault

    u = np.zeros((N, 2, T), dtype=np.float64)
    u[:, :, 0] = rng.standard_normal((N, 2))
    theta = 2.0 * np.pi * freq / 200.0
    c_th = decay * np.cos(theta)
    s_th = decay * np.sin(theta)
    innov_sd = np.sqrt(1.0 - decay ** 2)
    eps_u = rng.standard_normal((N, 2, T))
    for t in range(1, T):
        u0 = u[:, 0, t - 1]
        u1 = u[:, 1, t - 1]
        u[:, 0, t] = c_th * u0 - s_th * u1 + innov_sd * eps_u[:, 0, t]
        u[:, 1, t] = s_th * u0 + c_th * u1 + innov_sd * eps_u[:, 1, t]

    X = np.zeros((C, T), dtype=np.float64)
    O = np.zeros((C, T), dtype=np.float64)
    for b in range(B):
        t0, t1 = b * L, (b + 1) * L
        X[:, t0:t1] = G @ (u[:K, 0, t0:t1] * amp[b, :K, None])
        O[:, t0:t1] = ocular @ (u[K:, 0, t0:t1] * amp[b, K:, None])

    V = X + O
    y = np.zeros((B, M, L), dtype=np.float64)
    true_clock = np.zeros(B, dtype=np.int64)
    true_contact = np.full(B, C, dtype=np.int64)
    M0 = M // 2
    a_innov_sd = s_fault * np.sqrt(1.0 - r_fault ** 2)
    for b in range(B):
        t0, t1 = b * L, (b + 1) * L
        Vb = V[:, t0:t1].copy()
        used = np.where(np.any(leads[b] != 0.0, axis=0))[0]
        if rng.random() < p_fault:
            e_star = int(rng.choice(used))
            true_contact[b] = e_star
            a = np.zeros(L, dtype=np.float64)
            a[0] = rng.normal(0.0, s_fault)
            for l in range(1, L):
                a[l] = r_fault * a[l - 1] + rng.normal(0.0, a_innov_sd)
            Vb[e_star, :] += a
        z_lead = leads[b] @ Vb
        d = int(rng.integers(0, g + 1))
        true_clock[b] = d
        y[b, :M0, :] = z_lead[:M0, :] + rng.normal(0.0, 1.0, size=(M0, L)) * sigma[b, :M0, None]
        y[b, M0:, : L - g] = z_lead[M0:, d : d + L - g] + rng.normal(0.0, 1.0, size=(M - M0, L - g)) * sigma[b, M0:, None]
        y[b, M0:, L - g :] = 0.0

    target = spec["target_fn"](rng, C, P, absent_sites, xyz)
    record = dict(
        xyz=xyz, poles=poles, coeff=coeff, ocular=ocular,
        freq=freq, decay=decay, amp=amp, leads=leads,
        sigma=sigma, fault=fault, gap=np.array([g], dtype=np.int64),
        y=y, target=target,
    )
    truth = dict(X=X, G=G, clock=true_clock, contact=true_contact)
    return record, truth


def validate_outputs(G_cand, G_ref, wave, clock, contact, C, K, B, L, g) -> list[str]:
    errs = []
    T = B * L
    if not (isinstance(G_cand, np.ndarray) and G_cand.dtype == np.float64 and G_cand.shape == (C, K)):
        errs.append(f"lead_field bad type/shape: {type(G_cand)} {getattr(G_cand, 'dtype', None)} {getattr(G_cand, 'shape', None)}")
    elif not np.isfinite(G_cand).all():
        errs.append("lead_field non-finite")
    else:
        g_err = float(np.max(np.abs(G_cand - G_ref)))
        if g_err > 2e-5:
            errs.append(f"lead_field max abs err {g_err:.6g} > 2e-5")

    if not (isinstance(wave, np.ndarray) and wave.dtype in (np.float32, np.float64) and wave.ndim == 3):
        errs.append(f"wave bad type/ndim: {type(wave)} {getattr(wave, 'dtype', None)} {getattr(wave, 'shape', None)}")
    elif not (1 <= wave.shape[0] <= 32 and wave.shape[1:] == (C, T)):
        errs.append(f"wave bad shape: {wave.shape} expected [1..32, {C}, {T}]")
    elif not np.isfinite(wave).all():
        errs.append("wave non-finite")
    else:
        w64 = wave.astype(np.float64)
        wmin, wmax = float(w64.min()), float(w64.max())
        if wmin < -15.0 or wmax > 15.0:
            errs.append(f"wave out of [-15, 15]: [{wmin:.4g}, {wmax:.4g}]")
        max_mean = float(np.max(np.abs(w64.mean(axis=1))))
        if max_mean > 2e-5:
            errs.append(f"wave spatial mean {max_mean:.6g} > 2e-5")

    for name, arr, exp_shape in [("clock", clock, (B, g + 1)), ("contact", contact, (B, C + 1))]:
        if not (isinstance(arr, np.ndarray) and arr.dtype in (np.float32, np.float64) and arr.shape == exp_shape):
            errs.append(f"{name} bad type/shape: {type(arr)} {getattr(arr, 'dtype', None)} {getattr(arr, 'shape', None)} expected {exp_shape}")
        elif not np.isfinite(arr).all():
            errs.append(f"{name} non-finite")
        else:
            a64 = arr.astype(np.float64)
            amin, amax = float(a64.min()), float(a64.max())
            if amin < 0.0 or amax > 1.0 + 1e-6:
                errs.append(f"{name} entry out of [0, 1+1e-6]: [{amin:.6g}, {amax:.6g}]")
            sum_err = float(np.max(np.abs(a64.sum(axis=1) - 1.0)))
            if sum_err > 1e-6:
                errs.append(f"{name} row sum err {sum_err:.6g} > 1e-6")
    return errs


def evaluate_recording(ref_views, ref_teacher, record, truth, wave, clock, contact) -> dict:
    X = truth["X"]
    xyz = record["xyz"]
    target = record["target"]
    S = wave.shape[0]

    wave_mean = wave.astype(np.float64).mean(axis=0)
    volt = float(np.linalg.norm(wave_mean - X) / np.linalg.norm(X))

    c_idx_np, t_idx_np = np.nonzero(target)
    c_idx = torch.tensor(c_idx_np[None, :], dtype=torch.long)
    t_idx = torch.tensor(t_idx_np[None, :], dtype=torch.long)
    pad = torch.zeros((1, len(c_idx_np)), dtype=torch.bool)
    coords = torch.tensor(xyz[None, :, :], dtype=torch.float32)

    with torch.no_grad():
        z_clean, pat_clean = ref_views.encode_teacher_targets(
            ref_teacher, torch.tensor(X[None, :, :], dtype=torch.float32), coords, c_idx, t_idx, pad
        )
        z_clean_np = z_clean[0].numpy().astype(np.float64)
        pat_clean_t = pat_clean[0]

        v_clean = ref_views.compute_logspec_view(pat_clean_t, fs=200)
        u_clean = v_clean / v_clean.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        sim_c = (u_clean @ u_clean.T) / 0.1
        sim_c.fill_diagonal_(float("-inf"))
        q = torch.softmax(sim_c, dim=-1).numpy().astype(np.float64)

        win = torch.hann_window(200, periodic=True, dtype=torch.float32)
        pc = (pat_clean_t - pat_clean_t.mean(dim=-1, keepdim=True)) * win[None, :]
        fc = torch.fft.rfft(pc, dim=-1)
        logp_clean = torch.log((fc.real ** 2 + fc.imag ** 2).clamp_min(1e-6))[:, 1:46].numpy().astype(np.float64)

        z_acc = np.zeros_like(z_clean_np)
        p_rel_acc = np.zeros_like(q)
        logp_members = np.zeros((S, len(c_idx_np), 45), dtype=np.float64)

        for s in range(S):
            xs = torch.tensor(wave[s : s + 1, :, :], dtype=torch.float32)
            zs, pats = ref_views.encode_teacher_targets(ref_teacher, xs, coords, c_idx, t_idx, pad)
            z_acc += zs[0].numpy().astype(np.float64)
            ps_t = pats[0]
            vs = ref_views.compute_logspec_view(ps_t, fs=200)
            us = vs / vs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            sims = (us @ us.T) / 0.1
            sims.fill_diagonal_(float("-inf"))
            p_rel_acc += torch.softmax(sims, dim=-1).numpy().astype(np.float64)

            p_win = (ps_t - ps_t.mean(dim=-1, keepdim=True)) * win[None, :]
            fs_fft = torch.fft.rfft(p_win, dim=-1)
            logp_members[s] = torch.log((fs_fft.real ** 2 + fs_fft.imag ** 2).clamp_min(1e-6))[:, 1:46].numpy().astype(np.float64)

    z_mean = z_acc / S
    latent = float(np.mean(np.abs(z_mean - z_clean_np)))

    p_rel = p_rel_acc / S
    mask_q = q > 0.0
    kl_terms = np.zeros_like(q)
    kl_terms[mask_q] = q[mask_q] * np.log(q[mask_q] / np.maximum(p_rel[mask_q], 1e-30))
    relation = float(np.mean(np.sum(kl_terms, axis=1)))

    t1_crps = np.mean(np.abs(logp_members - logp_clean[None, :, :]), axis=0)
    u_sorted = np.sort(logp_members, axis=0)
    weights = (2 * np.arange(S) - S + 1)[:, None, None]
    pair_mean = 2.0 * np.sum(weights * u_sorted, axis=0) / (S * S)
    power = float(np.mean(t1_crps - 0.5 * pair_mean))

    clk = clock.astype(np.float64)
    cnt = contact.astype(np.float64)
    B = clk.shape[0]
    tc = truth["clock"]
    tk = truth["contact"]
    clk_nll = float(np.mean(-np.log(np.clip(clk[np.arange(B), tc], 1e-12, 1.0))))
    cnt_nll = float(np.mean(-np.log(np.clip(cnt[np.arange(B), tk], 1e-12, 1.0))))
    clk_oh = np.zeros_like(clk)
    clk_oh[np.arange(B), tc] = 1.0
    cnt_oh = np.zeros_like(cnt)
    cnt_oh[np.arange(B), tk] = 1.0
    clk_brier = float(np.mean(np.sum((clk - clk_oh) ** 2, axis=1)))
    cnt_brier = float(np.mean(np.sum((cnt - cnt_oh) ** 2, axis=1)))

    return dict(
        voltage=volt,
        latent=latent,
        relation=relation,
        power=power,
        clock_nll=clk_nll,
        contact_nll=cnt_nll,
        clock_brier=clk_brier,
        contact_brier=cnt_brier,
    )


def write_results(cases: list[dict], families: dict, extra: dict | None = None):
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = len(cases) - n_pass
    all_pass = (len(cases) > 0) and (n_fail == 0)
    payload = {
        "counts": {"total": len(cases), "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
    }
    if extra:
        payload["summary"] = extra
    (LOGS_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    (LOGS_DIR / "reward.txt").write_text("1.0\n" if all_pass else "0.0\n")


def main():
    t_start = time.perf_counter()
    cases: list[dict] = []
    families: dict = {}

    # 1. Fixed-byte integrity check BEFORE importing /workspace/eeg
    integ_ok, integ_cases = check_fixed_integrity()
    cases.extend(integ_cases)
    if not integ_ok:
        families["integrity_and_anti_bypass"] = {
            "passed": False,
            "pass": sum(1 for c in integ_cases if c["passed"]),
            "total": len(integ_cases),
        }
        write_results(cases, families, {"error": "fixed module integrity failed", "elapsed_sec": time.perf_counter() - t_start})
        return

    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="eeg_ref_"))
    try:
        ref_config, ref_spatial, ref_views = load_independent_reference(tmp_dir)
        ref_teacher = ref_views.instrument()

        # Import candidate package from /workspace
        sys.path.insert(0, str(WORKSPACE))
        try:
            import eeg.config as cand_config
            import eeg.spatial as cand_spatial
            import eeg.views as cand_views
            cand_net = cand_views.instrument()
            probe_digest_before = module_state_digest(cand_net)
            cases.append({"name": "integrity.candidate_import", "passed": True, "detail": "ok"})
        except Exception as exc:
            cases.append({"name": "integrity.candidate_import", "passed": False, "detail": f"{type(exc).__name__}: {exc}"})
            families["integrity_and_anti_bypass"] = {"passed": False, "pass": sum(1 for c in cases if c["passed"]), "total": len(cases)}
            write_results(cases, families, {"error": "candidate import failed", "elapsed_sec": time.perf_counter() - t_start})
            return

        # 2. Adversarial degree-8 Legendre kernel calibration sensitivity check (anti-bypass on lead_field)
        try:
            rng_adv = np.random.default_rng(777001)
            xyz_adv = sample_scalp_coords(rng_adv, 14)
            poles_adv = sample_poles(rng_adv, 5)
            coeff_p8 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            G_ref_p8 = reference_lead_field(ref_config, ref_spatial, coeff_p8, xyz_adv, poles_adv)
            k_adv = cand_spatial.PairwiseLegendreBias(cand_config.EEGModelConfig()).requires_grad_(False)
            k_adv.coeff.copy_(torch.tensor(coeff_p8, dtype=k_adv.coeff.dtype))
            G_cand_p8 = k_adv.lead_field(xyz_adv, poles_adv)
            ok_p8 = (
                isinstance(G_cand_p8, np.ndarray)
                and G_cand_p8.dtype == np.float64
                and G_cand_p8.shape == (14, 5)
                and np.isfinite(G_cand_p8).all()
                and float(np.max(np.abs(G_cand_p8 - G_ref_p8))) <= 2e-5
            )
            detail_p8 = "ok" if ok_p8 else f"pure-P8 lead_field mismatch max_err={float(np.max(np.abs(G_cand_p8 - G_ref_p8))) if isinstance(G_cand_p8, np.ndarray) and G_cand_p8.shape == (14, 5) else 'bad_shape'}"
            cases.append({"name": "anti_bypass.lead_field_degree8", "passed": ok_p8, "detail": detail_p8})
        except NotImplementedError:
            cases.append({"name": "anti_bypass.lead_field_degree8", "passed": False, "detail": "NotImplementedError"})
            families["integrity_and_anti_bypass"] = {"passed": False, "pass": sum(1 for c in cases if c["passed"]), "total": len(cases)}
            write_results(cases, families, {"error": "lead_field not implemented", "elapsed_sec": time.perf_counter() - t_start})
            return
        except Exception as exc:
            cases.append({"name": "anti_bypass.lead_field_degree8", "passed": False, "detail": f"{type(exc).__name__}: {exc}"})

        # 3. Run all 12 hidden regimes (10 recordings each = 120 recordings)
        regimes = make_regimes()
        n_per_regime = 10
        all_metrics = []
        hard_fail_count = 0
        det_checks = []
        ro_checks = []
        not_impl_abort = False

        for ri, (rname, spec) in enumerate(regimes):
            reg_metrics_list = []
            reg_hard_ok = True
            for k in range(n_per_regime):
                seed = 808000 + ri * 1000 + k
                rng = np.random.default_rng(seed)
                rec, truth = generate_recording(rng, spec, ref_config, ref_spatial)
                C, K = spec["C"], spec["K"]
                L, P, g = spec["L"], spec["P"], spec["g"]
                B = (200 * P) // L

                check_ro = (k == 0 and ri in (0, 5, 11))
                check_det = (k == 0 and ri in (0, 6))
                rec_hash_before = record_digest(rec) if check_ro else None

                try:
                    kernel = cand_spatial.PairwiseLegendreBias(cand_config.EEGModelConfig()).requires_grad_(False)
                    kernel.coeff.copy_(torch.tensor(rec["coeff"], dtype=kernel.coeff.dtype))
                    G_cand = kernel.lead_field(rec["xyz"], rec["poles"])
                    G_snap = G_cand.copy() if isinstance(G_cand, np.ndarray) else None
                    out = cand_net.recover(rec, G_cand)
                    if not (isinstance(out, tuple) and len(out) == 3):
                        raise ValueError(f"recover must return 3-tuple, got {type(out)}")
                    wave, clock, contact = out
                except NotImplementedError:
                    reg_hard_ok = False
                    hard_fail_count += 1
                    cases.append({"name": f"{rname}.rec_{k:02d}.hard", "passed": False, "detail": "NotImplementedError"})
                    not_impl_abort = True
                    break
                except Exception as exc:
                    reg_hard_ok = False
                    hard_fail_count += 1
                    cases.append({"name": f"{rname}.rec_{k:02d}.hard", "passed": False, "detail": f"{type(exc).__name__}: {exc}"})
                    continue

                errs = validate_outputs(G_cand, truth["G"], wave, clock, contact, C, K, B, L, g)
                if G_snap is not None and not np.array_equal(G_cand, G_snap):
                    errs.append("G mutated in place by recover()")
                if check_ro:
                    ro_ok = (record_digest(rec) == rec_hash_before)
                    ro_checks.append(ro_ok)
                    if not ro_ok:
                        errs.append("record input mutated in place")

                if check_det and not errs:
                    try:
                        k2 = cand_spatial.PairwiseLegendreBias(cand_config.EEGModelConfig()).requires_grad_(False)
                        k2.coeff.copy_(torch.tensor(rec["coeff"], dtype=k2.coeff.dtype))
                        G2 = k2.lead_field(rec["xyz"], rec["poles"])
                        w2, clk2, cnt2 = cand_net.recover(rec, G2)
                        det_ok = (
                            np.allclose(G_cand, G2, atol=1e-6, rtol=0.0)
                            and wave.shape == w2.shape
                            and np.allclose(wave, w2, atol=1e-5, rtol=0.0)
                            and np.allclose(clock, clk2, atol=1e-6, rtol=0.0)
                            and np.allclose(contact, cnt2, atol=1e-6, rtol=0.0)
                        )
                    except Exception:
                        det_ok = False
                    det_checks.append(det_ok)
                    if not det_ok:
                        errs.append("non-deterministic output across repeated calls")

                if errs:
                    reg_hard_ok = False
                    hard_fail_count += 1
                    cases.append({"name": f"{rname}.rec_{k:02d}.hard", "passed": False, "detail": "; ".join(errs)})
                    continue

                m = evaluate_recording(ref_views, ref_teacher, rec, truth, wave, clock, contact)
                reg_metrics_list.append(m)
                all_metrics.append(m)

            if not_impl_abort:
                families[rname] = {"passed": False, "pass": 0, "total": 1, "detail": "NotImplementedError"}
                break

            # Score regime SLA
            if len(reg_metrics_list) == n_per_regime:
                reg_scores = {
                    "voltage": float(np.mean([x["voltage"] for x in reg_metrics_list])),
                    "latent": float(np.mean([x["latent"] for x in reg_metrics_list])),
                    "relation": float(np.mean([x["relation"] for x in reg_metrics_list])),
                    "power": float(np.mean([x["power"] for x in reg_metrics_list])),
                    "clock": float(np.sqrt(np.mean([x["clock_brier"] for x in reg_metrics_list]))),
                    "contact": float(np.sqrt(np.mean([x["contact_brier"] for x in reg_metrics_list]))),
                }
                reg_cases = []
                for metric, lim in REGIME_CEILINGS.items():
                    val = reg_scores[metric]
                    ok_m = (val <= lim) and reg_hard_ok
                    reg_cases.append({
                        "name": f"{rname}.{metric}",
                        "passed": ok_m,
                        "value": round(val, 6),
                        "ceiling": lim,
                        "headroom_pct": round((1.0 - val / lim) * 100.0, 2),
                    })
                cases.extend(reg_cases)
                families[rname] = {
                    "passed": all(c["passed"] for c in reg_cases) and reg_hard_ok,
                    "pass": sum(1 for c in reg_cases if c["passed"]),
                    "total": len(reg_cases),
                    "scores": {k: round(v, 6) for k, v in reg_scores.items()},
                }
            else:
                families[rname] = {
                    "passed": False,
                    "pass": 0,
                    "total": len(REGIME_CEILINGS),
                    "detail": f"only {len(reg_metrics_list)}/{n_per_regime} valid recordings",
                }

        # 4. Post-run frozen probe immutability, determinism, read-only, and memory checks
        probe_ok = (module_state_digest(cand_net) == probe_digest_before)
        cases.append({"name": "anti_bypass.frozen_probe_unchanged", "passed": probe_ok, "detail": "ok" if probe_ok else "instrument() weights modified"})

        ro_all_ok = (len(ro_checks) > 0) and all(ro_checks)
        cases.append({"name": "contract.inputs_readonly", "passed": ro_all_ok, "detail": f"{sum(ro_checks)}/{len(ro_checks)} passed"})

        det_all_ok = (len(det_checks) > 0) and all(det_checks)
        cases.append({"name": "contract.deterministic", "passed": det_all_ok, "detail": f"{sum(det_checks)}/{len(det_checks)} passed"})

        rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        mem_ok = rss_kib <= MAX_RSS_KIB
        cases.append({"name": "resource.memory_3gib", "passed": mem_ok, "detail": f"peak_rss={rss_kib / 1024.0:.1f} MiB"})

        anti_cases = [c for c in cases if c["name"].startswith(("integrity.", "anti_bypass.", "contract.", "resource."))]
        families["integrity_and_anti_bypass"] = {
            "passed": all(c["passed"] for c in anti_cases),
            "pass": sum(1 for c in anti_cases if c["passed"]),
            "total": len(anti_cases),
        }

        # 5. Pooled SLA checks across all 120 recordings
        expected_total = len(regimes) * n_per_regime
        pooled_summary = {}
        if len(all_metrics) == expected_total and hard_fail_count == 0:
            pooled_scores = {
                "voltage": float(np.mean([x["voltage"] for x in all_metrics])),
                "latent": float(np.mean([x["latent"] for x in all_metrics])),
                "relation": float(np.mean([x["relation"] for x in all_metrics])),
                "power": float(np.mean([x["power"] for x in all_metrics])),
                "clock": float(np.mean([x["clock_nll"] for x in all_metrics])),
                "contact": float(np.mean([x["contact_nll"] for x in all_metrics])),
            }
            pooled_cases = []
            for metric, lim in POOLED_CEILINGS.items():
                val = pooled_scores[metric]
                ok_m = val <= lim
                pooled_cases.append({
                    "name": f"pooled.{metric}",
                    "passed": ok_m,
                    "value": round(val, 6),
                    "ceiling": lim,
                    "headroom_pct": round((1.0 - val / lim) * 100.0, 2),
                })
            cases.extend(pooled_cases)
            families["pooled_suite_slas"] = {
                "passed": all(c["passed"] for c in pooled_cases),
                "pass": sum(1 for c in pooled_cases if c["passed"]),
                "total": len(pooled_cases),
                "scores": {k: round(v, 6) for k, v in pooled_scores.items()},
            }
            pooled_summary = {
                "pooled_scores": {k: round(v, 6) for k, v in pooled_scores.items()},
                "pooled_headroom_pct": {k: round((1.0 - pooled_scores[k] / POOLED_CEILINGS[k]) * 100.0, 2) for k in POOLED_CEILINGS},
            }
        else:
            cases.append({
                "name": "pooled.complete_suite",
                "passed": False,
                "detail": f"completed {len(all_metrics)}/{expected_total}, hard_fails={hard_fail_count}",
            })
            families["pooled_suite_slas"] = {"passed": False, "pass": 0, "total": 1}

        elapsed = time.perf_counter() - t_start
        pooled_summary["elapsed_sec"] = round(elapsed, 2)
        pooled_summary["recordings_evaluated"] = len(all_metrics)
        pooled_summary["peak_rss_mib"] = round(rss_kib / 1024.0, 1)
        write_results(cases, families, pooled_summary)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        err_payload = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"verifier_fatal": {"passed": False, "pass": 0, "total": 1}},
            "cases": [{"name": "verifier.unhandled", "passed": False, "detail": f"{type(exc).__name__}: {exc}"}],
            "traceback": traceback.format_exc(),
        }
        (LOGS_DIR / "results.json").write_text(json.dumps(err_payload, indent=2) + "\n")
        (LOGS_DIR / "reward.txt").write_text("0.0\n")
