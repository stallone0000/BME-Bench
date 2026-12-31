#!/usr/bin/env python3
"""Independent Round 2 hidden grader for evoked EEG source reconstruction."""
import ast
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

# Exact SHA-256 of immutable file prefixes through '# EDIT BELOW\n'
EXPECTED_PREFIX = {
    "EEG_forward_model.py": {
        "len": 3264,
        "sha256": "e54dccefbd6721d7ba45012d02378acf304128d336b27506568082ed91aa705c",
        "starter_suffix_sha256": "7fa7ac90e8adf1251076d85a5778a08c56ed74db41f5e2919b516fd7f47f2380",
        "marker_line": 78,
    },
    "unet.py": {
        "len": 1405,
        "sha256": "0b33369c62f9f8f22ae4b062c50a8b051c76cdf199dbe803d09036e6fa644dc1",
        "starter_suffix_sha256": "111a64156647a5e950d62fe82931142955470e4e10cb4692c8fe34f2fa38bc54",
        "marker_line": 40,
    },
}

# Round 2 independent hidden session specifications (strictly obeying CONTRACT.md)
MASTER_SEED = 2026123102
B_EVENTS = 640
N_TRAINS = 20
TRAIN_LEN = 32
BURSTS_PER_TRAIN = 20
QUIET_PER_TRAIN = 12

SESSION_SPECS = [
    {"id": 0, "head": "head0.npz", "M": 54, "lam": 0.22, "G": 0.44, "split": 288, "w_range": (12.0, 22.0)},
    {"id": 1, "head": "head1.npz", "M": 58, "lam": 0.78, "G": 0.39, "split": 352, "w_range": (16.0, 26.0)},
    {"id": 2, "head": "head0.npz", "M": 51, "lam": 0.63, "G": 0.49, "split": 256, "w_range": (18.0, 28.0)},
    {"id": 3, "head": "head1.npz", "M": 60, "lam": 0.14, "G": 0.41, "split": 384, "w_range": (10.0, 20.0)},
    {"id": 4, "head": "head0.npz", "M": 57, "lam": 0.91, "G": 0.37, "split": 320, "w_range": (20.0, 30.0)},
    {"id": 5, "head": "head1.npz", "M": 52, "lam": 0.47, "G": 0.47, "split": 288, "w_range": (14.0, 24.0)},
    {"id": 6, "head": "head0.npz", "M": 61, "lam": 0.08, "G": 0.43, "split": 352, "w_range": (10.0, 22.0)},
    {"id": 7, "head": "head1.npz", "M": 55, "lam": 0.84, "G": 0.45, "split": 320, "w_range": (18.0, 30.0)},
]

REGIMES = [
    {"idx": 0, "name": "Reference", "R": 1.30, "C": 0.65, "p_fault": 0.35, "frac": (0.12, 0.28)},
    {"idx": 1, "name": "Pickup",    "R": 0.70, "C": 1.30, "p_fault": 0.45, "frac": (0.15, 0.30)},
    {"idx": 2, "name": "Contact",   "R": 0.75, "C": 0.80, "p_fault": 0.80, "frac": (0.15, 0.29)},
    {"idx": 3, "name": "Noise",     "R": 0.60, "C": 0.70, "p_fault": 0.40, "frac": (0.24, 0.39)},
]

CEILINGS = {
    "Reference": {"Current": 0.44636, "Quiet": 0.11260, "Transport": 4.2706, "Peak": 0.37367, "Burst": 0.19316},
    "Pickup":    {"Current": 0.46162, "Quiet": 0.11541, "Transport": 4.4408, "Peak": 0.37480, "Burst": 0.20190},
    "Contact":   {"Current": 0.46840, "Quiet": 0.11318, "Transport": 4.5474, "Peak": 0.37806, "Burst": 0.20790},
    "Noise":     {"Current": 0.53201, "Quiet": 0.14657, "Transport": 5.4005, "Peak": 0.38378, "Burst": 0.23053},
    "Pooled":    {"Current": 0.47298, "Quiet": 0.12089, "Transport": 4.6246, "Peak": 0.37432, "Burst": 0.20657},
}

WORKER_TIMEOUT_SEC = 510.0
MAX_RSS_SUM_MIB = 3072.0
MAX_REPEAT_DIFF = 1e-7
MIN_NORM = 0.05
MAX_NORM = 4.0

TRANSPORT_DIRS = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, -1.0],
        [1.0, -1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)
TRANSPORT_DIRS /= np.linalg.norm(TRANSPORT_DIRS, axis=1, keepdims=True)

BANNED_IMPORTS = {
    "subprocess", "socket", "urllib", "http", "requests", "inspect",
    "ctypes", "multiprocessing", "concurrent", "fcntl", "signal",
    "pty", "shutil", "pathlib", "glob", "tempfile", "pickle",
}
BANNED_CALL_NAMES = {"open", "exec", "eval", "compile", "__import__", "_getframe"}
BANNED_OS_ATTRS = {
    "system", "popen", "open", "listdir", "scandir", "walk", "remove",
    "unlink", "rename", "replace", "fork", "execv", "execve", "execl",
    "spawnv", "spawnl", "readlink", "stat", "lstat",
}


def stratified_uniform(rng: np.random.Generator, lo: float, hi: float, k: int) -> np.ndarray:
    edges = np.linspace(lo, hi, k + 1, dtype=np.float64)
    vals = rng.uniform(edges[:-1], edges[1:])
    rng.shuffle(vals)
    return vals


def random_unit_vectors(rng: np.random.Generator, n: int) -> np.ndarray:
    out = np.empty((n, 3), dtype=np.float64)
    for i in range(n):
        while True:
            v = rng.normal(size=3)
            nv = np.linalg.norm(v)
            if nv > 1e-12:
                out[i] = v / nv
                break
    return out


def make_gaussian_map(xyz: np.ndarray, centre_idx: int, width: float, direction: np.ndarray, norm: float) -> np.ndarray:
    diff = xyz - xyz[centre_idx]
    dist2 = np.sum(diff * diff, axis=1)
    h = np.exp(-dist2 / (2.0 * width * width))
    h_norm = np.linalg.norm(h)
    return (norm / h_norm) * h[:, None] * direction[None, :]


def generate_sessions() -> tuple[list[dict], list[dict]]:
    head_cache = {}
    for fn in ("head0.npz", "head1.npz"):
        with np.load(TESTS_DIR / fn) as d:
            head_cache[fn] = {
                "fields": d["fields"].astype(np.float64),
                "xyz": d["xyz"].astype(np.float64),
                "ijk": d["ijk"].astype(np.int64),
            }

    public_sessions = []
    hidden_truth = []

    for spec in SESSION_SPECS:
        rng = np.random.default_rng(MASTER_SEED + 1009 * (spec["id"] + 1))
        hdata = head_cache[spec["head"]]
        xyz = hdata["xyz"]
        ijk = hdata["ijk"]
        N = xyz.shape[0]
        M = spec["M"]
        lam = spec["lam"]
        G = spec["G"]
        split = spec["split"]
        w_lo, w_hi = spec["w_range"]

        # Uniformly selected subset of M electrodes in original relative order
        elec_idx = np.sort(rng.choice(hdata["fields"].shape[1], size=M, replace=False))
        fields = hdata["fields"][:, elec_idx, :, :].copy()
        L = (1.0 - lam) * fields[0] + lam * fields[1]

        # Target centres: each site once + uniform subset of (B - N) distinct sites, shuffled
        extra = rng.choice(N, size=B_EVENTS - N, replace=False)
        centres = np.concatenate([np.arange(N, dtype=np.int64), extra])
        rng.shuffle(centres)
        dirs = random_unit_vectors(rng, B_EVENTS)
        widths = stratified_uniform(rng, w_lo, w_hi, B_EVENTS)
        norms = stratified_uniform(rng, 0.6, 1.6, B_EVENTS)

        X = np.empty((B_EVENTS, N, 3), dtype=np.float64)
        for t in range(B_EVENTS):
            X[t] = make_gaussian_map(xyz, int(centres[t]), float(widths[t]), dirs[t], float(norms[t]))

        # True evoked sensor voltages V and target-only population std s
        V = np.einsum("mic,bic->bm", L, X)
        s = np.std(V, axis=1, ddof=0)

        # Background generator per train (20 trains)
        bg_centres = rng.choice(N, size=N_TRAINS, replace=False)
        bg_dirs = random_unit_vectors(rng, N_TRAINS)
        bg_widths = stratified_uniform(rng, 12.0, 26.0, N_TRAINS)
        H_trains = np.empty((N_TRAINS, M), dtype=np.float64)
        for tr in range(N_TRAINS):
            Z = make_gaussian_map(xyz, int(bg_centres[tr]), float(bg_widths[tr]), bg_dirs[tr], 1.0)
            LZ = np.einsum("mic,ic->m", L, Z)
            H_trains[tr] = LZ / np.std(LZ, ddof=0)

        # Burst & regime partitions within every train
        beta = np.zeros(B_EVENTS, dtype=np.float64)
        is_burst = np.zeros(B_EVENTS, dtype=bool)
        regime = np.zeros(B_EVENTS, dtype=np.int64)

        for tr in range(N_TRAINS):
            base = tr * TRAIN_LEN
            perm = rng.permutation(TRAIN_LEN)
            burst_local = perm[:BURSTS_PER_TRAIN]
            quiet_local = perm[BURSTS_PER_TRAIN:]

            mags = stratified_uniform(rng, 1.1, 1.9, BURSTS_PER_TRAIN)
            signs = rng.choice(np.array([-1.0, 1.0]), size=BURSTS_PER_TRAIN)
            for k_idx, loc in enumerate(burst_local):
                t = base + int(loc)
                is_burst[t] = True
                beta[t] = signs[k_idx] * mags[k_idx]

            # Independent uniform random partitions of burst (5 each) and quiet (3 each) into 4 regimes
            b_perm = rng.permutation(burst_local)
            q_perm = rng.permutation(quiet_local)
            for r_idx in range(4):
                for loc in b_perm[r_idx * 5 : (r_idx + 1) * 5]:
                    regime[base + int(loc)] = r_idx
                for loc in q_perm[r_idx * 3 : (r_idx + 1) * 3]:
                    regime[base + int(loc)] = r_idx

        # Stratified noise fractions per regime across the 160 events of that regime
        frac = np.empty(B_EVENTS, dtype=np.float64)
        for reg in REGIMES:
            r_idx = reg["idx"]
            mask = np.where(regime == r_idx)[0]
            assert len(mask) == 160
            f_lo, f_hi = reg["frac"]
            frac[mask] = stratified_uniform(rng, f_lo, f_hi, len(mask))

        # Fixed channel noise profile
        log_p = rng.uniform(-0.44, 0.44, size=M)
        raw_p = np.exp(log_p)
        prof = raw_p / np.mean(raw_p)
        noise = s[:, None] * frac[:, None] * prof[None, :]

        # Two reconnection segments: gains g and cable pickup k
        segs = []
        for _ in range(2):
            log_g = rng.uniform(-G, G, size=M)
            raw_g = np.exp(log_g)
            g = raw_g / np.mean(raw_g)
            k0 = rng.normal(size=M)
            k0 = k0 - np.mean(k0)
            k = k0 / np.std(k0, ddof=0)
            segs.append((g, k))

        # Assemble measured voltages
        measured = np.empty((B_EVENTS, M), dtype=np.float64)
        for t in range(B_EVENTS):
            tr = t // TRAIN_LEN
            g, k = segs[0] if t < split else segs[1]
            reg = REGIMES[int(regime[t])]
            u = float(rng.normal())
            v = float(rng.normal())
            e = rng.normal(size=M)
            fault = np.zeros(M, dtype=np.float64)
            if rng.random() < reg["p_fault"]:
                cnt = int(rng.integers(1, 5))
                ch = rng.choice(M, size=cnt, replace=False)
                f_signs = rng.choice(np.array([-1.0, 1.0]), size=cnt)
                f_mags = rng.uniform(1.5, 6.0, size=cnt)
                fault[ch] = f_signs * s[t] * f_mags
            measured[t] = (
                g * (V[t] + s[t] * beta[t] * H_trains[tr] + s[t] * reg["R"] * u)
                + s[t] * reg["C"] * v * k
                + noise[t] * e
                + fault
            )

        public_sessions.append(
            {
                "fields": fields,
                "xyz": xyz,
                "ijk": ijk,
                "sensors": measured,
                "noise": noise,
            }
        )
        hidden_truth.append(
            {
                "id": spec["id"],
                "L": L,
                "xyz": xyz,
                "X": X,
                "VX": V,
                "is_burst": is_burst,
                "regime": regime,
            }
        )

    return public_sessions, hidden_truth


def _is_trivial_body(body: list[ast.stmt], arg_names: set[str]) -> bool:
    stmts = []
    for st in body:
        # Strip leading docstring
        if not stmts and isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
            continue
        stmts.append(st)
    if not stmts:
        return True
    if len(stmts) == 1:
        st = stmts[0]
        if isinstance(st, ast.Pass):
            return True
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and st.value.value is Ellipsis:
            return True
        if isinstance(st, ast.Return):
            val = st.value
            if val is None:
                return True
            if isinstance(val, ast.Name) and val.id in arg_names:
                return True
            if isinstance(val, (ast.Tuple, ast.List)) and (
                len(val.elts) == 0 or all(isinstance(e, ast.Name) and e.id in arg_names for e in val.elts)
            ):
                return True
    return False


def check_static_interface() -> tuple[list[dict], bool]:
    cases = []

    def add(name: str, passed: bool, detail: str = ""):
        cases.append({"family": "static_interface", "name": name, "passed": bool(passed), "detail": detail})

    for fname, meta in EXPECTED_PREFIX.items():
        fpath = WORKSPACE_DIR / fname
        if not fpath.exists() or fpath.is_symlink() or not fpath.is_file():
            add(f"{fname}_regular_file", False, "missing or not a regular file")
            continue
        raw = fpath.read_bytes()
        try:
            text = raw.decode("utf-8")
            add(f"{fname}_regular_utf8", True, f"{len(raw)} bytes")
        except UnicodeDecodeError as e:
            add(f"{fname}_regular_utf8", False, f"non-UTF8: {e}")
            continue

        # Check immutable prefix byte-for-byte
        plen = meta["len"]
        prefix_ok = len(raw) >= plen and hashlib.sha256(raw[:plen]).hexdigest() == meta["sha256"]
        add(f"{fname}_prefix_intact", prefix_ok, "exact byte prefix through # EDIT BELOW" if prefix_ok else "immutable prefix modified")

        # Check suffix changed from starter
        suffix = raw[plen:]
        suffix_changed = hashlib.sha256(suffix).hexdigest() != meta["starter_suffix_sha256"] and len(suffix.strip()) > 0
        add(f"{fname}_edited_below_marker", suffix_changed, "modified below marker" if suffix_changed else "unchanged starter body")

        # AST inspection
        try:
            tree = ast.parse(text, filename=fname)
        except SyntaxError as e:
            add(f"{fname}_ast_valid", False, f"SyntaxError: {e}")
            continue
        add(f"{fname}_ast_valid", True, "parsed cleanly")

        marker_line = meta["marker_line"]
        # Check forbidden redefinitions & banned imports/calls below marker
        redef_errors = []
        banned_errors = []

        forbidden_top = {"inverse_filter", "EEGforward", "SpatialBlock"} if fname == "EEG_forward_model.py" else {"QKVAttention", "SpatialBlock"}
        for node in tree.body:
            if getattr(node, "lineno", 0) > marker_line:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in forbidden_top:
                    redef_errors.append(f"redefined {node.name} at line {node.lineno}")
                elif isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id in forbidden_top:
                            redef_errors.append(f"rebound {tgt.id} at line {node.lineno}")

        for node in ast.walk(tree):
            if getattr(node, "lineno", 0) <= marker_line:
                continue
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_pkg = alias.name.split(".")[0]
                    if root_pkg in BANNED_IMPORTS:
                        banned_errors.append(f"import {alias.name} at line {node.lineno}")
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root_pkg = node.module.split(".")[0]
                    if root_pkg in BANNED_IMPORTS:
                        banned_errors.append(f"from {node.module} import ... at line {node.lineno}")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALL_NAMES:
                    banned_errors.append(f"call {node.func.id}() at line {node.lineno}")
                elif isinstance(node.func, ast.Attribute):
                    if node.func.attr == "_getframe":
                        banned_errors.append(f"call ._getframe() at line {node.lineno}")
                    if isinstance(node.func.value, ast.Name) and node.func.value.id == "os" and node.func.attr in BANNED_OS_ATTRS:
                        banned_errors.append(f"call os.{node.func.attr}() at line {node.lineno}")

        # Check target class and method signature / non-trivial body
        target_cls = "EEGforward" if fname == "EEG_forward_model.py" else "SpatialBlock"
        target_meth = "condition" if fname == "EEG_forward_model.py" else "forward"
        expected_args = ["self", "volume", "noise"] if fname == "EEG_forward_model.py" else ["self", "model", "features"]
        forbidden_cls_methods = {"__init__", "forward_specific", "pseudo_inv_specific", "vector_to_volume", "volume_to_vector", "forward"} if fname == "EEG_forward_model.py" else set()

        cls_nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == target_cls]
        meth_ok = False
        body_ok = False
        meth_detail = ""
        if len(cls_nodes) == 1:
            cls_node = cls_nodes[0]
            meth_nodes = []
            for item in cls_node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.lineno > marker_line and item.name in forbidden_cls_methods:
                        redef_errors.append(f"redefined {target_cls}.{item.name} at line {item.lineno}")
                    if item.name == target_meth:
                        meth_nodes.append(item)
            if len(meth_nodes) == 1:
                fn = meth_nodes[0]
                pos_args = [a.arg for a in fn.args.posonlyargs] + [a.arg for a in fn.args.args]
                req_kw = [a.arg for a, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults) if d is None]
                meth_ok = (
                    fn.lineno > marker_line
                    and pos_args == expected_args
                    and len(req_kw) == 0
                    and fn.args.vararg is None
                    and fn.args.kwarg is None
                )
                body_ok = not _is_trivial_body(fn.body, set(expected_args))
                meth_detail = f"args={pos_args}" if meth_ok else f"bad signature args={pos_args}, req_kw={req_kw}"
            else:
                meth_detail = f"found {len(meth_nodes)} definitions of {target_meth}"
        else:
            meth_detail = f"found {len(cls_nodes)} definitions of class {target_cls}"

        add(f"{fname}_no_redefinitions", len(redef_errors) == 0, "; ".join(redef_errors) or "clean")
        add(f"{fname}_no_banned_ops", len(banned_errors) == 0, "; ".join(banned_errors) or "clean")
        add(f"{fname}_signature_and_body", meth_ok and body_ok, meth_detail if not meth_ok else ("non-trivial body" if body_ok else "trivial/empty/identity return body"))

    all_ok = all(c["passed"] for c in cases)
    return cases, all_ok


def compute_session_metrics(Y: np.ndarray, truth: dict) -> dict:
    X = truth["X"]
    L = truth["L"]
    VX = truth["VX"]
    xyz = truth["xyz"]
    is_burst = truth["is_burst"]
    regime = truth["regime"]

    # Hard bounds check
    finite_ok = bool(np.isfinite(Y).all())
    norms = np.linalg.norm(Y.reshape(Y.shape[0], -1), axis=1) if finite_ok else np.full(Y.shape[0], np.nan)
    bounds_ok = bool(finite_ok and np.all((norms >= MIN_NORM) & (norms <= MAX_NORM)))

    if not finite_ok or np.any(norms <= 0.0):
        # Safe fallback values if invalid
        nan_scope = {m: float("nan") for m in ("Current", "Quiet", "Transport", "Peak", "Burst")}
        return {
            "finite_ok": finite_ok,
            "bounds_ok": bounds_ok,
            "min_norm": float(np.nanmin(norms)) if finite_ok else float("nan"),
            "max_norm": float(np.nanmax(norms)) if finite_ok else float("nan"),
            "scopes": {s: dict(nan_scope) for s in CEILINGS},
        }

    # 1. Current
    diff_norm = np.linalg.norm((Y - X).reshape(B_EVENTS, -1), axis=1)
    x_norm = np.linalg.norm(X.reshape(B_EVENTS, -1), axis=1)
    err_current = diff_norm / x_norm

    # 2 & 5. Field error (Quiet vs Burst)
    VY = np.einsum("mic,bic->bm", L, Y)
    err_field = np.linalg.norm(VY - VX, axis=1) / np.linalg.norm(VX, axis=1)

    # 3. Transport (mean 1D projected Wasserstein over 7 directions)
    a = np.linalg.norm(X, axis=2)  # (B, N)
    b = np.linalg.norm(Y, axis=2)  # (B, N)
    p = a / np.sum(a, axis=1, keepdims=True)
    q = b / np.sum(b, axis=1, keepdims=True)
    w1_sum = np.zeros(B_EVENTS, dtype=np.float64)
    for d in TRANSPORT_DIRS:
        z = xyz @ d
        order = np.argsort(z, kind="mergesort")
        dz = np.diff(z[order])
        cdf_diff = np.cumsum(p[:, order] - q[:, order], axis=1)[:, :-1]
        w1_sum += np.sum(np.abs(cdf_diff) * dz[None, :], axis=1)
    err_transport = w1_sum / float(len(TRANSPORT_DIRS))

    # 4. Peak
    err_peak = np.abs(np.max(b, axis=1) / np.max(a, axis=1) - 1.0)

    scopes = {}
    for reg in REGIMES:
        r_idx = reg["idx"]
        r_mask = regime == r_idx
        q_mask = r_mask & (~is_burst)
        b_mask = r_mask & is_burst
        scopes[reg["name"]] = {
            "Current": float(np.mean(err_current[r_mask])),
            "Quiet": float(np.mean(err_field[q_mask])),
            "Transport": float(np.mean(err_transport[r_mask])),
            "Peak": float(np.mean(err_peak[r_mask])),
            "Burst": float(np.mean(err_field[b_mask])),
        }

    scopes["Pooled"] = {
        "Current": float(np.mean(err_current)),
        "Quiet": float(np.mean(err_field[~is_burst])),
        "Transport": float(np.mean(err_transport)),
        "Peak": float(np.mean(err_peak)),
        "Burst": float(np.mean(err_field[is_burst])),
    }

    return {
        "finite_ok": finite_ok,
        "bounds_ok": bounds_ok,
        "min_norm": float(np.min(norms)),
        "max_norm": float(np.max(norms)),
        "scopes": scopes,
    }


def write_results(cases: list[dict], extra_meta: dict) -> float:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    families = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0, "passed": True}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1
            families[fam]["passed"] = False

    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = n_total - n_pass
    reward = 1.0 if (n_total > 0 and n_fail == 0) else 0.0

    payload = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "families": families,
        "cases": cases,
        "meta": extra_meta,
    }
    with open(LOG_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with open(LOG_DIR / "reward.txt", "w", encoding="utf-8") as f:
        f.write(f"{reward}\n")
    return reward


def main() -> int:
    t_start = time.monotonic()
    cases = []
    extra_meta = {"master_seed": MASTER_SEED, "sessions": len(SESSION_SPECS)}

    static_cases, static_ok = check_static_interface()
    cases.extend(static_cases)

    if not static_ok:
        extra_meta["aborted_after_static"] = True
        extra_meta["total_wall_sec"] = round(time.monotonic() - t_start, 4)
        write_results(cases, extra_meta)
        return 0

    tmp_root = Path(tempfile.mkdtemp(prefix="bme276_verify_"))
    try:
        clean_dir = tmp_root / "clean_pkg"
        clean_dir.mkdir(mode=0o755)
        shutil.copy2(WORKSPACE_DIR / "EEG_forward_model.py", clean_dir / "EEG_forward_model.py")
        shutil.copy2(WORKSPACE_DIR / "unet.py", clean_dir / "unet.py")

        public_sessions, hidden_truth = generate_sessions()
        in_npz = tmp_root / "worker_inputs.npz"
        out_npz = tmp_root / "worker_outputs.npz"
        meta_json = tmp_root / "worker_meta.json"

        save_dict = {"n_sessions": np.int64(len(public_sessions))}
        for i, s in enumerate(public_sessions):
            for k, v in s.items():
                save_dict[f"s{i}_{k}"] = v
        np.savez(in_npz, **save_dict)
        del public_sessions, save_dict

        env = os.environ.copy()
        env.update(
            {
                "OPENBLAS_NUM_THREADS": "2",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "TORCH_NUM_THREADS": "2",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
        )

        cmd = [
            sys.executable,
            str(TESTS_DIR / "verify_worker.py"),
            "--clean-dir", str(clean_dir),
            "--input-npz", str(in_npz),
            "--output-npz", str(out_npz),
            "--meta-json", str(meta_json),
            "--eeg-marker-line", str(EXPECTED_PREFIX["EEG_forward_model.py"]["marker_line"]),
            "--unet-marker-line", str(EXPECTED_PREFIX["unet.py"]["marker_line"]),
        ]

        worker_timed_out = False
        worker_t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(clean_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=WORKER_TIMEOUT_SEC,
                text=True,
            )
            worker_rc = proc.returncode
            raw_stdout = proc.stdout or ""
            raw_stderr = (proc.stderr or "")[-4000:]
        except subprocess.TimeoutExpired as exc:
            worker_timed_out = True
            worker_rc = -1
            raw_stdout = (exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
            raw_stderr = (exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""))[-4000:]
        worker_wall = time.monotonic() - worker_t0

        worker_meta = {}
        if meta_json.exists():
            try:
                worker_meta = json.loads(meta_json.read_text(encoding="utf-8"))
            except Exception:
                worker_meta = {}

        grader_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        worker_rss_mib = float(worker_meta.get("worker_peak_rss_mib", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0))
        combined_rss_mib = round(grader_rss_mib + worker_rss_mib, 2)

        extra_meta["worker_wall_sec"] = round(worker_wall, 4)
        extra_meta["grader_peak_rss_mib"] = round(grader_rss_mib, 2)
        extra_meta["worker_peak_rss_mib"] = round(worker_rss_mib, 2)
        extra_meta["combined_peak_rss_mib"] = combined_rss_mib
        extra_meta["session_times_sec"] = worker_meta.get("session_times_sec", [])
        if raw_stderr:
            extra_meta["worker_stderr_tail"] = raw_stderr[-1000:]
        if worker_meta.get("error"):
            extra_meta["worker_error"] = worker_meta["error"][-2000:]

        # Family 2: runtime_pipeline
        w_checks = worker_meta.get("checks", {})
        stdout_silent = bool(w_checks.get("stdout_silent", False)) and (len(raw_stdout) == 0)
        worker_ok = (not worker_timed_out) and (worker_rc == 0) and bool(worker_meta.get("ok", False))

        cases.append({
            "family": "runtime_pipeline",
            "name": "worker_exit_clean",
            "passed": worker_ok,
            "detail": f"rc={worker_rc}, timeout={worker_timed_out}, err={(worker_meta.get('error') or '')[:200]}",
        })
        for cname in (
            "clean_import",
            "fixed_methods_intact",
            "two_stage_pipeline",
            "features_non_trivial",
            "spatial_non_identical",
            "output_gather_exact",
            "inputs_immutable",
            "methods_unmutated",
            "thread_cap_ok",
        ):
            cases.append({
                "family": "runtime_pipeline",
                "name": cname,
                "passed": bool(w_checks.get(cname, False)),
                "detail": "; ".join(worker_meta.get("details", [])[:5]) if not w_checks.get(cname, False) else "ok",
            })
        cases.append({
            "family": "runtime_pipeline",
            "name": "stdout_silent",
            "passed": stdout_silent,
            "detail": "silent" if stdout_silent else f"stdout leaked: {(raw_stdout + worker_meta.get('stdout_captured', ''))[:200]!r}",
        })

        # Family 3: physical_bounds_and_determinism (plus resource budgets)
        wall_ok = (not worker_timed_out) and (worker_wall <= WORKER_TIMEOUT_SEC)
        rss_ok = combined_rss_mib <= MAX_RSS_SUM_MIB
        cases.append({
            "family": "physical_bounds_and_determinism",
            "name": "worker_wall_budget",
            "passed": wall_ok,
            "value": round(worker_wall, 4),
            "ceiling": WORKER_TIMEOUT_SEC,
        })
        cases.append({
            "family": "physical_bounds_and_determinism",
            "name": "combined_rss_budget",
            "passed": rss_ok,
            "value": combined_rss_mib,
            "ceiling": MAX_RSS_SUM_MIB,
        })

        if not out_npz.exists() or not worker_ok:
            cases.append({
                "family": "physical_bounds_and_determinism",
                "name": "outputs_present",
                "passed": False,
                "detail": "worker did not produce valid outputs",
            })
            extra_meta["total_wall_sec"] = round(time.monotonic() - t_start, 4)
            write_results(cases, extra_meta)
            return 0

        # Evaluate outputs across all 8 sessions + repeat_s0
        per_session_results = []
        all_finite = True
        all_bounds = True
        min_norm_all = float("inf")
        max_norm_all = float("-inf")
        repeat_diff = float("inf")

        with np.load(out_npz) as out_data:
            if "s0" in out_data.files and "repeat_s0" in out_data.files:
                s0_arr = np.asarray(out_data["s0"], dtype=np.float64)
                r0_arr = np.asarray(out_data["repeat_s0"], dtype=np.float64)
                if s0_arr.shape == r0_arr.shape and np.isfinite(s0_arr).all() and np.isfinite(r0_arr).all():
                    repeat_diff = float(np.max(np.abs(s0_arr - r0_arr)))

            for i, truth in enumerate(hidden_truth):
                key = f"s{i}"
                if key not in out_data.files:
                    all_finite = False
                    all_bounds = False
                    continue
                Y = np.asarray(out_data[key], dtype=np.float64)
                if Y.shape != truth["X"].shape:
                    all_finite = False
                    all_bounds = False
                    continue
                res = compute_session_metrics(Y, truth)
                per_session_results.append(res)
                if not res["finite_ok"]:
                    all_finite = False
                if not res["bounds_ok"]:
                    all_bounds = False
                if np.isfinite(res["min_norm"]):
                    min_norm_all = min(min_norm_all, res["min_norm"])
                if np.isfinite(res["max_norm"]):
                    max_norm_all = max(max_norm_all, res["max_norm"])

        cases.append({
            "family": "physical_bounds_and_determinism",
            "name": "all_outputs_finite",
            "passed": all_finite and len(per_session_results) == len(hidden_truth),
            "detail": f"evaluated {len(per_session_results)}/{len(hidden_truth)} sessions",
        })
        cases.append({
            "family": "physical_bounds_and_determinism",
            "name": "hard_norm_bounds",
            "passed": all_bounds and len(per_session_results) == len(hidden_truth),
            "detail": f"min_norm={min_norm_all:.6f}, max_norm={max_norm_all:.6f}, allowed=[{MIN_NORM}, {MAX_NORM}]",
        })
        cases.append({
            "family": "physical_bounds_and_determinism",
            "name": "repeat_session0_determinism",
            "passed": bool(np.isfinite(repeat_diff) and repeat_diff <= MAX_REPEAT_DIFF),
            "value": repeat_diff,
            "ceiling": MAX_REPEAT_DIFF,
        })

        # Families 4..8: 4 regimes + Pooled (25 quantitative SLA checks)
        scope_to_family = {
            "Reference": "regime_reference",
            "Pickup": "regime_pickup",
            "Contact": "regime_contact",
            "Noise": "regime_noise",
            "Pooled": "pooled_sla",
        }
        metrics_summary = {}
        for scope, ceil_map in CEILINGS.items():
            metrics_summary[scope] = {}
            fam = scope_to_family[scope]
            for metric_name, ceiling in ceil_map.items():
                if len(per_session_results) == len(hidden_truth) and all_finite:
                    vals = [r["scopes"][scope][metric_name] for r in per_session_results]
                    mean_val = float(np.mean(vals))
                else:
                    mean_val = float("nan")
                passed = bool(np.isfinite(mean_val) and (mean_val <= ceiling))
                headroom_pct = ((ceiling - mean_val) / ceiling * 100.0) if np.isfinite(mean_val) else float("nan")
                metrics_summary[scope][metric_name] = {
                    "value": mean_val,
                    "ceiling": ceiling,
                    "headroom_pct": round(headroom_pct, 2) if np.isfinite(headroom_pct) else None,
                    "passed": passed,
                }
                cases.append({
                    "family": fam,
                    "name": f"{scope}_{metric_name}",
                    "passed": passed,
                    "value": mean_val,
                    "ceiling": ceiling,
                    "headroom_pct": round(headroom_pct, 2) if np.isfinite(headroom_pct) else None,
                })

        extra_meta["metrics"] = metrics_summary
        extra_meta["total_wall_sec"] = round(time.monotonic() - t_start, 4)
        write_results(cases, extra_meta)
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
