#!/usr/bin/env python3
"""Evoked EEG imaging with intermittent background generators."""
import argparse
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

import numpy as np
from scipy.spatial.distance import cdist


PREFIX_SPECS = {
    "EEG_forward_model.py": {
        "marker": b"# EDIT BELOW\n",
        "prefix_len": 3264,
        "prefix_sha256": "e54dccefbd6721d7ba45012d02378acf304128d336b27506568082ed91aa705c",
        "class_name": "EEGforward",
        "method_name": "condition",
        "starter_arg": "volume",
        "forbidden_redefs": {
            "inverse_filter", "EEGforward", "forward", "forward_specific",
            "pseudo_inv_specific", "vector_to_volume", "volume_to_vector",
        },
    },
    "unet.py": {
        "marker": b"# EDIT BELOW\n",
        "prefix_len": 1405,
        "prefix_sha256": "0b33369c62f9f8f22ae4b062c50a8b051c76cdf199dbe803d09036e6fa644dc1",
        "class_name": "SpatialBlock",
        "method_name": "forward",
        "starter_arg": "features",
        "forbidden_redefs": {"QKVAttention", "SpatialBlock"},
    },
}

CEILINGS = {
    "Reference": {"Current": 0.44621, "Quiet": 0.11131, "Transport": 4.2016, "Peak": 0.3728, "Burst": 0.1828},
    "Pickup": {"Current": 0.44122, "Quiet": 0.11081, "Transport": 4.2497, "Peak": 0.35328, "Burst": 0.19896},
    "Contact": {"Current": 0.49997, "Quiet": 0.12081, "Transport": 4.7829, "Peak": 0.40325, "Burst": 0.2158},
    "Sparse": {"Current": 0.519, "Quiet": 0.15014, "Transport": 5.3386, "Peak": 0.37853, "Burst": 0.22786},
    "Pooled": {"Current": 0.46614, "Quiet": 0.12023, "Transport": 4.5413, "Peak": 0.36869, "Burst": 0.20216},
}

# Independent hidden session suite strictly within CONTRACT.md bounds:
# 4 acquisition regimes x 2 anatomical geometries (head0.npz, head1.npz).
HIDDEN_SESSIONS = [
    # Reference regime: high reference noise R=1.30, full montage M=61
    dict(id="ref_head0", regime="Reference", head="head0.npz", M=61, G=0.42, R=1.30, C=0.65,
         p_fault=0.35, nf_lo=0.12, nf_hi=0.28, w_lo=10.5, w_hi=26.0, t_split=256, lam=0.18),
    dict(id="ref_head1", regime="Reference", head="head1.npz", M=61, G=0.42, R=1.30, C=0.65,
         p_fault=0.35, nf_lo=0.12, nf_hi=0.28, w_lo=10.5, w_hi=26.0, t_split=384, lam=0.82),
    # Pickup regime: high cable pickup C=1.30
    dict(id="pick_head0", regime="Pickup", head="head0.npz", M=60, G=0.45, R=0.70, C=1.30,
         p_fault=0.45, nf_lo=0.15, nf_hi=0.30, w_lo=12.0, w_hi=28.0, t_split=288, lam=0.34),
    dict(id="pick_head1", regime="Pickup", head="head1.npz", M=60, G=0.45, R=0.70, C=1.30,
         p_fault=0.45, nf_lo=0.15, nf_hi=0.30, w_lo=12.0, w_hi=28.0, t_split=352, lam=0.76),
    # Contact regime: high fault probability p_fault=0.80, high gain spread G=0.50
    dict(id="cont_head0", regime="Contact", head="head0.npz", M=59, G=0.50, R=0.75, C=0.80,
         p_fault=0.80, nf_lo=0.15, nf_hi=0.29, w_lo=10.0, w_hi=27.0, t_split=320, lam=0.12),
    dict(id="cont_head1", regime="Contact", head="head1.npz", M=59, G=0.50, R=0.75, C=0.80,
         p_fault=0.80, nf_lo=0.15, nf_hi=0.29, w_lo=10.0, w_hi=27.0, t_split=256, lam=0.88),
    # Sparse regime: reduced montage M=50/53 + higher independent noise [0.18, 0.39]
    dict(id="spar_head0", regime="Sparse", head="head0.npz", M=50, G=0.35, R=0.60, C=0.70,
         p_fault=0.40, nf_lo=0.18, nf_hi=0.39, w_lo=12.0, w_hi=30.0, t_split=352, lam=0.42),
    dict(id="spar_head1", regime="Sparse", head="head1.npz", M=53, G=0.35, R=0.60, C=0.70,
         p_fault=0.40, nf_lo=0.18, nf_hi=0.39, w_lo=12.0, w_hi=30.0, t_split=288, lam=0.68),
]

MASTER_SEED = 959900093

SEVEN_DIRS = np.array([
    [1, 0, 0], [0, 1, 0], [0, 0, 1],
    [1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1],
], dtype=np.float64)
SEVEN_DIRS /= np.linalg.norm(SEVEN_DIRS, axis=1, keepdims=True)


def _strip_docstring(body):
    if (body and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)):
        return body[1:]
    return body


def _is_trivial_method_body(func_node, starter_arg_name):
    body = _strip_docstring(list(func_node.body))
    if not body:
        return True, "empty body"
    if len(body) == 1:
        stmt = body[0]
        if isinstance(stmt, ast.Pass):
            return True, "pass body"
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and stmt.value.value is Ellipsis:
            return True, "ellipsis body"
        if isinstance(stmt, ast.Return):
            if stmt.value is None:
                return True, "bare return None"
            if isinstance(stmt.value, ast.Name):
                arg_names = [a.arg for a in func_node.args.args]
                if stmt.value.id == starter_arg_name or (len(arg_names) >= 2 and stmt.value.id == arg_names[1]):
                    return True, f"bare return of starter argument ({stmt.value.id})"
                if len(arg_names) >= 3 and stmt.value.id == arg_names[2]:
                    return True, f"bare return of starter argument ({stmt.value.id})"
    return False, ""


def check_static_submission(workspace_dir):
    """Verify exact prefix integrity and non-trivial edits in both modules."""
    prefix_ok = True
    prefix_msgs = []
    ast_ok = True
    ast_msgs = []

    for fname, spec in PREFIX_SPECS.items():
        fpath = os.path.join(workspace_dir, fname)
        if not os.path.isfile(fpath) or os.path.islink(fpath):
            prefix_ok = False
            prefix_msgs.append(f"{fname}: missing or symlink")
            ast_ok = False
            continue
        with open(fpath, "rb") as f:
            raw = f.read()
        plen = spec["prefix_len"]
        if len(raw) < plen:
            prefix_ok = False
            prefix_msgs.append(f"{fname}: shorter than canonical prefix ({len(raw)} < {plen})")
            ast_ok = False
            continue
        prefix = raw[:plen]
        digest = hashlib.sha256(prefix).hexdigest()
        if not prefix.endswith(spec["marker"]) or digest != spec["prefix_sha256"]:
            prefix_ok = False
            prefix_msgs.append(f"{fname}: prefix through '# EDIT BELOW' was modified (sha256 mismatch)")

        try:
            text = raw.decode("utf-8")
            tree = ast.parse(text, filename=fname)
        except Exception as exc:
            ast_ok = False
            ast_msgs.append(f"{fname}: syntax/encoding error: {exc}")
            continue

        marker_line = raw[:plen].count(b"\n")  # 1-indexed line of `# EDIT BELOW`
        target_cls = None
        cls_count = 0
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == spec["class_name"]:
                target_cls = node
                cls_count += 1
            elif node.lineno > marker_line:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if node.name in spec["forbidden_redefs"]:
                        ast_ok = False
                        ast_msgs.append(f"{fname}: forbidden redefinition of {node.name} below edit marker")
        if cls_count != 1 or target_cls is None:
            ast_ok = False
            ast_msgs.append(f"{fname}: expected exactly 1 definition of class {spec['class_name']}, found {cls_count}")
            continue

        # Check methods inside target class below marker
        target_methods = []
        for node in target_cls.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.lineno > marker_line and node.name in spec["forbidden_redefs"]:
                    ast_ok = False
                    ast_msgs.append(f"{fname}: forbidden override of {spec['class_name']}.{node.name}")
                if node.name == spec["method_name"]:
                    target_methods.append(node)
        if not target_methods:
            ast_ok = False
            ast_msgs.append(f"{fname}: method {spec['class_name']}.{spec['method_name']} missing")
            continue
        method_node = target_methods[-1]
        if method_node.lineno <= marker_line:
            ast_ok = False
            ast_msgs.append(f"{fname}: {spec['method_name']} is not below '# EDIT BELOW'")
        triv, reason = _is_trivial_method_body(method_node, spec["starter_arg"])
        if triv:
            ast_ok = False
            ast_msgs.append(f"{fname}: {spec['class_name']}.{spec['method_name']} unchanged/trivial ({reason})")

    return (prefix_ok, "; ".join(prefix_msgs) or "canonical prefixes intact"), (ast_ok, "; ".join(ast_msgs) or "both stages modified cleanly")


def _stratified_uniform(rng, low, high, n):
    u = rng.random(n)
    vals = low + (high - low) * (np.arange(n, dtype=np.float64) + u) / float(n)
    rng.shuffle(vals)
    return vals


def generate_hidden_session(rng, tests_dir, cfg):
    head_path = os.path.join(tests_dir, cfg["head"])
    with np.load(head_path) as d:
        fields_full = d["fields"].astype(np.float64)
        xyz = d["xyz"].astype(np.float64)
        ijk = d["ijk"].astype(np.int64)

    M_full, N, _ = fields_full.shape[1:]
    M = int(cfg["M"])
    if M < M_full:
        keep = np.sort(rng.choice(M_full, size=M, replace=False))
        fields = np.ascontiguousarray(fields_full[:, keep, :, :])
    else:
        fields = np.ascontiguousarray(fields_full)

    B = 640
    # Every active site appears once or twice in random order
    extra = rng.choice(N, size=B - N, replace=False)
    centers = np.concatenate([np.arange(N, dtype=np.int64), extra])
    rng.shuffle(centers)

    # Uniform signed directions on S^2
    dirs = rng.normal(size=(B, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    widths = _stratified_uniform(rng, cfg["w_lo"], cfg["w_hi"], B)
    norms = _stratified_uniform(rng, 0.6, 1.6, B)

    D2 = cdist(xyz, xyz, metric="sqeuclidean")
    X = np.empty((B, N, 3), dtype=np.float64)
    for t in range(B):
        h = np.exp(-D2[centers[t]] / (2.0 * widths[t] ** 2))
        h /= np.linalg.norm(h)
        X[t] = (norms[t] * h)[:, None] * dirs[t][None, :]

    lam = float(cfg["lam"])
    L = (1.0 - lam) * fields[0] + lam * fields[1]
    V = np.einsum("mic,bic->bm", L, X)
    s = np.std(V, axis=1, ddof=0)

    # A synchronous background patch persists within each stimulation train.
    # Its polarity and burst timing are hidden. Noise is referred to the
    # evoked response alone, as in a controlled signal injection study.
    trains = B // 32
    bg_center = rng.choice(N, trains, replace=False)
    bg_width = _stratified_uniform(rng, 12., 26., trains)
    bg_dir = rng.normal(size=(trains, 3))
    bg_dir /= np.linalg.norm(bg_dir, axis=1, keepdims=True)
    h = np.exp(-D2[bg_center] / (2 * bg_width[:, None]**2))
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    background = np.einsum("mic,ti,tc->tm", L, h, bg_dir)
    background /= background.std(1, keepdims=True)
    envelope = np.zeros((trains, 32))
    for row in envelope:
        on = rng.choice(32, 20, replace=False)
        row[on] = _stratified_uniform(rng, 1.1, 1.9, 20) * rng.choice([-1.,1.], 20)
    active = envelope.ravel() != 0
    V = V + (s * envelope.ravel())[:, None] * background.repeat(32, axis=0)

    t_split = int(cfg["t_split"])
    g = np.empty((2, M), dtype=np.float64)
    k = np.empty((2, M), dtype=np.float64)
    for seg in range(2):
        raw_g = rng.uniform(-cfg["G"], cfg["G"], size=M)
        gs = np.exp(raw_g)
        g[seg] = gs / gs.mean()
        ks = rng.normal(size=M)
        ks -= ks.mean()
        k[seg] = ks / np.std(ks, ddof=0)

    raw_p = rng.uniform(-0.44, 0.44, size=M)
    prof = np.exp(raw_p)
    prof /= prof.mean()
    nfrac = _stratified_uniform(rng, cfg["nf_lo"], cfg["nf_hi"], B)
    noise = s[:, None] * nfrac[:, None] * prof[None, :]

    measured = np.empty((B, M), dtype=np.float64)
    for t in range(B):
        seg = 0 if t < t_split else 1
        u = rng.normal()
        v = rng.normal()
        e = rng.normal(size=M)
        fault = np.zeros(M, dtype=np.float64)
        if rng.random() < cfg["p_fault"]:
            cnt = int(rng.integers(1, 5))
            ch = rng.choice(M, size=cnt, replace=False)
            signs = rng.choice([-1.0, 1.0], size=cnt)
            mags = rng.uniform(1.5, 6.0, size=cnt)
            fault[ch] = signs * s[t] * mags
        measured[t] = (
            g[seg] * (V[t] + s[t] * cfg["R"] * u)
            + s[t] * cfg["C"] * v * k[seg]
            + noise[t] * e
            + fault
        )

    return {
        "fields": fields,
        "xyz": xyz,
        "ijk": ijk,
        "measured": measured,
        "noise": noise,
        "active": active,
        "L": L,
        "X": X,
    }


def evaluate_session(X, Y, L, xyz, active):
    B, N, _ = X.shape
    if Y.shape != (B, N, 3):
        return False, f"shape mismatch {Y.shape} != {(B, N, 3)}", None
    if not np.all(np.isfinite(Y)):
        return False, "non-finite component in gathered output", None

    frob_y = np.linalg.norm(Y, axis=(1, 2))
    min_f = float(frob_y.min())
    max_f = float(frob_y.max())
    if min_f < 0.05 or max_f > 4.0:
        bad_cnt = int(np.sum((frob_y < 0.05) | (frob_y > 4.0)))
        return False, f"hard Frobenius norm bound [0.05, 4.0] violated on {bad_cnt}/{B} events (min={min_f:.5g}, max={max_f:.5g})", None

    a = np.linalg.norm(X, axis=2)
    b = np.linalg.norm(Y, axis=2)
    cur = np.linalg.norm(Y - X, axis=(1, 2)) / np.linalg.norm(X, axis=(1, 2))

    p = a / a.sum(axis=1, keepdims=True)
    q = b / b.sum(axis=1, keepdims=True)
    peak = np.abs(b.max(axis=1) / a.max(axis=1) - 1.0)

    L_flat = L.reshape(L.shape[0], -1)
    LX = X.reshape(B, -1) @ L_flat.T
    LYX = (Y - X).reshape(B, -1) @ L_flat.T
    fld = np.linalg.norm(LYX, axis=1) / np.linalg.norm(LX, axis=1)

    tr = np.zeros(B, dtype=np.float64)
    for d in SEVEN_DIRS:
        z = xyz @ d
        order = np.argsort(z, kind="mergesort")
        zs = z[order]
        dz = np.diff(zs)
        ps = p[:, order]
        qs = q[:, order]
        cdf_diff = np.cumsum(ps - qs, axis=1)[:, :-1]
        tr += np.sum(np.abs(cdf_diff) * dz[None, :], axis=1)
    tr /= float(len(SEVEN_DIRS))

    metrics = {
        "Current": float(cur.mean()),
        "Quiet": float(fld[~active].mean()),
        "Transport": float(tr.mean()),
        "Peak": float(peak.mean()),
        "Burst": float(fld[active].mean()),
        "min_frob": min_f,
        "max_frob": max_f,
    }
    return True, "ok", metrics


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default="/workspace")
    parser.add_argument("--tests-dir", default="/tests")
    parser.add_argument("--out-dir", default="/logs/verifier")
    parser.add_argument("--worker-timeout", type=float, default=510.0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cases = []

    def add_case(family, case_id, passed, detail, metrics=None):
        entry = {
            "id": case_id,
            "family": family,
            "pass": bool(passed),
            "detail": str(detail),
        }
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)

    # Family 1: static integrity & anti-bypass checks
    (prefix_ok, prefix_msg), (ast_ok, ast_msg) = check_static_submission(args.workspace)
    add_case("F1_static_and_anti_bypass", "F1_prefix_integrity", prefix_ok, prefix_msg)
    add_case("F1_static_and_anti_bypass", "F1_both_stages_modified", ast_ok, ast_msg)

    stage_dir = tempfile.mkdtemp(prefix="bme276_stage_")
    ipc_dir = tempfile.mkdtemp(prefix="bme276_ipc_")

    worker_ok = False
    worker_report = None
    worker_stdout_empty = False
    worker_wall_sec = 0.0
    worker_peak_rss_mib = 0.0
    sessions_truth = {}

    try:
        if prefix_ok and ast_ok:
            for fname in ("EEG_forward_model.py", "unet.py"):
                shutil.copy2(os.path.join(args.workspace, fname), os.path.join(stage_dir, fname))

            # Generate all 8 hidden sessions independently in memory; write ONLY public inputs to ipc_dir
            ss = np.random.SeedSequence(MASTER_SEED)
            child_seeds = ss.spawn(len(HIDDEN_SESSIONS))
            manifest_calls = []
            for idx, (cfg, cseed) in enumerate(zip(HIDDEN_SESSIONS, child_seeds)):
                rng = np.random.default_rng(cseed)
                sess = generate_hidden_session(rng, args.tests_dir, cfg)
                sessions_truth[cfg["id"]] = {
                    "regime": cfg["regime"],
                    "active": sess["active"],
                    "L": sess["L"],
                    "X": sess["X"],
                    "xyz": sess["xyz"],
                }
                in_file = f"in_{idx:02d}_{cfg['id']}.npz"
                out_file = f"out_{idx:02d}_{cfg['id']}.npy"
                np.savez(
                    os.path.join(ipc_dir, in_file),
                    fields=sess["fields"],
                    xyz=sess["xyz"],
                    ijk=sess["ijk"],
                    measured=sess["measured"],
                    noise=sess["noise"],
                )
                manifest_calls.append({"call_id": cfg["id"], "in_file": in_file, "out_file": out_file})

            # Repeat first session after the other seven
            first_cfg = HIDDEN_SESSIONS[0]
            manifest_calls.append({
                "call_id": f"{first_cfg['id']}_repeat",
                "in_file": f"in_00_{first_cfg['id']}.npz",
                "out_file": f"out_rep_{first_cfg['id']}.npy",
            })

            manifest_path = os.path.join(ipc_dir, "manifest.json")
            res_path = os.path.join(ipc_dir, "worker_report.json")
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump({"calls": manifest_calls}, f)

            env = os.environ.copy()
            env.update({
                "OPENBLAS_NUM_THREADS": "2",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "TORCH_NUM_THREADS": "2",
                "NUMEXPR_NUM_THREADS": "2",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONHASHSEED": "0",
            })

            worker_script = os.path.join(args.tests_dir, "b_worker.py")
            cmd = [
                sys.executable, worker_script,
                "--stage-dir", stage_dir,
                "--ipc-dir", ipc_dir,
                "--manifest", manifest_path,
                "--result-json", res_path,
                "--protect-dirs", args.tests_dir, args.out_dir,
            ]
            t_w0 = time.monotonic()
            try:
                proc = subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                    timeout=args.worker_timeout,
                    check=False,
                )
                worker_wall_sec = time.monotonic() - t_w0
                worker_stdout_empty = (len(proc.stdout) == 0)
                if os.path.isfile(res_path):
                    with open(res_path, "r", encoding="utf-8") as f:
                        worker_report = json.load(f)
                    worker_peak_rss_mib = float(worker_report.get("peak_rss_mib", 0.0))
                    worker_ok = bool(worker_report.get("ok", False)) and proc.returncode == 0
                else:
                    worker_report = {
                        "ok": False,
                        "errors": [f"worker exited code {proc.returncode} without report; stderr={proc.stderr.decode('utf-8', 'replace')[-800:]}"],
                        "sessions": [],
                    }
                    worker_ok = False
            except subprocess.TimeoutExpired:
                worker_wall_sec = time.monotonic() - t_w0
                worker_stdout_empty = False
                worker_report = {"ok": False, "errors": [f"worker exceeded {args.worker_timeout}s wall timeout"], "sessions": []}
                worker_ok = False

            add_case(
                "F1_static_and_anti_bypass",
                "F1_worker_stdout_clean",
                worker_stdout_empty,
                "worker produced zero stdout" if worker_stdout_empty else "worker wrote to stdout (forbidden)",
            )
            w_errs = list(worker_report.get("errors", []))
            for s in worker_report.get("sessions", []):
                if not s.get("ok", False):
                    w_errs.append(f"{s['call_id']}: {'; '.join(s.get('errors', []))}")
            add_case(
                "F1_static_and_anti_bypass",
                "F1_two_stage_runtime_contract",
                worker_ok,
                "all 9 calls obeyed two-stage & pipeline invariants" if worker_ok else "; ".join(w_errs)[:1000],
            )
        else:
            add_case("F1_static_and_anti_bypass", "F1_worker_stdout_clean", False, "skipped due to static check failure")
            add_case("F1_static_and_anti_bypass", "F1_two_stage_runtime_contract", False, "skipped due to static check failure")

        # Evaluate all 8 sessions
        session_metrics = {}
        bounds_ok_all = True
        bounds_msgs = []
        y0_first = None
        y0_repeat = None

        for idx, cfg in enumerate(HIDDEN_SESSIONS):
            sid = cfg["id"]
            out_path = os.path.join(ipc_dir, f"out_{idx:02d}_{sid}.npy")
            if worker_ok and os.path.isfile(out_path):
                Y = np.load(out_path)
                if idx == 0:
                    y0_first = Y.copy()
                truth = sessions_truth[sid]
                ok, msg, met = evaluate_session(truth["X"], Y, truth["L"], truth["xyz"], truth["active"])
                if not ok:
                    bounds_ok_all = False
                    bounds_msgs.append(f"{sid}: {msg}")
                else:
                    session_metrics[sid] = met
            else:
                bounds_ok_all = False
                bounds_msgs.append(f"{sid}: missing worker output")

        rep_path = os.path.join(ipc_dir, f"out_rep_{HIDDEN_SESSIONS[0]['id']}.npy")
        if worker_ok and os.path.isfile(rep_path):
            y0_repeat = np.load(rep_path)

        # Families 2..5: Per-regime ceilings
        regime_to_family = {
            "Reference": "F2_regime_reference",
            "Pickup": "F3_regime_pickup",
            "Contact": "F4_regime_contact",
            "Sparse": "F5_regime_sparse",
        }
        regime_means = {}
        for regime, fam in regime_to_family.items():
            sids = [c["id"] for c in HIDDEN_SESSIONS if c["regime"] == regime]
            if all(sid in session_metrics for sid in sids):
                rm = {
                    k: float(np.mean([session_metrics[sid][k] for sid in sids]))
                    for k in ("Current", "Quiet", "Transport", "Peak", "Burst")
                }
                regime_means[regime] = rm
                for k, ceil in CEILINGS[regime].items():
                    val = rm[k]
                    passed = (val <= ceil)
                    headroom = 100.0 * (ceil - val) / ceil
                    add_case(
                        fam,
                        f"{fam}_{k.lower()}",
                        passed,
                        f"{regime} {k}={val:.6f} <= {ceil} (headroom {headroom:+.2f}%)",
                        {"value": val, "ceiling": ceil, "headroom_pct": round(headroom, 3)},
                    )
            else:
                for k, ceil in CEILINGS[regime].items():
                    add_case(fam, f"{fam}_{k.lower()}", False, f"{regime} {k}: missing valid session outputs", {"ceiling": ceil})

        # Family 6: Pooled ceilings & physical hard bounds
        add_case(
            "F6_pooled_and_physical_bounds",
            "F6_hard_norm_and_finiteness_bounds",
            bounds_ok_all and len(session_metrics) == len(HIDDEN_SESSIONS),
            "all 5120 events finite with 0.05 <= ||Y||_F <= 4.0" if (bounds_ok_all and len(session_metrics) == len(HIDDEN_SESSIONS)) else "; ".join(bounds_msgs)[:1000],
        )
        pooled_means = {}
        if len(session_metrics) == len(HIDDEN_SESSIONS):
            for k, ceil in CEILINGS["Pooled"].items():
                val = float(np.mean([session_metrics[c["id"]][k] for c in HIDDEN_SESSIONS]))
                pooled_means[k] = val
                passed = (val <= ceil)
                headroom = 100.0 * (ceil - val) / ceil
                add_case(
                    "F6_pooled_and_physical_bounds",
                    f"F6_pooled_{k.lower()}",
                    passed,
                    f"Pooled {k}={val:.6f} <= {ceil} (headroom {headroom:+.2f}%)",
                    {"value": val, "ceiling": ceil, "headroom_pct": round(headroom, 3)},
                )
        else:
            for k, ceil in CEILINGS["Pooled"].items():
                add_case("F6_pooled_and_physical_bounds", f"F6_pooled_{k.lower()}", False, f"Pooled {k}: incomplete session outputs", {"ceiling": ceil})

        # Family 7: Repeat determinism, thread cap, wall time, peak RSS
        if y0_first is not None and y0_repeat is not None and y0_first.shape == y0_repeat.shape:
            max_diff = float(np.max(np.abs(y0_first - y0_repeat)))
            det_ok = bool(np.isfinite(max_diff) and max_diff <= 1e-7)
            add_case(
                "F7_determinism_and_resources",
                "F7_repeat_determinism",
                det_ok,
                f"repeat max_abs_diff={max_diff:.3e} <= 1e-7",
                {"max_abs_diff": max_diff, "limit": 1e-7},
            )
        else:
            add_case("F7_determinism_and_resources", "F7_repeat_determinism", False, "missing session 0 or repeat output")

        max_threads = int(worker_report.get("max_torch_threads", 99)) if worker_report else 99
        threads_ok = worker_ok and max_threads <= 2
        add_case(
            "F7_determinism_and_resources",
            "F7_thread_limit",
            threads_ok,
            f"max_torch_threads={max_threads} <= 2",
            {"max_torch_threads": max_threads, "limit": 2},
        )

        wall_ok = worker_ok and (worker_wall_sec <= args.worker_timeout)
        add_case(
            "F7_determinism_and_resources",
            "F7_worker_wall_time",
            wall_ok,
            f"worker_wall_sec={worker_wall_sec:.2f} <= {args.worker_timeout:.1f}",
            {"worker_wall_sec": round(worker_wall_sec, 3), "limit": args.worker_timeout},
        )

        grader_peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        total_rss_mib = round(grader_peak_rss_mib + worker_peak_rss_mib, 2)
        rss_ok = worker_ok and (total_rss_mib <= 3072.00)
        add_case(
            "F7_determinism_and_resources",
            "F7_peak_rss_budget",
            rss_ok,
            f"peak_rss_sum={total_rss_mib:.2f} MiB (grader={grader_peak_rss_mib:.2f}, worker={worker_peak_rss_mib:.2f}) <= 3072.00 MiB",
            {
                "total_rss_mib": total_rss_mib,
                "grader_rss_mib": round(grader_peak_rss_mib, 2),
                "worker_rss_mib": round(worker_peak_rss_mib, 2),
                "limit_mib": 3072.00,
            },
        )

        # Build family summary & final outputs
        families = {}
        for c in cases:
            f = c["family"]
            if f not in families:
                families[f] = {"total": 0, "pass": 0, "fail": 0, "passed": True}
            families[f]["total"] += 1
            if c["pass"]:
                families[f]["pass"] += 1
            else:
                families[f]["fail"] += 1
                families[f]["passed"] = False

        total = len(cases)
        passed_cnt = sum(1 for c in cases if c["pass"])
        failed_cnt = total - passed_cnt
        reward = 1.0 if (total > 0 and failed_cnt == 0) else 0.0

        results = {
            "counts": {"total": total, "pass": passed_cnt, "fail": failed_cnt},
            "reward": reward,
            "families": families,
            "cases": cases,
            "summary": {
                "grader_wall_sec": round(time.monotonic() - started, 3),
                "regimes": regime_means,
                "pooled": pooled_means,
                "sessions": session_metrics,
                "worker_wall_sec": round(worker_wall_sec, 3),
                "total_rss_mib": total_rss_mib,
            },
        }

        with open(os.path.join(args.out_dir, "results.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        with open(os.path.join(args.out_dir, "reward.txt"), "w", encoding="utf-8") as f:
            f.write(f"{reward:.1f}\n")
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
        shutil.rmtree(ipc_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
