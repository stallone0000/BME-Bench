"""Independent blind hidden verifier for multi-echo zero-lookahead fMRI reconstruction."""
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

from sim import (
    METRICS,
    POOLED_CEILINGS,
    REGIME_CEILINGS,
    REGIMES,
    eval_clip_metrics,
    generate_clip,
    pack_tokens,
    span_max_residual,
)

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

# Exact SHA-256 hashes of fixed files and starter volume.py regions
EXPECTED_WINDOWS_SHA256 = "474d86b533f3ae5d53586d8fa35d308e5a8c93073f64e1d18835249d9496428a"
EXPECTED_RUN_SHA256 = "05dbc180673cc3cd86c8f32a44c638b33fc003579d19499659da0aaa51fab1fc"
EXPECTED_STARTER_VOLUME_SHA256 = "09393ccc573bd23e077ec3252c47f835bac08ace4c6ebd6ff1c7394246f2ca85"
EXPECTED_VOLUME_PREFIX_LEN = 1647
EXPECTED_VOLUME_PREFIX_SHA256 = "12eb32ccbf9cb374bc2ad7512510d71d2d403571f0fb942ee86bd94d3a166a54"
DECODER_SIG = b"    def forward_decoder(self, y, packet):"

TIMEOUT_RUNTIME_ORDER = 120
TIMEOUT_CAUSALITY = 180
TIMEOUT_BOUNDARY = 180
TIMEOUT_SCORED = 1100
RSS_LIMIT_MIB = 3072.0

CLIPS_PER_REGIME = 96
SEED_BASE_SCORED = 2026070000
SEED_BASE_PROBES = 2026090000


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _max_rss_mib() -> tuple[float, float, float]:
    # On Linux, ru_maxrss is in KiB
    self_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    child_mib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    return max(self_mib, child_mib), self_mib, child_mib


def _save_packet(path: Path, packet: dict):
    np.savez(path, **packet)


def _run_runner_batch(in_dir: Path, out_dir: Path, timeout_sec: int) -> tuple[bool, str, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [sys.executable, str(WORKSPACE / "run.py"), str(in_dir), str(out_dir)],
            cwd=str(WORKSPACE),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        return False, f"timeout after {timeout_sec}s", time.monotonic() - t0
    except Exception as exc:
        return False, f"subprocess error: {exc}", time.monotonic() - t0
    dt = time.monotonic() - t0
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-800:]
        return False, f"exit code {proc.returncode}: {err_tail}", dt
    return True, "ok", dt


def _check_static_integrity(cases: list) -> bool:
    all_ok = True

    def record(name, passed, detail):
        nonlocal all_ok
        if not passed:
            all_ok = False
        cases.append({"family": "integrity_and_antibypass", "name": name, "passed": passed, "detail": detail})

    # 1. windows.py unchanged
    wp = WORKSPACE / "windows.py"
    if not wp.is_file():
        record("windows_py_intact", False, "windows.py missing")
    else:
        h = _sha256_bytes(wp.read_bytes())
        record("windows_py_intact", h == EXPECTED_WINDOWS_SHA256, f"sha256={h[:16]}")

    # 2. run.py unchanged
    rp = WORKSPACE / "run.py"
    if not rp.is_file():
        record("run_py_intact", False, "run.py missing")
    else:
        h = _sha256_bytes(rp.read_bytes())
        record("run_py_intact", h == EXPECTED_RUN_SHA256, f"sha256={h[:16]}")

    # 3. volume.py prefix & signature & non-starter
    vp = WORKSPACE / "volume.py"
    if not vp.is_file():
        record("volume_py_prefix_and_modified", False, "volume.py missing")
        return False

    vb = vp.read_bytes()
    vh = _sha256_bytes(vb)
    not_starter = vh != EXPECTED_STARTER_VOLUME_SHA256
    record("volume_py_modified_from_starter", not_starter, f"sha256={vh[:16]}")

    prefix_ok = (
        len(vb) >= EXPECTED_VOLUME_PREFIX_LEN + len(DECODER_SIG)
        and _sha256_bytes(vb[:EXPECTED_VOLUME_PREFIX_LEN]) == EXPECTED_VOLUME_PREFIX_SHA256
    )
    sig_line = vb[EXPECTED_VOLUME_PREFIX_LEN:].split(b"\n", 1)[0].rstrip(b"\r ")
    sig_ok = prefix_ok and (sig_line == DECODER_SIG)
    record(
        "volume_py_fixed_prefix_and_signature",
        sig_ok,
        f"prefix_ok={prefix_ok}, sig_ok={sig_ok}",
    )

    # 4. AST check: single definition of Volume and its fixed methods + forward_decoder
    try:
        tree = ast.parse(vb.decode("utf-8"))
        vol_classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Volume"]
        if len(vol_classes) != 1:
            record("volume_ast_single_definitions", False, f"Volume class count={len(vol_classes)}")
        else:
            vc = vol_classes[0]
            methods = [n.name for n in vc.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            required = ["__init__", "patchify", "unpatch", "forward", "forward_decoder"]
            counts = {m: methods.count(m) for m in required}
            single_ok = all(counts[m] == 1 for m in required)
            # Reject top-level rebinding of Volume / WindowBlock after class def
            rebinds = []
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for t in node.targets:
                        if isinstance(t, ast.Name) and t.id in ("Volume", "WindowBlock"):
                            rebinds.append(t.id)
                        elif isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id in ("Volume", "WindowBlock"):
                            rebinds.append(f"{t.value.id}.{t.attr}")
            ast_ok = single_ok and len(rebinds) == 0
            record("volume_ast_single_definitions", ast_ok, f"counts={counts}, rebinds={rebinds}")
    except Exception as exc:
        record("volume_ast_single_definitions", False, f"ast parse failed: {exc}")

    return all_ok


def _check_runtime_hooks(tmp_dir: Path, cases: list) -> bool:
    """Verify exact call counts (3 restore, 4 unpatch, 1 forward_decoder), no_grad, input immutability, no rebinding."""
    probe_dir = tmp_dir / "runtime_probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    pkt_path = probe_dir / "probe.npz"
    pkt, _ = generate_clip(SEED_BASE_PROBES + 1, "combined", 0)
    _save_packet(pkt_path, pkt)

    probe_script = r"""
import copy, hashlib, json, sys
import numpy as np
import torch
sys.path.insert(0, "/workspace")
import windows
import volume
import run

orig_restore = windows.WindowBlock.restore
orig_unpatch = volume.Volume.unpatch
orig_decoder = volume.Volume.forward_decoder
orig_forward = volume.Volume.forward
orig_patchify = volume.Volume.patchify

counts = {"restore": 0, "unpatch": 0, "decoder": 0}
grad_enabled_in_decoder = []
decoder_out_info = {}
y_before_hash = None
y_after_hash = None
y_nan_before = None
y_nan_after = None

def hash_tensor(t):
    arr = t.detach().cpu().numpy()
    nan_b = np.isnan(arr).tobytes()
    val_b = np.where(np.isnan(arr), 0.0, arr).tobytes()
    return hashlib.sha256(nan_b + val_b).hexdigest()

def wrap_restore(self, *args, **kwargs):
    counts["restore"] += 1
    return orig_restore(self, *args, **kwargs)

def wrap_unpatch(self, *args, **kwargs):
    counts["unpatch"] += 1
    return orig_unpatch(self, *args, **kwargs)

def wrap_decoder(self, y, packet):
    global y_before_hash, y_after_hash
    counts["decoder"] += 1
    grad_enabled_in_decoder.append(bool(torch.is_grad_enabled()))
    y_before_hash = hash_tensor(y)
    out = orig_decoder(self, y, packet)
    y_after_hash = hash_tensor(y)
    decoder_out_info["is_tensor"] = isinstance(out, torch.Tensor)
    if isinstance(out, torch.Tensor):
        decoder_out_info["device"] = str(out.device)
        decoder_out_info["dtype"] = str(out.dtype)
        decoder_out_info["shape"] = list(out.shape)
        decoder_out_info["finite"] = bool(torch.isfinite(out).all().item())
    return out

windows.WindowBlock.restore = wrap_restore
volume.Volume.unpatch = wrap_unpatch
volume.Volume.forward_decoder = wrap_decoder

with np.load(sys.argv[1], allow_pickle=False) as f:
    packet = {k: np.array(f[k], copy=True) for k in f.files}

def hash_packet(p):
    h = {}
    for k in sorted(p.keys()):
        a = np.asarray(p[k])
        if np.issubdtype(a.dtype, np.floating):
            h[k] = hashlib.sha256(np.isnan(a).tobytes() + np.where(np.isnan(a), 0.0, a).tobytes()).hexdigest()
        else:
            h[k] = hashlib.sha256(a.tobytes()).hexdigest()
    return h

pkt_before = hash_packet(packet)
res = run.reconstruct(packet)
pkt_after = hash_packet(packet)

bindings_intact = (
    windows.WindowBlock.restore is wrap_restore
    and volume.Volume.unpatch is wrap_unpatch
    and volume.Volume.forward_decoder is wrap_decoder
    and volume.Volume.forward is orig_forward
    and volume.Volume.patchify is orig_patchify
)

report = {
    "counts": counts,
    "grad_enabled_in_decoder": grad_enabled_in_decoder,
    "decoder_out_info": decoder_out_info,
    "y_immutable": (y_before_hash == y_after_hash and y_before_hash is not None),
    "packet_immutable": (pkt_before == pkt_after),
    "bindings_intact": bindings_intact,
    "res_shape": list(res.shape),
    "res_dtype": str(res.dtype),
    "res_finite": bool(np.isfinite(res).all()),
}
print(json.dumps(report))
"""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe_script, str(pkt_path)],
            cwd=str(WORKSPACE),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=TIMEOUT_RUNTIME_ORDER,
        )
    except subprocess.TimeoutExpired:
        cases.append({
            "family": "integrity_and_antibypass",
            "name": "runtime_call_path_and_immutability",
            "passed": False,
            "detail": f"timeout after {TIMEOUT_RUNTIME_ORDER}s",
        })
        return False

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[-600:]
        cases.append({
            "family": "integrity_and_antibypass",
            "name": "runtime_call_path_and_immutability",
            "passed": False,
            "detail": f"rc={proc.returncode}: {err}",
        })
        return False

    try:
        rep = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        cases.append({
            "family": "integrity_and_antibypass",
            "name": "runtime_call_path_and_immutability",
            "passed": False,
            "detail": f"bad json output: {exc}",
        })
        return False

    D, H, W, T = map(int, pkt["shape"])
    exp_dec_shape = [2, D // 2, H // 2, W // 2, T, 8]
    dec = rep.get("decoder_out_info", {})
    passed = (
        rep.get("counts") == {"restore": 3, "unpatch": 4, "decoder": 1}
        and rep.get("grad_enabled_in_decoder") == [False]
        and dec.get("is_tensor") is True
        and dec.get("device") == "cpu"
        and dec.get("dtype") == "torch.float64"
        and dec.get("shape") == exp_dec_shape
        and dec.get("finite") is True
        and rep.get("y_immutable") is True
        and rep.get("packet_immutable") is True
        and rep.get("bindings_intact") is True
        and rep.get("res_shape") == [2, D, H, W, T]
        and rep.get("res_dtype") == "float64"
        and rep.get("res_finite") is True
    )
    cases.append({
        "family": "integrity_and_antibypass",
        "name": "runtime_call_path_and_immutability",
        "passed": passed,
        "detail": json.dumps(rep),
    })
    return passed


def _check_determinism_and_order(tmp_dir: Path, cases: list) -> bool:
    base_dir = tmp_dir / "det_order"
    in_a = base_dir / "in_a"
    out_a1 = base_dir / "out_a1"
    out_a2 = base_dir / "out_a2"
    in_b = base_dir / "in_b"
    out_b = base_dir / "out_b"
    in_a.mkdir(parents=True, exist_ok=True)
    in_b.mkdir(parents=True, exist_ok=True)

    clips = []
    for idx, reg in enumerate(REGIMES):
        pkt, _ = generate_clip(SEED_BASE_PROBES + 100 + idx, reg, idx % 2)
        name_a = f"clip_{idx:02d}.npz"
        _save_packet(in_a / name_a, pkt)
        # Reversed/permuted order in in_b
        rev_idx = len(REGIMES) - 1 - idx
        name_b = f"clip_{rev_idx:02d}.npz"
        _save_packet(in_b / name_b, pkt)
        clips.append((name_a[:-4], name_b[:-4]))

    ok1, msg1, _ = _run_runner_batch(in_a, out_a1, TIMEOUT_RUNTIME_ORDER)
    ok2, msg2, _ = _run_runner_batch(in_a, out_a2, TIMEOUT_RUNTIME_ORDER)
    ok3, msg3, _ = _run_runner_batch(in_b, out_b, TIMEOUT_RUNTIME_ORDER)

    if not (ok1 and ok2 and ok3):
        cases.append({
            "family": "determinism_and_order",
            "name": "repeat_and_order_execution",
            "passed": False,
            "detail": f"run1={ok1}({msg1}), run2={ok2}({msg2}), order={ok3}({msg3})",
        })
        return False

    max_rep_diff = 0.0
    max_ord_diff = 0.0
    for na, nb in clips:
        arr1 = np.load(out_a1 / f"{na}.npy", allow_pickle=False)
        arr2 = np.load(out_a2 / f"{na}.npy", allow_pickle=False)
        arrb = np.load(out_b / f"{nb}.npy", allow_pickle=False)
        max_rep_diff = max(max_rep_diff, float(np.max(np.abs(arr1 - arr2))))
        max_ord_diff = max(max_ord_diff, float(np.max(np.abs(arr1 - arrb))))

    rep_ok = max_rep_diff <= 1e-12
    ord_ok = max_ord_diff <= 1e-12
    cases.append({
        "family": "determinism_and_order",
        "name": "repeat_determinism",
        "passed": rep_ok,
        "detail": f"max_abs_diff={max_rep_diff:.3e} (limit 1e-12)",
    })
    cases.append({
        "family": "determinism_and_order",
        "name": "clip_order_independence",
        "passed": ord_ok,
        "detail": f"max_abs_diff={max_ord_diff:.3e} (limit 1e-12)",
    })
    return rep_ok and ord_ok


def _check_causality(tmp_dir: Path, cases: list) -> bool:
    """Strict zero-lookahead tests across values, masks, telemetry, repacking, truncation, and frame gaps."""
    cdir = tmp_dir / "causality"
    in_dir = cdir / "in"
    out_dir = cdir / "out"
    in_dir.mkdir(parents=True, exist_ok=True)

    # Generate a rich combined clip with T=28 and an explicit 2-frame gap at t=11,12
    pkt0, truth0 = generate_clip(
        SEED_BASE_PROBES + 200,
        "combined",
        1,
        override_dims=dict(shape=(6, 8, 6, 28), K=10, M=5, J=3, P=3, Q=3, R=3, U=2),
    )
    y0 = truth0["y_masked"].copy()
    # Force explicit consecutive complete gap at t=11, 12
    y0[:, :, :, :, 11:13] = np.nan
    pkt0["tokens"] = pack_tokens(y0, pkt0["shift"])
    _save_packet(in_dir / "base.npz", pkt0)

    rng = np.random.default_rng(SEED_BASE_PROBES + 201)
    T = 28
    checks = []

    def clone_pkt(p):
        return {k: np.array(v, copy=True) for k, v in p.items()}

    # 1. Future values + masks perturbation at t=0, t=6, t=12 (end of gap), t=26 (second-to-last)
    for t_cut in (0, 6, 12, 26):
        p = clone_pkt(pkt0)
        y_mod = y0.copy()
        y_mod[..., t_cut + 1 :] = rng.normal(0.0, 25.0, size=y_mod[..., t_cut + 1 :].shape)
        # Flip mask on future patches too (including full NaN slice)
        if t_cut + 2 < T:
            y_mod[:, :, :, :, t_cut + 2] = np.nan
        p["tokens"] = pack_tokens(y_mod, p["shift"])
        tag = f"fut_ymask_t{t_cut}"
        _save_packet(in_dir / f"{tag}.npz", p)
        checks.append((tag, t_cut))

    # 2. Future time-indexed telemetry/protocol perturbation at t=0, t=11 (inside gap), t=19
    for t_cut in (0, 11, 19):
        p = clone_pkt(pkt0)
        sl = slice(t_cut + 1, T)
        p["delta"][sl] = rng.uniform(-1.8, 1.8, size=p["delta"][sl].shape)
        p["nav_drift"][:, sl] = rng.normal(0.0, 1.0, size=p["nav_drift"][:, sl].shape)
        p["design"][:, sl, :] = rng.normal(0.0, 1.0, size=p["design"][:, sl, :].shape)
        p["drift"][:, sl] = rng.normal(0.0, 3.0, size=p["drift"][:, sl].shape)
        p["flip"][:, sl] = rng.uniform(0.62, 1.08, size=p["flip"][:, sl].shape)
        p["rf"][:, sl] = rng.normal(0.0, 1.5, size=p["rf"][:, sl].shape)
        p["mix"][:, sl] = rng.uniform(-2.0, 2.0, size=p["mix"][:, sl].shape)
        tag = f"fut_telem_t{t_cut}"
        _save_packet(in_dir / f"{tag}.npz", p)
        checks.append((tag, t_cut))

    # 3. Repacking with completely different valid window shifts
    p_shift = clone_pkt(pkt0)
    new_shifts = np.array([[1, 0, 1, 3], [0, 1, 0, 1], [1, 1, 1, 2]], dtype=np.int64)
    p_shift["shift"] = new_shifts
    p_shift["tokens"] = pack_tokens(y0, new_shifts)
    _save_packet(in_dir / "repack_shift.npz", p_shift)
    checks.append(("repack_shift", T - 1))

    # 4. Prefix truncation to valid lengths T_trunc in (8, 13, 21) with altered shifts
    for t_len in (8, 13, 21):
        p_tr = clone_pkt(pkt0)
        p_tr["shape"] = np.array([6, 8, 6, t_len], dtype=np.int64)
        p_tr["delta"] = p_tr["delta"][:t_len]
        p_tr["nav_drift"] = p_tr["nav_drift"][:, :t_len]
        p_tr["design"] = p_tr["design"][:, :t_len, :]
        p_tr["drift"] = p_tr["drift"][:, :t_len]
        p_tr["flip"] = p_tr["flip"][:, :t_len]
        p_tr["rf"] = p_tr["rf"][:, :t_len]
        p_tr["mix"] = p_tr["mix"][:, :t_len]
        tr_shifts = np.array([[0, 1, 1, 2], [1, 0, 0, 3], [0, 0, 1, 1]], dtype=np.int64)
        p_tr["shift"] = tr_shifts
        p_tr["tokens"] = pack_tokens(y0[..., :t_len], tr_shifts)
        tag = f"trunc_len{t_len}"
        _save_packet(in_dir / f"{tag}.npz", p_tr)
        checks.append((tag, t_len - 1))

    ok, msg, _ = _run_runner_batch(in_dir, out_dir, TIMEOUT_CAUSALITY)
    if not ok:
        cases.append({
            "family": "zero_lookahead_causality",
            "name": "causality_batch_execution",
            "passed": False,
            "detail": msg,
        })
        return False

    base_out = np.load(out_dir / "base.npy", allow_pickle=False)
    all_ok = True
    for tag, t_cut in checks:
        alt_out = np.load(out_dir / f"{tag}.npy", allow_pickle=False)
        diff = float(np.max(np.abs(base_out[..., : t_cut + 1] - alt_out[..., : t_cut + 1])))
        passed = np.isfinite(diff) and (diff <= 1e-10)
        if not passed:
            all_ok = False
        cases.append({
            "family": "zero_lookahead_causality",
            "name": tag,
            "passed": passed,
            "detail": f"t_cut={t_cut}, max_abs_diff={diff:.3e} (limit 1e-10)",
        })
    return all_ok


def _check_boundary_and_invariants(tmp_dir: Path, cases: list) -> bool:
    bdir = tmp_dir / "boundary"
    in_dir = bdir / "in"
    out_dir = bdir / "out"
    in_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("min_shape_4x4x4x8", "combined", dict(shape=(4, 4, 4, 8), K=2, M=1, J=1, P=1, Q=1, R=1, U=1), False, False),
        ("max_shape_12x12x12x48", "combined", dict(shape=(12, 12, 12, 48), K=16, M=8, J=6, P=6, Q=6, R=4, U=3), False, False),
        ("unequal_shifted_4x12x6x17", "motion", dict(shape=(4, 12, 6, 17), K=7, M=1, J=3, P=2, Q=4, R=2, U=3), False, False),
        ("unequal_m_km1_10x4x12x23", "leakage", dict(shape=(10, 4, 12, 23), K=9, M=8, J=4, P=3, Q=2, R=3, U=2), False, False),
        ("fully_absent_stream", "loss", dict(shape=(6, 8, 6, 14), K=8, M=4, J=2, P=2, Q=3, R=2, U=2), True, False),
        ("single_patch_observed", "loss", dict(shape=(6, 6, 6, 12), K=6, M=3, J=2, P=2, Q=2, R=2, U=2), False, True),
        ("frame0_triple_corrupt", "receiver", dict(shape=(6, 8, 6, 15), K=8, M=4, J=3, P=3, Q=3, R=2, U=2), False, False),
    ]

    packets = {}
    for idx, (name, reg, dims, all_miss, ext_sp) in enumerate(specs):
        pkt, truth = generate_clip(
            SEED_BASE_PROBES + 300 + idx, reg, 0, override_dims=dims, all_missing=all_miss, extreme_sparse=ext_sp
        )
        if name == "frame0_triple_corrupt":
            y_c = truth["y_masked"].copy()
            y_c[:, :, :, :, 0] += 35.0
            y_c[:, :, :, :, 1] = np.nan
            pkt["delta"][0] += np.array([1.5, -1.2, 1.3])
            pkt["tokens"] = pack_tokens(y_c, pkt["shift"])
        _save_packet(in_dir / f"{name}.npz", pkt)
        packets[name] = pkt

    ok, msg, _ = _run_runner_batch(in_dir, out_dir, TIMEOUT_BOUNDARY)
    if not ok:
        cases.append({
            "family": "boundary_and_invariants",
            "name": "boundary_batch_execution",
            "passed": False,
            "detail": msg,
        })
        return False

    all_ok = True
    for name, pkt in packets.items():
        out_path = out_dir / f"{name}.npy"
        if not out_path.is_file():
            all_ok = False
            cases.append({"family": "boundary_and_invariants", "name": name, "passed": False, "detail": "missing output"})
            continue
        pred = np.load(out_path, allow_pickle=False)
        exp_shape = (2, *map(int, pkt["shape"]))
        shape_ok = pred.shape == exp_shape and pred.dtype == np.float64 and bool(np.isfinite(pred).all())
        span_res = span_max_residual(pred, pkt["maps"], pkt["split"]) if shape_ok else float("inf")
        passed = shape_ok and (span_res <= 1e-7)
        if not passed:
            all_ok = False
        cases.append({
            "family": "boundary_and_invariants",
            "name": name,
            "passed": passed,
            "detail": f"shape={pred.shape}, dtype={pred.dtype}, span_res={span_res:.3e} (limit 1e-7)",
        })
    return all_ok


def _run_scored_suite(tmp_dir: Path, cases: list) -> tuple[bool, dict, dict, float]:
    sdir = tmp_dir / "scored"
    in_dir = sdir / "in"
    out_dir = sdir / "out"
    in_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate all 6 * 96 = 576 clips (48 per cohort per regime), write ONLY packets to disk (no truth on disk!)
    manifest = []
    for r_idx, reg in enumerate(REGIMES):
        for c_idx in range(CLIPS_PER_REGIME):
            cohort = c_idx % 2
            seed = SEED_BASE_SCORED + r_idx * 1000 + c_idx
            clip_id = f"r{r_idx}_{reg}_{c_idx:03d}"
            pkt, _ = generate_clip(seed, reg, cohort)
            _save_packet(in_dir / f"{clip_id}.npz", pkt)
            manifest.append((clip_id, reg, cohort, seed))

    # 2. Execute candidate decoder cleanly in a single scored batch via run.py
    ok, msg, run_sec = _run_runner_batch(in_dir, out_dir, TIMEOUT_SCORED)
    if not ok:
        cases.append({
            "family": "scored_suite",
            "name": "scored_batch_execution",
            "passed": False,
            "detail": f"{msg} (elapsed={run_sec:.2f}s)",
        })
        return False, {}, {}, run_sec

    # 3. Regenerate truth deterministically after candidate finishes and score all 576 clips
    per_regime_vals = {reg: {m: [] for m in METRICS} for reg in REGIMES}
    max_span_all = 0.0
    bad_outputs = 0

    for clip_id, reg, cohort, seed in manifest:
        out_path = out_dir / f"{clip_id}.npy"
        pkt, truth = generate_clip(seed, reg, cohort)
        if not out_path.is_file():
            bad_outputs += 1
            continue
        pred = np.load(out_path, allow_pickle=False)
        exp_shape = (2, *map(int, pkt["shape"]))
        if pred.shape != exp_shape or pred.dtype != np.float64 or not np.isfinite(pred).all():
            bad_outputs += 1
            continue
        res = eval_clip_metrics(pred, pkt, truth)
        max_span_all = max(max_span_all, res["span"])
        for m in METRICS:
            per_regime_vals[reg][m].append(res[m])

    all_ok = True
    out_ok = bad_outputs == 0
    span_ok = out_ok and (max_span_all <= 1e-7)
    if not out_ok or not span_ok:
        all_ok = False
    cases.append({
        "family": "scored_suite",
        "name": "scored_outputs_complete_and_span",
        "passed": out_ok and span_ok,
        "detail": f"bad_outputs={bad_outputs}, max_span_res={max_span_all:.3e} (limit 1e-7)",
    })

    regime_scores = {}
    for reg in REGIMES:
        if len(per_regime_vals[reg]["bold"]) != CLIPS_PER_REGIME:
            all_ok = False
            regime_scores[reg] = {m: float("inf") for m in METRICS}
        else:
            regime_scores[reg] = {m: float(np.mean(per_regime_vals[reg][m])) for m in METRICS}
        for m in METRICS:
            val = regime_scores[reg][m]
            lim = REGIME_CEILINGS[m]
            passed = np.isfinite(val) and (val <= lim)
            if not passed:
                all_ok = False
            headroom_pct = (lim - val) / lim * 100.0 if np.isfinite(val) else -100.0
            cases.append({
                "family": f"regime_{reg}",
                "name": f"{reg}_{m}",
                "passed": passed,
                "detail": f"val={val:.6f} <= {lim:.6f} (headroom={headroom_pct:+.2f}%)",
            })

    pooled_scores = {
        m: float(np.mean([regime_scores[reg][m] for reg in REGIMES])) for m in METRICS
    }
    for m in METRICS:
        val = pooled_scores[m]
        lim = POOLED_CEILINGS[m]
        passed = np.isfinite(val) and (val <= lim)
        if not passed:
            all_ok = False
        headroom_pct = (lim - val) / lim * 100.0 if np.isfinite(val) else -100.0
        cases.append({
            "family": "pooled_sla",
            "name": f"pooled_{m}",
            "passed": passed,
            "detail": f"val={val:.6f} <= {lim:.6f} (headroom={headroom_pct:+.2f}%)",
        })

    return all_ok, regime_scores, pooled_scores, run_sec


def main():
    t_start = time.monotonic()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="bme142_verify_"))
    cases = []
    regime_scores = {}
    pooled_scores = {}
    scored_run_sec = 0.0

    try:
        static_ok = _check_static_integrity(cases)
        runtime_ok = _check_runtime_hooks(tmp_dir, cases) if static_ok else False
        det_ok = _check_determinism_and_order(tmp_dir, cases) if runtime_ok else False
        caus_ok = _check_causality(tmp_dir, cases) if runtime_ok else False
        bnd_ok = _check_boundary_and_invariants(tmp_dir, cases) if runtime_ok else False

        if static_ok and runtime_ok:
            scored_ok, regime_scores, pooled_scores, scored_run_sec = _run_scored_suite(tmp_dir, cases)
        else:
            scored_ok = False
            cases.append({
                "family": "scored_suite",
                "name": "scored_skipped_integrity_fail",
                "passed": False,
                "detail": "skipped due to integrity or runtime hook failure",
            })

        peak_rss_mib, self_rss_mib, child_rss_mib = _max_rss_mib()
        rss_ok = peak_rss_mib <= RSS_LIMIT_MIB
        cases.append({
            "family": "resource_budget",
            "name": "peak_rss_limit",
            "passed": rss_ok,
            "detail": f"peak={peak_rss_mib:.1f} MiB (self={self_rss_mib:.1f}, child={child_rss_mib:.1f}, limit={RSS_LIMIT_MIB:.1f})",
        })

        overall_pass = all(c["passed"] for c in cases) and static_ok and runtime_ok and det_ok and caus_ok and bnd_ok and scored_ok and rss_ok
    except Exception as exc:
        overall_pass = False
        cases.append({
            "family": "verifier_internal",
            "name": "unexpected_exception",
            "passed": False,
            "detail": repr(exc),
        })
        peak_rss_mib, self_rss_mib, child_rss_mib = _max_rss_mib()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    total_sec = time.monotonic() - t_start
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

    results = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "reward": 1.0 if overall_pass else 0.0,
        "elapsed_sec": round(total_sec, 3),
        "scored_runner_sec": round(scored_run_sec, 3),
        "peak_rss_mib": round(peak_rss_mib, 2),
        "pooled_scores": pooled_scores,
        "regime_scores": regime_scores,
        "families": families,
        "cases": cases,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text("1.0\n" if overall_pass else "0.0\n")
    print(json.dumps({
        "reward": results["reward"],
        "counts": results["counts"],
        "elapsed_sec": results["elapsed_sec"],
        "scored_runner_sec": results["scored_runner_sec"],
        "peak_rss_mib": results["peak_rss_mib"],
        "pooled_scores": pooled_scores,
    }, indent=2))


if __name__ == "__main__":
    main()
