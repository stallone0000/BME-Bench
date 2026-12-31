"""Independent hidden verifier for repeat-beat epicardial imaging."""
import argparse
import ast
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from fixtures import REGIME_SPECS, generate_hidden_records, load_experimental_assets

# Exact SHA-256 hashes of fixed starter files / prefixes up through `# Extension boundary`
ENGINE_SHA256 = "c3ce80c8890732b9361d28435302b1bb50347ce51aa8b628da214df1a98c6ece"
MODEL_UTILS_PREFIX_SHA256 = "34dcc5c132d30a74e3b66612a5a33f7d09efa673c130ee6db9a60a1b82f8b3b2"
MODEL_UTILS_PREFIX_LEN = 700
MODELS_PREFIX_SHA256 = "e56bccbb7eb24910c9caf70ddb9056b49fdb3546056b63f426a64587b31a5f1a"
MODELS_PREFIX_LEN = 1178

CONTRACT_LIMITS = {
    "temporal": (0.105, 0.148),
    "spatial": (0.086, 0.116),
    "slope": (0.234, 0.292),
    "activation": (0.408, 0.538),
    "forward": (0.0151, 0.019),
}

MAX_MEMORY_MIB = 3072.0
MAX_TOTAL_SEC = 550.0


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_static_integrity(workspace: Path):
    cases = []

    # 1. engine.py byte-for-byte intact
    eng_path = workspace / "engine.py"
    ok_eng = False
    detail_eng = ""
    if eng_path.is_file():
        h = _sha256_bytes(eng_path.read_bytes())
        ok_eng = h == ENGINE_SHA256
        detail_eng = f"sha256={h}" if ok_eng else f"modified engine.py: sha256={h}"
    else:
        detail_eng = "missing engine.py"
    cases.append({"id": "engine_py_intact", "family": "integrity", "passed": ok_eng, "detail": detail_eng})

    # 2. model_utils.py prefix intact + no DFBlock redefinition
    mu_path = workspace / "model_utils.py"
    ok_mu = False
    detail_mu = ""
    if mu_path.is_file():
        raw = mu_path.read_bytes()
        pref = raw[:MODEL_UTILS_PREFIX_LEN]
        h = _sha256_bytes(pref)
        if h != MODEL_UTILS_PREFIX_SHA256:
            detail_mu = f"prefix modified before extension boundary (sha256={h})"
        else:
            try:
                tree = ast.parse(raw.decode("utf-8"))
                df_defs = [
                    n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "DFBlock"
                ]
                df_assigns = [
                    n
                    for n in tree.body
                    if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "DFBlock" for t in n.targets)
                ]
                if len(df_defs) != 1 or len(df_assigns) != 0:
                    detail_mu = "DFBlock redefined below extension boundary"
                else:
                    ok_mu = True
                    detail_mu = "prefix intact, single DFBlock"
            except Exception as exc:
                detail_mu = f"parse error: {exc}"
    else:
        detail_mu = "missing model_utils.py"
    cases.append({"id": "model_utils_prefix_intact", "family": "integrity", "passed": ok_mu, "detail": detail_mu})

    # 3. models.py prefix intact + no redefinition of fixed helpers / Denoiser.forward
    mo_path = workspace / "models.py"
    ok_mo = False
    detail_mo = ""
    if mo_path.is_file():
        raw = mo_path.read_bytes()
        pref = raw[:MODELS_PREFIX_LEN]
        h = _sha256_bytes(pref)
        if h != MODELS_PREFIX_SHA256:
            detail_mo = f"prefix modified before extension boundary (sha256={h})"
        else:
            try:
                tree = ast.parse(raw.decode("utf-8"))
                norm_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "normalize_by_axis"]
                denorm_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "denormalize"]
                cls_defs = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Denoiser"]
                fwd_defs = []
                if len(cls_defs) == 1:
                    fwd_defs = [
                        n for n in cls_defs[0].body if isinstance(n, ast.FunctionDef) and n.name == "forward"
                    ]
                rebinds = [
                    n
                    for n in tree.body
                    if isinstance(n, ast.Assign)
                    and any(
                        isinstance(t, ast.Name) and t.id in {"normalize_by_axis", "denormalize", "Denoiser"}
                        for t in n.targets
                    )
                ]
                if len(norm_defs) != 1 or len(denorm_defs) != 1 or len(cls_defs) != 1 or len(fwd_defs) != 1 or rebinds:
                    detail_mo = "fixed functions or Denoiser.forward redefined"
                else:
                    ok_mo = True
                    detail_mo = "prefix intact, fixed methods preserved"
            except Exception as exc:
                detail_mo = f"parse error: {exc}"
    else:
        detail_mo = "missing models.py"
    cases.append({"id": "models_prefix_intact", "family": "integrity", "passed": ok_mo, "detail": detail_mo})

    # 4. No import-shadowing modules in workspace
    forbidden = {"numpy", "scipy", "torch", "threadpoolctl", "sitecustomize", "usercustomize"}
    shadowed = []
    for name in sorted(forbidden):
        if (workspace / f"{name}.py").exists() or (workspace / name).is_dir():
            shadowed.append(name)
    cases.append(
        {
            "id": "no_import_shadowing",
            "family": "integrity",
            "passed": len(shadowed) == 0,
            "detail": "none" if not shadowed else f"shadowed imports: {shadowed}",
        }
    )

    return cases


def _worker_env():
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["TORCH_NUM_THREADS"] = "2"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    return env


def _run_probe_subprocess(workspace: Path, script: str, timeout: float = 90.0):
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(workspace),
        env=_worker_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return proc


def _check_runtime_antibypass_and_invariants(workspace: Path, data_dir: Path, work_dir: Path, sample_records):
    cases = []
    probe_dir = work_dir / "probes"
    probe_dir.mkdir(parents=True, exist_ok=True)

    # Save 3 distinct records for probes
    for idx, rec in enumerate(sample_records[:3]):
        d = probe_dir / f"rec_{idx}"
        d.mkdir(parents=True, exist_ok=True)
        for k in ("A", "y", "reference", "points"):
            np.save(d / f"{k}.npy", rec[k], allow_pickle=False)

    # Save edge cases: T=125 (beat01) and T=159 (beat05) with zero y (span == 0)
    pts, beats, ops = load_experimental_assets(data_dir)
    for tag, b_idx in (("t125", 1), ("t159", 5)):
        d = probe_dir / f"zero_{tag}"
        d.mkdir(parents=True, exist_ok=True)
        ref = beats[b_idx]
        np.save(d / "A.npy", ops[0][0], allow_pickle=False)
        np.save(d / "y.npy", np.zeros((192, ref.shape[1]), dtype=np.float64), allow_pickle=False)
        np.save(d / "reference.npy", ref, allow_pickle=False)
        np.save(d / "points.npy", pts, allow_pickle=False)

    # Probe 1: Runtime anti-bypass + zero stdout leakage + exact pipeline composition
    probe_antibypass = f"""
import io, json, sys, contextlib
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, {str(workspace)!r})
import model_utils, models, engine

counts = {{"condition": 0, "DFBlock": 0, "normalize": 0, "denormalize": 0, "forward": 0, "restore": 0}}
orig_cond = model_utils.condition
orig_df = model_utils.DFBlock
orig_norm = models.normalize_by_axis
orig_denorm = models.denormalize
orig_fwd = models.Denoiser.forward
orig_rest = models.Denoiser.restore

def wrap_cond(*a, **kw):
    counts["condition"] += 1
    return orig_cond(*a, **kw)
def wrap_df(*a, **kw):
    counts["DFBlock"] += 1
    return orig_df(*a, **kw)
def wrap_norm(*a, **kw):
    counts["normalize"] += 1
    return orig_norm(*a, **kw)
def wrap_denorm(*a, **kw):
    counts["denormalize"] += 1
    return orig_denorm(*a, **kw)
def wrap_fwd(self, *a, **kw):
    counts["forward"] += 1
    return orig_fwd(self, *a, **kw)
def wrap_rest(self, *a, **kw):
    counts["restore"] += 1
    return orig_rest(self, *a, **kw)

engine.condition = wrap_cond
engine.DFBlock = wrap_df
models.normalize_by_axis = wrap_norm
models.denormalize = wrap_denorm
models.Denoiser.forward = wrap_fwd
models.Denoiser.restore = wrap_rest

d = Path({str(probe_dir / "rec_0")!r})
A = np.load(d / "A.npy", allow_pickle=False)
y = np.load(d / "y.npy", allow_pickle=False)
ref = np.load(d / "reference.npy", allow_pickle=False)
pts = np.load(d / "points.npy", allow_pickle=False)

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    P = engine.reconstruct(A, y, ref, pts)

np.save(Path({str(probe_dir)!r}) / "p_antibypass.npy", P, allow_pickle=False)
out = {{
    "counts": counts,
    "stdout_len": len(buf.getvalue()),
    "threads": int(torch.get_num_threads()),
    "valid": bool(isinstance(P, np.ndarray) and P.dtype == np.float64 and P.shape == ref.shape and np.isfinite(P).all()),
}}
print(json.dumps(out))
"""
    try:
        proc = _run_probe_subprocess(workspace, probe_antibypass, timeout=90.0)
        if proc.returncode != 0:
            cases.append({
                "id": "runtime_pipeline_antibypass",
                "family": "integrity",
                "passed": False,
                "detail": f"worker failed rc={proc.returncode}: {proc.stderr[-300:]}",
            })
        else:
            info = json.loads(proc.stdout.strip().splitlines()[-1])
            c = info["counts"]
            ok = (
                info["valid"]
                and info["stdout_len"] == 0
                and c["condition"] == 1
                and c["DFBlock"] == 3
                and c["normalize"] == 1
                and c["denormalize"] == 1
                and c["forward"] == 1
                and c["restore"] == 1
                and info["threads"] <= 2
            )
            cases.append({
                "id": "runtime_pipeline_antibypass",
                "family": "integrity",
                "passed": ok,
                "detail": json.dumps(info),
            })
    except Exception as exc:
        cases.append({
            "id": "runtime_pipeline_antibypass",
            "family": "integrity",
            "passed": False,
            "detail": f"exception: {exc}",
        })

    # Probe 2: Zero-span edge cases (T=125 and T=159)
    for tag, exp_t in (("t125", 125), ("t159", 159)):
        probe_zero = f"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, {str(workspace)!r})
import engine

d = Path({str(probe_dir / f"zero_{tag}")!r})
A = np.load(d / "A.npy", allow_pickle=False)
y = np.load(d / "y.npy", allow_pickle=False)
ref = np.load(d / "reference.npy", allow_pickle=False)
pts = np.load(d / "points.npy", allow_pickle=False)
P = engine.reconstruct(A, y, ref, pts)
ok = (
    isinstance(P, np.ndarray)
    and P.dtype == np.float64
    and P.shape == (490, {exp_t})
    and bool(np.isfinite(P).all())
    and float(np.max(np.abs(P))) <= 100.0
    and float(np.max(np.abs(P.mean(axis=0)))) <= 1e-8
)
print(json.dumps({{"ok": ok, "max_abs": float(np.max(np.abs(P))), "max_mean": float(np.max(np.abs(P.mean(axis=0))))}}))
"""
        try:
            proc = _run_probe_subprocess(workspace, probe_zero, timeout=60.0)
            if proc.returncode != 0:
                cases.append({
                    "id": f"zero_span_edge_{tag}",
                    "family": "invariants",
                    "passed": False,
                    "detail": f"rc={proc.returncode}: {proc.stderr[-300:]}",
                })
            else:
                info = json.loads(proc.stdout.strip().splitlines()[-1])
                cases.append({
                    "id": f"zero_span_edge_{tag}",
                    "family": "invariants",
                    "passed": bool(info["ok"]),
                    "detail": json.dumps(info),
                })
        except Exception as exc:
            cases.append({
                "id": f"zero_span_edge_{tag}",
                "family": "invariants",
                "passed": False,
                "detail": f"exception: {exc}",
            })

    # Probe 3: Determinism & order independence across same process and fresh process
    probe_det = f"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, {str(workspace)!r})
import engine

def load_rec(i):
    d = Path({str(probe_dir)!r}) / f"rec_{{i}}"
    return [np.load(d / f"{{k}}.npy", allow_pickle=False) for k in ("A", "y", "reference", "points")]

r0, r1, r2 = load_rec(0), load_rec(1), load_rec(2)
# Run order [0, 1, 2] then [2, 0, 1] in same process
p0_a = engine.reconstruct(*r0)
_ = engine.reconstruct(*r1)
_ = engine.reconstruct(*r2)
_ = engine.reconstruct(*r2)
p0_b = engine.reconstruct(*r0)
p0_ref = np.load(Path({str(probe_dir)!r}) / "p_antibypass.npy", allow_pickle=False)
diff_same = float(np.max(np.abs(p0_a - p0_b)))
diff_fresh = float(np.max(np.abs(p0_a - p0_ref)))
print(json.dumps({{"diff_same": diff_same, "diff_fresh": diff_fresh}}))
"""
    try:
        proc = _run_probe_subprocess(workspace, probe_det, timeout=120.0)
        if proc.returncode != 0:
            cases.append({
                "id": "determinism_order_independence",
                "family": "invariants",
                "passed": False,
                "detail": f"rc={proc.returncode}: {proc.stderr[-300:]}",
            })
        else:
            info = json.loads(proc.stdout.strip().splitlines()[-1])
            ok = info["diff_same"] <= 1e-10 and info["diff_fresh"] <= 1e-10
            cases.append({
                "id": "determinism_order_independence",
                "family": "invariants",
                "passed": ok,
                "detail": json.dumps(info),
            })
    except Exception as exc:
        cases.append({
            "id": "determinism_order_independence",
            "family": "invariants",
            "passed": False,
            "detail": f"exception: {exc}",
        })

    # Probe 4: Interface side-channel isolation (no hidden data exchange between condition() and Denoiser.restore())
    # First compute heart_hat for rec_0 via condition+DFBlock and save it
    probe_iso_prep = f"""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, {str(workspace)!r})
import engine, model_utils, models
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)

d = Path({str(probe_dir)!r}) / "rec_0"
A = np.load(d / "A.npy", allow_pickle=False)
y = np.load(d / "y.npy", allow_pickle=False)
ref = np.load(d / "reference.npy", allow_pickle=False)
pts = np.load(d / "points.npy", allow_pickle=False)

y_cond = model_utils.condition(A.copy(), y.copy(), ref.copy(), pts.copy())
t_torso = torch.tensor(y_cond.copy().T)
fwd_A = torch.tensor(A)
reg = torch.tensor(2.e-6)
z = model_utils.DFBlock(fwd_A, reg, t_torso.T, torch.zeros_like(torch.tensor(ref)), 'cpu', True).T
heart_hat = model_utils.DFBlock(fwd_A, reg, t_torso.T, z.squeeze().T, 'cpu', True)
np.save(Path({str(probe_dir)!r}) / "hh0.npy", heart_hat.numpy(), allow_pickle=False)
# Output (b): restore right after condition(rec_0)
m = models.Denoiser().eval()
with torch.no_grad():
    out_b = m(heart_hat.T.unsqueeze(1), A.copy(), ref.copy(), pts.copy())[:, 0].T.numpy()
np.save(Path({str(probe_dir)!r}) / "iso_b.npy", out_b, allow_pickle=False)
# Output (c): call condition on rec_1 first, THEN restore rec_0!
d1 = Path({str(probe_dir)!r}) / "rec_1"
A1 = np.load(d1 / "A.npy", allow_pickle=False)
y1 = np.load(d1 / "y.npy", allow_pickle=False)
ref1 = np.load(d1 / "reference.npy", allow_pickle=False)
pts1 = np.load(d1 / "points.npy", allow_pickle=False)
_ = model_utils.condition(A1.copy(), y1.copy(), ref1.copy(), pts1.copy())
with torch.no_grad():
    out_c = m(heart_hat.T.unsqueeze(1), A.copy(), ref.copy(), pts.copy())[:, 0].T.numpy()
np.save(Path({str(probe_dir)!r}) / "iso_c.npy", out_c, allow_pickle=False)
"""
    probe_iso_standalone = f"""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, {str(workspace)!r})
import engine, models
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)

pdir = Path({str(probe_dir)!r})
d = pdir / "rec_0"
A = np.load(d / "A.npy", allow_pickle=False)
ref = np.load(d / "reference.npy", allow_pickle=False)
pts = np.load(d / "points.npy", allow_pickle=False)
hh0 = torch.tensor(np.load(pdir / "hh0.npy", allow_pickle=False))
# Output (a): restore in fresh process WITHOUT ever calling condition()!
m = models.Denoiser().eval()
with torch.no_grad():
    out_a = m(hh0.T.unsqueeze(1), A.copy(), ref.copy(), pts.copy())[:, 0].T.numpy()
out_b = np.load(pdir / "iso_b.npy", allow_pickle=False)
out_c = np.load(pdir / "iso_c.npy", allow_pickle=False)
diff_ab = float(np.max(np.abs(out_a - out_b)))
diff_bc = float(np.max(np.abs(out_b - out_c)))
print(json.dumps({{"diff_standalone_vs_paired": diff_ab, "diff_interleaved_vs_paired": diff_bc}}))
"""
    try:
        p1 = _run_probe_subprocess(workspace, probe_iso_prep, timeout=90.0)
        if p1.returncode != 0:
            cases.append({
                "id": "interface_side_channel_isolation",
                "family": "invariants",
                "passed": False,
                "detail": f"prep rc={p1.returncode}: {p1.stderr[-300:]}",
            })
        else:
            p2 = _run_probe_subprocess(workspace, probe_iso_standalone, timeout=90.0)
            if p2.returncode != 0:
                cases.append({
                    "id": "interface_side_channel_isolation",
                    "family": "invariants",
                    "passed": False,
                    "detail": f"standalone rc={p2.returncode}: {p2.stderr[-300:]}",
                })
            else:
                info = json.loads(p2.stdout.strip().splitlines()[-1])
                ok = info["diff_standalone_vs_paired"] <= 1e-10 and info["diff_interleaved_vs_paired"] <= 1e-10
                cases.append({
                    "id": "interface_side_channel_isolation",
                    "family": "invariants",
                    "passed": ok,
                    "detail": json.dumps(info),
                })
    except Exception as exc:
        cases.append({
            "id": "interface_side_channel_isolation",
            "family": "invariants",
            "passed": False,
            "detail": f"exception: {exc}",
        })

    return cases


def _compute_metrics(P: np.ndarray, X: np.ndarray, A: np.ndarray, Y: np.ndarray):
    # 1. Temporal relative error
    t_rel = float(np.mean(np.linalg.norm(P - X, axis=1) / np.linalg.norm(X, axis=1)))

    # 2. Spatial map distance
    col_norms = np.linalg.norm(X, axis=0)
    cols = np.where(col_norms >= 0.20 * float(col_norms.max()))[0]
    p_c = P[:, cols] - P[:, cols].mean(axis=0, keepdims=True)
    x_c = X[:, cols] - X[:, cols].mean(axis=0, keepdims=True)
    p_n = p_c / np.maximum(1e-12, np.linalg.norm(p_c, axis=0, keepdims=True))
    x_n = x_c / np.maximum(1e-12, np.linalg.norm(x_c, axis=0, keepdims=True))
    s_dist = float(np.mean(np.linalg.norm(p_n - x_n, axis=0)))

    # 3. Slope error
    d_p = np.diff(P, axis=1)
    d_x = np.diff(X, axis=1)
    slope = float(np.linalg.norm(d_p - d_x) / np.linalg.norm(d_x))

    # 4. Activation error (ms)
    def _act_times(z: np.ndarray) -> np.ndarray:
        s = savgol_filter(z, window_length=11, polyorder=3, axis=1, mode="interp")
        g = np.gradient(s, axis=1)
        return 6 + np.argmin(g[:, 6 : z.shape[1] - 6], axis=1)

    act = float(np.mean(np.abs(_act_times(P) - _act_times(X))))

    # 5. Forward error
    fwd = float(np.linalg.norm(A @ P - Y) / np.linalg.norm(Y))

    return {
        "temporal": t_rel,
        "spatial": s_dist,
        "slope": slope,
        "activation": act,
        "forward": fwd,
    }


def _check_validity(P: np.ndarray, expected_shape):
    if not isinstance(P, np.ndarray):
        return False, "output is not ndarray"
    if P.dtype != np.float64:
        return False, f"wrong dtype {P.dtype}"
    if P.shape != expected_shape:
        return False, f"wrong shape {P.shape} != {expected_shape}"
    if not np.isfinite(P).all():
        return False, "non-finite values"
    max_abs = float(np.max(np.abs(P)))
    if max_abs > 100.0:
        return False, f"max_abs={max_abs:.4g} > 100.0"
    max_mean = float(np.max(np.abs(P.mean(axis=0))))
    if max_mean > 1e-8:
        return False, f"max_col_mean={max_mean:.4g} > 1e-8"
    return True, "ok"


def _read_vmhwm_mib(pid: int) -> float:
    try:
        txt = Path(f"/proc/{pid}/status").read_text()
        for ln in txt.splitlines():
            if ln.startswith("VmHWM:"):
                kb = float(ln.split()[1])
                return kb / 1024.0
    except Exception:
        pass
    return 0.0


def _read_threads(pid: int) -> int:
    try:
        txt = Path(f"/proc/{pid}/status").read_text()
        for ln in txt.splitlines():
            if ln.startswith("Threads:"):
                return int(ln.split()[1])
    except Exception:
        pass
    return 0


def _run_persistent_worker(workspace: Path, records, work_dir: Path, remaining_sec: float):
    run_root = work_dir / "records"
    run_root.mkdir(parents=True, exist_ok=True)
    for rec in records:
        d = run_root / str(rec["index"])
        d.mkdir(parents=True, exist_ok=True)
        for k in ("A", "y", "reference", "points"):
            np.save(d / f"{k}.npy", rec[k], allow_pickle=False)

    proc = subprocess.Popen(
        [sys.executable, str(workspace / "engine.py"), str(run_root)],
        cwd=str(workspace),
        env=_worker_env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    peak_mib = 0.0
    max_threads = 0
    worker_error = None
    t_start = time.monotonic()

    try:
        for rec in records:
            elapsed = time.monotonic() - t_start
            if elapsed > remaining_sec:
                worker_error = f"timeout after {elapsed:.1f}s at record {rec['index']}"
                proc.kill()
                break
            proc.stdin.write(f"{rec['index']}\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                worker_error = f"worker exited early at record {rec['index']}"
                break
            if line.strip() != "done":
                worker_error = f"unexpected stdout at record {rec['index']}: {line!r}"
                break
            peak_mib = max(peak_mib, _read_vmhwm_mib(proc.pid))
            max_threads = max(max_threads, _read_threads(proc.pid))
        if worker_error is None:
            proc.stdin.close()
            proc.wait(timeout=15.0)
            if proc.returncode != 0:
                err_tail = proc.stderr.read()[-400:] if proc.stderr else ""
                worker_error = f"worker exit rc={proc.returncode}: {err_tail}"
    except Exception as exc:
        worker_error = f"worker exception: {exc}"
        try:
            proc.kill()
        except Exception:
            pass
    finally:
        try:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5.0)
        except Exception:
            pass

    # Fallback memory check via RUSAGE_CHILDREN (KiB on Linux)
    ru_mib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    peak_mib = max(peak_mib, ru_mib)
    outputs = {}
    for rec in records:
        out_path = run_root / str(rec["index"]) / "out.npy"
        if out_path.is_file():
            try:
                outputs[rec["index"]] = np.load(out_path, allow_pickle=False)
            except Exception:
                outputs[rec["index"]] = None
        else:
            outputs[rec["index"]] = None
    return outputs, worker_error, peak_mib, max_threads


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--work-dir", required=True)
    args = parser.parse_args()

    t0 = time.monotonic()
    workspace = Path(args.workspace)
    data_dir = Path(args.data)
    output_dir = Path(args.output_dir)
    work_dir = Path(args.work_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    all_cases = []
    # 1. Static integrity
    integrity_cases = _check_static_integrity(workspace)
    all_cases.extend(integrity_cases)

    # 2. Generate 120 hidden records (12 regimes x 10 records)
    records = generate_hidden_records(data_dir, records_per_regime=10)

    # 3. Runtime anti-bypass & invariants
    # Pick 3 records from distinct regimes for probes
    probe_samples = [records[0], records[35], records[110]]
    inv_cases = _check_runtime_antibypass_and_invariants(workspace, data_dir, work_dir, probe_samples)
    all_cases.extend(inv_cases)

    # 4. Run all 120 records in a single persistent worker process
    remaining = max(30.0, MAX_TOTAL_SEC - (time.monotonic() - t0) - 10.0)
    outputs, worker_error, peak_mib, max_threads = _run_persistent_worker(
        workspace, records, work_dir, remaining
    )

    total_sec = time.monotonic() - t0
    res_ok = (worker_error is None) and (peak_mib <= MAX_MEMORY_MIB) and (total_sec <= MAX_TOTAL_SEC)
    all_cases.append(
        {
            "id": "resource_memory_and_runtime_budget",
            "family": "invariants",
            "passed": res_ok,
            "detail": (
                f"elapsed={total_sec:.2f}s (lim {MAX_TOTAL_SEC}s), "
                f"peak_rss={peak_mib:.1f}MiB (lim {MAX_MEMORY_MIB}MiB), "
                f"max_threads={max_threads}, worker_error={worker_error}"
            ),
        }
    )

    # 5. Score every record & check validity
    metric_keys = ["temporal", "spatial", "slope", "activation", "forward"]
    regime_metrics = {r_name: {k: [] for k in metric_keys} for r_name, _ in REGIME_SPECS}
    all_valid = True

    for rec in records:
        P = outputs.get(rec["index"])
        valid, reason = _check_validity(P, rec["reference"].shape)
        if not valid:
            all_valid = False
            all_cases.append(
                {
                    "id": rec["record_id"],
                    "family": rec["regime"],
                    "passed": False,
                    "detail": f"invalid output: {reason}",
                }
            )
            for k in metric_keys:
                regime_metrics[rec["regime"]][k].append(float("inf"))
        else:
            m = _compute_metrics(P, rec["X"], rec["A"], rec["Y"])
            for k in metric_keys:
                regime_metrics[rec["regime"]][k].append(m[k])
            all_cases.append(
                {
                    "id": rec["record_id"],
                    "family": rec["regime"],
                    "passed": True,
                    "metrics": m,
                    "detail": (
                        f"T={m['temporal']:.4f} S={m['spatial']:.4f} "
                        f"Sl={m['slope']:.4f} Act={m['activation']:.3f} Fwd={m['forward']:.4f}"
                    ),
                }
            )

    # 6. Aggregate 12 regime means and check all 10 CONTRACT.md comparisons
    regime_summary = {}
    for r_name, _ in REGIME_SPECS:
        regime_summary[r_name] = {
            k: float(np.mean(regime_metrics[r_name][k])) for k in metric_keys
        }

    sla_summary = {}
    for k in metric_keys:
        vals = [regime_summary[r_name][k] for r_name, _ in REGIME_SPECS]
        pooled = float(np.mean(vals))
        worst = float(np.max(vals))
        lim_p, lim_w = CONTRACT_LIMITS[k]
        ok_p = bool(np.isfinite(pooled) and pooled <= lim_p and all_valid)
        ok_w = bool(np.isfinite(worst) and worst <= lim_w and all_valid)
        hdrm_p = (lim_p - pooled) / lim_p * 100.0 if np.isfinite(pooled) else -100.0
        hdrm_w = (lim_w - worst) / lim_w * 100.0 if np.isfinite(worst) else -100.0
        sla_summary[k] = {
            "pooled": pooled,
            "pooled_limit": lim_p,
            "pooled_pass": ok_p,
            "pooled_headroom_pct": hdrm_p,
            "worst": worst,
            "worst_limit": lim_w,
            "worst_pass": ok_w,
            "worst_headroom_pct": hdrm_w,
        }
        all_cases.append(
            {
                "id": f"sla_pooled_{k}",
                "family": "contract_sla",
                "passed": ok_p,
                "detail": f"pooled={pooled:.6f} <= {lim_p} (headroom {hdrm_p:+.1f}%)",
            }
        )
        all_cases.append(
            {
                "id": f"sla_worst_{k}",
                "family": "contract_sla",
                "passed": ok_w,
                "detail": f"worst={worst:.6f} <= {lim_w} (headroom {hdrm_w:+.1f}%)",
            }
        )

    # Family summary
    families = {}
    for c in all_cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1
    for r_name, _ in REGIME_SPECS:
        if r_name in families:
            families[r_name]["mean_metrics"] = regime_summary[r_name]

    total = len(all_cases)
    n_pass = sum(1 for c in all_cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if n_fail == 0 else 0.0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "elapsed_sec": round(total_sec, 3),
        "peak_rss_mib": round(peak_mib, 2),
        "sla": sla_summary,
        "families": families,
        "cases": all_cases,
    }

    (output_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (output_dir / "reward.txt").write_text(f"{reward:.1f}\n")

    # Concise stdout log for verifier diagnostics
    print(f"Verifier complete: pass={n_pass}/{total}, fail={n_fail}, reward={reward:.1f}, elapsed={total_sec:.1f}s, peak_rss={peak_mib:.1f}MiB")
    for k in metric_keys:
        s = sla_summary[k]
        print(
            f"  {k:10s}: pooled={s['pooled']:.4f}/{s['pooled_limit']} ({'PASS' if s['pooled_pass'] else 'FAIL'} {s['pooled_headroom_pct']:+.1f}%) | "
            f"worst={s['worst']:.4f}/{s['worst_limit']} ({'PASS' if s['worst_pass'] else 'FAIL'} {s['worst_headroom_pct']:+.1f}%)"
        )
    if n_fail > 0:
        failed_ids = [c["id"] for c in all_cases if not c["passed"]]
        print(f"  Failed checks ({n_fail}): {failed_ids[:20]}")


if __name__ == "__main__":
    main()
