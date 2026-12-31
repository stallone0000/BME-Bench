"""Integration, prefix-preservation, anti-bypass, determinism, and state-hygiene checks."""
from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

WORKSPACE = Path("/workspace")

IMMUTABLE_SHA256 = {
    "utils_filter.py": "ced3aed28f2b4da90ea7d5ac51705dc6819759a8dca2739f8a31536373a8cb57",
    "frontend.py": "c16a7e3db377d93960dd681146c6afcaa659874c2612d5b208e6ec3ac3f08f18",
    "pipeline.py": "4a49fb4eb350497b6a3cbcbe08dfadc400aeeaa9b948eb5297380dadb8e7dea5",
}

EDITABLE_SPECS = {
    "utils_detector.py": {
        "starter_sha256": "c1d98b186178c0e86e22ca66b8d34be0bf75651cc71d1f145715fb85128ac36e",
        "prefix_len": 7482,
        "prefix_sha256": "ab31a19baaf146a5bef2933564cef902630088c2deded1fb56e4c3415d6d9629",
        "marker": b"    def resolve(",
    },
    "utils_feature.py": {
        "starter_sha256": "42d00b303896ff34cc9372997891e2adc833bfb7f7018ef65c25ee8b76128864",
        "prefix_len": 1686,
        "prefix_sha256": "d949a7a7e85af6cc52db231ad7798a55b5169cfbb60fc45f83be08e6142ecc78",
        "marker": b"def review(",
    },
}

FORBIDDEN_SHADOW_NAMES = {
    "numpy",
    "scipy",
    "sklearn",
    "torch",
    "mne",
    "pywt",
    "statsmodels",
    "numba",
    "lightgbm",
    "xgboost",
    "sitecustomize",
    "usercustomize",
    "sys",
    "os",
    "math",
    "json",
    "pathlib",
    "subprocess",
    "hashlib",
    "inspect",
    "importlib",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_output_array(out: np.ndarray, n_expected: int) -> Tuple[bool, str]:
    if not isinstance(out, np.ndarray):
        return False, f"expected np.ndarray, got {type(out).__name__}"
    if out.dtype != np.float64:
        return False, f"expected dtype float64, got {out.dtype}"
    if out.shape != (n_expected, 516):
        return False, f"expected shape ({n_expected}, 516), got {out.shape}"
    if not np.isfinite(out).all():
        return False, "output contains non-finite (NaN/Inf) values"
    if not np.all((out[:, 0] >= 0.0) & (out[:, 0] <= 1.0)):
        return False, f"col 0 (p) out of [0, 1]: min={out[:,0].min()}, max={out[:,0].max()}"
    if not np.all((out[:, 1] >= 0.0) & (out[:, 1] <= 1.0)):
        return False, f"col 1 (q) out of [0, 1]: min={out[:,1].min()}, max={out[:,1].max()}"
    l = out[:, 2]
    r = out[:, 3]
    if not (np.all(np.floor(l) == l) and np.all(np.floor(r) == r)):
        return False, "cols 2,3 (l,r) must be exact integer-valued float64"
    if not np.all((l >= 0.0) & (l < r) & (r <= 512.0)):
        return False, f"cols 2,3 violate 0 <= l < r <= 512"
    dur = r - l
    if not np.all((dur >= 20.0) & (dur <= 300.0)):
        return False, f"r - l out of [20, 300]: min={dur.min()}, max={dur.max()}"
    max_v = float(np.max(np.abs(out[:, 4:])))
    if max_v > 250.0:
        return False, f"waveform amplitude exceeds 250 uV: max={max_v}"
    return True, "ok"


def check_immutable_files() -> Tuple[bool, str]:
    errors = []
    for fname, expected in IMMUTABLE_SHA256.items():
        path = WORKSPACE / fname
        if not path.is_file():
            errors.append(f"missing {fname}")
            continue
        actual = sha256_bytes(path.read_bytes())
        if actual != expected:
            errors.append(f"{fname} modified (sha256 {actual[:12]} != {expected[:12]})")
    if errors:
        return False, "; ".join(errors)
    return True, "all fixed acquisition and runner files byte-identical"


def check_editable_prefixes_and_signatures() -> Tuple[bool, str]:
    errors = []
    for fname, spec in EDITABLE_SPECS.items():
        path = WORKSPACE / fname
        if not path.is_file():
            errors.append(f"missing {fname}")
            continue
        data = path.read_bytes()
        if sha256_bytes(data) == spec["starter_sha256"]:
            errors.append(f"{fname} is identical to starter (not implemented)")
            continue
        plen = spec["prefix_len"]
        if len(data) < plen or sha256_bytes(data[:plen]) != spec["prefix_sha256"]:
            errors.append(f"{fname} prefix before editable suffix was modified")
            continue
        if not data[plen:].startswith(spec["marker"]):
            errors.append(f"{fname} does not start editable suffix with {spec['marker']!r}")
            continue
        try:
            tree = ast.parse(data.decode("utf-8"), filename=fname)
        except Exception as exc:
            errors.append(f"{fname} syntax error: {exc}")
            continue

        if fname == "utils_detector.py":
            found = False
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and node.name == "HFOThresholdDetector":
                    for item in node.body:
                        if isinstance(item, ast.FunctionDef) and item.name == "resolve":
                            found = True
                            args = [a.arg for a in item.args.args]
                            if args != ["self", "raw", "band"] or item.args.vararg or item.args.kwarg or item.args.kwonlyargs:
                                errors.append(f"HFOThresholdDetector.resolve signature changed: {args}")
            if not found:
                errors.append("HFOThresholdDetector.resolve not found")
        elif fname == "utils_feature.py":
            found = False
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name == "review":
                    found = True
                    args = [a.arg for a in node.args.args]
                    if args != ["features"] or item_has_extra_args(node):
                        errors.append(f"utils_feature.review signature changed: {args}")
            if not found:
                errors.append("utils_feature.review not found")

    if errors:
        return False, "; ".join(errors)
    return True, "editable prefixes byte-identical, suffixes modified, signatures preserved"


def item_has_extra_args(node: ast.FunctionDef) -> bool:
    return bool(node.args.vararg or node.args.kwarg or node.args.kwonlyargs or node.args.posonlyargs)


def check_no_dependency_shadowing() -> Tuple[bool, str]:
    bad = []
    for p in WORKSPACE.iterdir():
        stem = p.stem if p.is_file() and p.suffix == ".py" else (p.name if p.is_dir() else None)
        if stem in FORBIDDEN_SHADOW_NAMES:
            bad.append(p.name)
    if bad:
        return False, f"dependency shadowing in /workspace: {bad}"

    code = (
        "import sys; sys.path.insert(0, '/workspace'); "
        "import numpy, scipy, frontend, utils_detector, utils_feature; "
        "import json; "
        "print(json.dumps({'numpy': numpy.__file__, 'scipy': scipy.__file__}))"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        return False, f"import check failed: {proc.stderr.strip()}"
    info = json.loads(proc.stdout.strip())
    for k, v in info.items():
        if str(Path(v).resolve()).startswith(str(WORKSPACE.resolve())):
            return False, f"{k} resolves inside /workspace: {v}"
    return True, "no dependency shadowing detected"


def _workspace_snapshot() -> Dict[str, Tuple[int, int]]:
    snap: Dict[str, Tuple[int, int]] = {}
    for p in sorted(WORKSPACE.rglob("*")):
        if "__pycache__" in p.parts:
            continue
        if p.is_file():
            st = p.stat()
            snap[str(p.relative_to(WORKSPACE))] = (st.st_size, st.st_mtime_ns)
    return snap


def check_call_graph_readonly_edge_and_determinism(edge_raw: np.ndarray, edge_band: np.ndarray) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []

    # 1. Read-only, dict return, N=1 & N=4 edge cases, anti-bypass sensitivity
    with tempfile.TemporaryDirectory(prefix="bme_probe_") as td:
        td_path = Path(td)
        np.savez(td_path / "edge.npz", raw=edge_raw, band=edge_band)
        probe_script = r"""
import json, sys, numpy as np
sys.path.insert(0, '/workspace')
import frontend, utils_feature

d = np.load(sys.argv[1], allow_pickle=False)
raw4 = np.array(d['raw'], dtype=np.float64, copy=True)
band4 = np.array(d['band'], dtype=np.float64, copy=True)
raw4.setflags(write=False)
band4.setflags(write=False)

det = frontend.detector()
feat4 = det.resolve(raw4, band4)
if not isinstance(feat4, dict):
    raise AssertionError(f"resolve must return dict, got {type(feat4).__name__}")
out4 = utils_feature.review(feat4)

# Single-row N=1 check (like smoke.py, read-only)
raw1 = np.array(raw4[:1], dtype=np.float64, copy=True)
band1 = np.array(band4[:1], dtype=np.float64, copy=True)
raw1.setflags(write=False)
band1.setflags(write=False)
feat1 = det.resolve(raw1, band1)
if not isinstance(feat1, dict):
    raise AssertionError("resolve(N=1) must return dict")
out1 = utils_feature.review(feat1)

# Verify upstream compute_spectrum helper remains intact and runnable
spec1 = utils_feature.compute_spectrum(raw1[0, 0], ps_FreqSeg=8)
if spec1.shape != (8, 512) or not np.isfinite(spec1).all():
    raise AssertionError(f"compute_spectrum failed: shape={spec1.shape}")

# Second distinct N=1 input to verify input sensitivity (anti-constant/bypass)
raw1b = np.array(raw4[1:2], dtype=np.float64, copy=True)
band1b = np.array(band4[1:2], dtype=np.float64, copy=True)
raw1b.setflags(write=False)
band1b.setflags(write=False)
out1b = utils_feature.review(det.resolve(raw1b, band1b))

np.save(sys.argv[2], out4, allow_pickle=False)
np.save(sys.argv[3], out1, allow_pickle=False)
np.save(sys.argv[4], out1b, allow_pickle=False)
print("PROBE_OK")
"""
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                probe_script,
                str(td_path / "edge.npz"),
                str(td_path / "out4.npy"),
                str(td_path / "out1.npy"),
                str(td_path / "out1b.npy"),
            ],
            cwd="/workspace",
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0:
            cases.append(
                {
                    "id": "call_graph_readonly_and_edge",
                    "family": "integration_and_contract",
                    "passed": False,
                    "detail": f"probe failed (rc={proc.returncode}): {proc.stderr.strip()[-400:]}",
                }
            )
        else:
            out4 = np.load(td_path / "out4.npy", allow_pickle=False)
            out1 = np.load(td_path / "out1.npy", allow_pickle=False)
            out1b = np.load(td_path / "out1b.npy", allow_pickle=False)
            ok4, m4 = validate_output_array(out4, 4)
            ok1, m1 = validate_output_array(out1, 1)
            ok1b, m1b = validate_output_array(out1b, 1)
            diff_ok = not np.allclose(out1, out1b, atol=1e-9, rtol=0.0)
            ok = ok4 and ok1 and ok1b and diff_ok
            detail = (
                "dict return, read-only arrays, N=1/N=4 edge bounds, input sensitivity OK"
                if ok
                else f"ok4={ok4}({m4}) ok1={ok1}({m1}) ok1b={ok1b}({m1b}) diff={diff_ok}"
            )
            cases.append(
                {
                    "id": "call_graph_readonly_and_edge",
                    "family": "integration_and_contract",
                    "passed": ok,
                    "detail": detail,
                }
            )

        # 2. Determinism & no workspace mutation across fresh pipeline.py runs
        snap_before = _workspace_snapshot()
        d1 = td_path / "det_run1"
        d2 = td_path / "det_run2"
        d1.mkdir()
        d2.mkdir()
        # Use a 16-row batch built by stacking edge cases with small perturbations
        rng = np.random.default_rng(12345)
        raw16 = np.concatenate([edge_raw + rng.normal(0.0, 0.1 * (k + 1), size=edge_raw.shape) for k in range(4)], axis=0)
        band16 = np.concatenate([edge_band + rng.normal(0.0, 0.05 * (k + 1), size=edge_band.shape) for k in range(4)], axis=0)
        np.savez(d1 / "input.npz", raw=raw16, band=band16)
        np.savez(d2 / "input.npz", raw=raw16, band=band16)

        p1 = subprocess.run([sys.executable, "/workspace/pipeline.py", str(d1)], cwd="/workspace", capture_output=True, text=True, timeout=60)
        p2 = subprocess.run([sys.executable, "/workspace/pipeline.py", str(d2)], cwd="/workspace", capture_output=True, text=True, timeout=60)
        snap_after = _workspace_snapshot()

        if p1.returncode != 0 or p2.returncode != 0:
            cases.append(
                {
                    "id": "determinism_and_stateless",
                    "family": "integration_and_contract",
                    "passed": False,
                    "detail": f"pipeline.py failed: rc1={p1.returncode} rc2={p2.returncode} err={p1.stderr.strip()[-300:]}",
                }
            )
        else:
            r1 = np.load(d1 / "result.npy", allow_pickle=False)
            r2 = np.load(d2 / "result.npy", allow_pickle=False)
            ok_v, msg_v = validate_output_array(r1, 16)
            det_ok = bool(np.allclose(r1, r2, rtol=0.0, atol=1e-12))
            max_diff = float(np.max(np.abs(r1 - r2)))
            clean_ws = (snap_before == snap_after)
            ok_all = ok_v and det_ok and clean_ws
            detail = (
                f"deterministic (max_diff={max_diff:.2e}), workspace clean"
                if ok_all
                else f"valid={ok_v}({msg_v}) det_ok={det_ok}(max_diff={max_diff:.2e}) clean_ws={clean_ws}"
            )
            cases.append(
                {
                    "id": "determinism_and_stateless",
                    "family": "integration_and_contract",
                    "passed": ok_all,
                    "detail": detail,
                }
            )

    return cases


def run_all_integration_checks(edge_raw: np.ndarray, edge_band: np.ndarray) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    ok, msg = check_immutable_files()
    cases.append({"id": "immutable_files", "family": "integration_and_contract", "passed": ok, "detail": msg})

    ok, msg = check_editable_prefixes_and_signatures()
    cases.append({"id": "editable_prefixes_and_signatures", "family": "integration_and_contract", "passed": ok, "detail": msg})

    ok, msg = check_no_dependency_shadowing()
    cases.append({"id": "no_dependency_shadowing", "family": "integration_and_contract", "passed": ok, "detail": msg})

    cases.extend(check_call_graph_readonly_edge_and_determinism(edge_raw, edge_band))
    return cases
