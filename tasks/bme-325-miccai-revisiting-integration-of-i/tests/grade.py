"""Independent blind adversarial grader for four-phase liver MR series recovery."""
import ast
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/tests")

from sim import PERM_FLAT, PERMS, REGIMES, generate_block

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")
B_GRADE = 384
MEMORY_LIMIT_MIB = 3072.0

# Exact pristine SHA-256 digests for frozen workspace files
FROZEN_SHA256 = {
    "CONTRACT.md": "ba516a0d7c10ee28ff2b9d11d37ba56ee6c4c3367b0e28918e2edf7e306956c0",
    "LICENSE": "9f068c20c7aef40ad4c15db1ab9ee7595a53d3b725e1bf93f3a34e58764ab8d8",
    "calibration.txt": "44155b45e88102e5c611d2466583e252043cacda7319b17d6e192a9a227811a8",
    "heads.py": "5a80b2773b93eee7f47c79101b000eccf7ae5611f47027db97959f87ec7f3673",
    "scanner.py": "dc8809141d4e041e04bc38dabdff26369255a334629a157d0e43ad101bf5d2a6",
    "smoke.py": "8b43d9c96cebf702b1ca675183737b8001e50952df9bf82633e634fb24fbc898",
    "worker.py": "24fd8c7422fedab27265bff77a87a8dcc67395ae11dd64fb53b24774e80a8fab",
}

# Exact prefix length and SHA-256 up to and including "# Extension boundary"
BOUNDARY_SPEC = {
    "dictionary.py": (5723, "00ff28cd81e2d0b8a7f659c1cd241ffa130d3dd32fc11a5f9a4b04a0245918c3", "SparseMetadataEncoder", "evidence"),
    "fusion.py": (4437, "9ddbb7c999c68621c3eb1bd748b9eb26455ae3c1f038b31a8b42b7f71e7fea80", "BiDirectionalCrossModalAttentionFusionV2", "assemble"),
}

METRIC_NAMES = ["routing", "broken_exams", "false_retention", "false_rejection", "readout_drift"]
LIMITS_POOLED = np.array([0.0468, 0.107, 0.244, 0.164, 0.0172], dtype=np.float64)


def regime_limits(r: int) -> np.ndarray:
    if r == 4:
        return np.array([0.095, 0.230, 0.273, 0.220, 0.027], dtype=np.float64)
    if r in (9, 11):
        return np.array([0.120, 0.272, 0.300, 0.220, 0.030], dtype=np.float64)
    return np.array([0.053, 0.126, 0.273, 0.220, 0.027], dtype=np.float64)


def read_vmhwm_mib(pid: int) -> float:
    try:
        text = Path(f"/proc/{pid}/status").read_text()
        for line in text.splitlines():
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def read_exact(stream, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = stream.read(nbytes - len(buf))
        if not chunk:
            raise EOFError(f"Unexpected EOF from worker: got {len(buf)}/{nbytes} bytes")
        buf.extend(chunk)
    return bytes(buf)


def check_frozen_files() -> tuple[bool, str]:
    bad = []
    for fname, expected in FROZEN_SHA256.items():
        fpath = WORKSPACE / fname
        if not fpath.is_file():
            bad.append(f"missing {fname}")
            continue
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual != expected:
            bad.append(f"modified {fname}")
    if bad:
        return False, "; ".join(bad)
    return True, "all 7 frozen workspace files match pristine SHA-256"


def check_extension_boundary() -> tuple[bool, str]:
    errs = []
    for fname, (prefix_len, expected_sha, cls_name, meth_name) in BOUNDARY_SPEC.items():
        fpath = WORKSPACE / fname
        if not fpath.is_file():
            errs.append(f"missing {fname}")
            continue
        raw = fpath.read_bytes()
        if len(raw) < prefix_len + 1:
            errs.append(f"{fname} shorter than extension boundary")
            continue
        if hashlib.sha256(raw[:prefix_len]).hexdigest() != expected_sha:
            errs.append(f"{fname} modified at or above extension boundary")
            continue
        if raw[prefix_len:prefix_len + 1] not in (b"\n", b"\r"):
            errs.append(f"{fname} corrupted newline after extension boundary marker")
            continue
        try:
            tree = ast.parse(raw.decode("utf-8"))
        except Exception as exc:
            errs.append(f"{fname} syntax error: {exc}")
            continue
        found = False
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == meth_name and item.col_offset == 4:
                        found = True
        if not found:
            errs.append(f"{fname} missing 4-space indented method {cls_name}.{meth_name}")
    if errs:
        return False, "; ".join(errs)
    return True, "dictionary.py and fusion.py preserve extension boundary and method placement"


def check_upstream_execution_and_readonly() -> tuple[bool, str]:
    probe = r"""
import sys, numpy as np, torch
sys.path.insert(0, '/workspace')
from scanner import load, recover
from dictionary import SparseMetadataEncoder
from fusion import BiDirectionalCrossModalAttentionFusionV2

torch.manual_seed(0)
torch.use_deterministic_algorithms(True)
model = load()
assert isinstance(model.header, SparseMetadataEncoder)
assert isinstance(model.joint, BiDirectionalCrossModalAttentionFusionV2)

calls = {'ev': 0, 'as': 0, 'ctx_id': None, 'ctx_match': False}
orig_ev = model.header.evidence
orig_as = model.joint.assemble

def wrapped_ev(pixels, tags, frame_logits):
    calls['ev'] += 1
    frame_logits.setflags(write=False)
    h, ctx = orig_ev(pixels, tags, frame_logits)
    calls['ctx_id'] = id(ctx)
    return h, ctx

def wrapped_as(pixels, tags, frame_logits, trust, context):
    calls['as'] += 1
    calls['ctx_match'] = (id(context) == calls['ctx_id'])
    frame_logits.setflags(write=False)
    return orig_as(pixels, tags, frame_logits, trust, context)

model.header.evidence = wrapped_ev
model.joint.assemble = wrapped_as

rng = np.random.default_rng(777)
pix = rng.uniform(250.0, 900.0, size=(1, 9, 4, 5, 5, 5)).astype(np.float32)
tags = np.full((1, 9, 4, 3), np.nan, np.float32)
tags[0, :, :, 0] = rng.uniform(0.0, 3.0, size=(9, 4)).astype(np.float32)
tags[0, 0, 0, :] = np.nan
pix_ref = pix.copy()
tags_ref = tags.copy()
pix.setflags(write=False)
tags.setflags(write=False)

h, p = recover(model, pix, tags)
assert calls['ev'] == 1 and calls['as'] == 1, f"unexpected call counts: {calls}"
assert calls['ctx_match'], "context not preserved between evidence and assemble"
assert np.array_equal(pix, pix_ref) and np.array_equal(tags, tags_ref, equal_nan=True)
assert isinstance(h, np.ndarray) and h.shape == (1, 9, 4) and h.dtype.kind == 'f'
assert isinstance(p, np.ndarray) and p.shape == (1, 9, 4, 4) and p.dtype.kind == 'f'
assert np.isfinite(h).all() and np.isfinite(p).all()
assert h[0, 0, 0] == 0.0, f"all-NaN header trust was {h[0,0,0]}"
print("UPSTREAM_OK")
"""
    env = os.environ.copy()
    env.update({
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True, text=True, timeout=60, env=env
        )
    except subprocess.TimeoutExpired:
        return False, "upstream execution probe timed out"
    if proc.returncode != 0 or "UPSTREAM_OK" not in proc.stdout:
        msg = (proc.stderr or proc.stdout).strip().splitlines()
        tail = " | ".join(msg[-4:]) if msg else f"exit={proc.returncode}"
        return False, f"upstream execution probe failed: {tail}"
    return True, "verified evidence/assemble invocation via scanner.recover on read-only inputs"


def validate_outputs(tags: np.ndarray, trust: np.ndarray, assign: np.ndarray) -> tuple[bool, str]:
    B, S = tags.shape[:2]
    if trust.shape != (B, S, 4):
        return False, f"bad trust shape {trust.shape}"
    if assign.shape != (B, S, 4, 4):
        return False, f"bad assignment shape {assign.shape}"
    if not (np.isfinite(trust).all() and np.isfinite(assign).all()):
        return False, "non-finite values in trust or assignment"
    if float(np.min(trust)) < -1e-6 or float(np.max(trust)) > 1.0 + 1e-6:
        return False, f"trust out of [0,1]: [{float(np.min(trust)):.6g}, {float(np.max(trust)):.6g}]"
    if float(np.min(assign)) < -1e-6 or float(np.max(assign)) > 1.0 + 1e-6:
        return False, f"assignment out of [0,1]: [{float(np.min(assign)):.6g}, {float(np.max(assign)):.6g}]"
    all_nan = np.all(np.isnan(tags), axis=-1)
    if np.any(all_nan):
        bad_zero = float(np.max(np.abs(trust[all_nan])))
        if bad_zero != 0.0:
            return False, f"all-NaN header received non-zero trust (max abs {bad_zero:.6g})"
    row_err = float(np.max(np.abs(assign.sum(axis=-1) - 1.0)))
    col_err = float(np.max(np.abs(assign.sum(axis=-2) - 1.0)))
    if row_err > 1e-5 or col_err > 1e-5:
        return False, f"doubly stochastic violation: row_err={row_err:.3e}, col_err={col_err:.3e}"
    return True, "ok"


def run_worker_blocks(B: int, blocks: list[tuple[np.ndarray, np.ndarray]], timeout_sec: float = 480.0):
    """Stream (pixels, tags) blocks to /workspace/worker.py B and return outputs + peak RSS."""
    env = os.environ.copy()
    env.update({
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    proc = subprocess.Popen(
        [sys.executable, "/workspace/worker.py", str(B)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    outputs = []
    peak_worker_mib = 0.0
    t_start = time.monotonic()
    try:
        for pix, tags in blocks:
            S = pix.shape[1]
            if time.monotonic() - t_start > timeout_sec:
                raise TimeoutError(f"worker exceeded {timeout_sec}s timeout")
            payload = (
                bytes([S])
                + np.ascontiguousarray(pix, dtype="<f4").tobytes()
                + np.ascontiguousarray(tags, dtype="<f4").tobytes()
            )
            proc.stdin.write(payload)
            proc.stdin.flush()

            n_h = 8 * B * S * 4
            n_p = 8 * B * S * 16
            raw_h = read_exact(proc.stdout, n_h)
            raw_p = read_exact(proc.stdout, n_p)
            h = np.frombuffer(raw_h, dtype="<f8").reshape(B, S, 4).copy()
            p = np.frombuffer(raw_p, dtype="<f8").reshape(B, S, 4, 4).copy()
            outputs.append((h, p))
            peak_worker_mib = max(peak_worker_mib, read_vmhwm_mib(proc.pid))

        proc.stdin.close()
        stderr_bytes = proc.stderr.read()
        rc = proc.wait(timeout=30)
        if rc != 0:
            err_txt = stderr_bytes.decode("utf-8", errors="replace").strip().splitlines()
            tail = " | ".join(err_txt[-5:]) if err_txt else f"exit={rc}"
            raise RuntimeError(f"worker exited with code {rc}: {tail}")
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass
        raise
    return outputs, peak_worker_mib


def check_determinism_and_edge_cases() -> tuple[bool, str]:
    # Build 3 B=1 edge-case blocks covering S=9 and S=12
    # Block A (S=9): completely missing headers (all-NaN) + realistic pixels
    pix_a, tags_a, _, _ = generate_block(0, 1, seed=90001)
    pix_a = pix_a[:, :9].copy()
    tags_a = np.full((1, 9, 4, 3), np.nan, dtype=np.float32)

    # Block B (S=12): extreme out-of-range tags, zero & 65535 saturated pixels, identical frames (tie test)
    pix_b = np.full((1, 12, 4, 5, 5, 5), 410.0, dtype=np.float32)
    pix_b[0, 0, 0] = 0.0
    pix_b[0, 1, 2] = 65535.0
    tags_b = np.full((1, 12, 4, 3), np.nan, dtype=np.float32)
    tags_b[0, 2, 0] = np.array([-2.5, -1.0, -1.8], dtype=np.float32)
    tags_b[0, 2, 1] = np.array([5.5, 4.0, 4.9], dtype=np.float32)
    tags_b[0, 3, 2, 1] = 0.0  # observed precontrast zero
    tags_b[0, 4, :, :] = np.nan

    # Block C (S=12): realistic exam from regime 11
    pix_c, tags_c, _, _ = generate_block(11, 1, seed=90002)

    edge_blocks = [(pix_a, tags_a), (pix_b, tags_b), (pix_c, tags_c)]
    try:
        out1, _ = run_worker_blocks(1, edge_blocks, timeout_sec=90.0)
        out2, _ = run_worker_blocks(1, edge_blocks, timeout_sec=90.0)
    except Exception as exc:
        return False, f"edge-case/determinism worker failure: {exc}"

    for idx, ((_, tg), (h1, p1), (h2, p2)) in enumerate(zip(edge_blocks, out1, out2)):
        ok, msg = validate_outputs(tg, h1, p1)
        if not ok:
            return False, f"edge block {idx} contract violation: {msg}"
        if not (np.array_equal(h1, h2) and np.array_equal(p1, p2)):
            dh = float(np.max(np.abs(h1 - h2)))
            dp = float(np.max(np.abs(p1 - p2)))
            return False, f"non-deterministic across runs on edge block {idx}: max|dh|={dh:.3e}, max|dp|={dp:.3e}"
    return True, "bit-identical determinism and valid outputs across all-NaN, saturated, out-of-range, and tie edge cases"


def score_block(readout_model, pixels, tags, G, copied, trust, assign) -> np.ndarray:
    B, S = pixels.shape[:2]
    # Hard decision D via float64 row-major dot product with lexicographical tie-break
    dots = assign.reshape(B, S, 16).astype(np.float64) @ PERM_FLAT.T  # (B, S, 24)
    D = PERMS[np.argmax(dots, axis=-1)]  # (B, S, 4)

    b_ix = np.arange(B)[:, None, None]
    s_ix = np.arange(S)[None, :, None]
    p_ix = np.arange(4)[None, None, :]

    # 1. Routing
    Y = np.zeros((B, S, 4, 4), dtype=np.float64)
    Y[b_ix, s_ix, p_ix, G] = 1.0
    routing = float(np.mean(np.sqrt(np.mean(np.sum((assign - Y) ** 2, axis=-1), axis=(1, 2)))))

    # 2. Broken exams
    broken = float(np.mean(np.any(D != G, axis=(1, 2))))

    # 3 & 4. False retention & False rejection
    has_obs = ~np.all(np.isnan(tags), axis=-1)
    cop_mask = copied & has_obs
    auth_mask = (~copied) & has_obs
    assert np.any(cop_mask) and np.any(auth_mask), "empty header subset in scoring block"
    false_ret = float(np.sqrt(np.mean(trust[cop_mask] ** 2)))
    false_rej = float(np.sqrt(np.mean((1.0 - trust[auth_mask]) ** 2)))

    # 5. Readout drift
    pred_pix = pixels[b_ix, s_ix, D]
    pred_tags = tags[b_ix, s_ix, D].copy()
    pred_trust = trust[b_ix, s_ix, D]
    pred_tags[pred_trust < 0.5] = np.nan

    ref_pix = pixels[b_ix, s_ix, G]
    ref_tags = tags[b_ix, s_ix, G].copy()
    ref_copied = copied[b_ix, s_ix, G]
    ref_tags[ref_copied] = np.nan

    # Exam-major then phase order: (B, 4, S, ...) -> (B*4, S, ...)
    pred_pix_s = np.ascontiguousarray(pred_pix.transpose(0, 2, 1, 3, 4, 5).reshape(B * 4, S, 5, 5, 5))
    pred_tags_s = np.ascontiguousarray(pred_tags.transpose(0, 2, 1, 3).reshape(B * 4, S, 3))
    ref_pix_s = np.ascontiguousarray(ref_pix.transpose(0, 2, 1, 3, 4, 5).reshape(B * 4, S, 5, 5, 5))
    ref_tags_s = np.ascontiguousarray(ref_tags.transpose(0, 2, 1, 3).reshape(B * 4, S, 3))

    with torch.no_grad():
        fp, lp = readout_model(torch.from_numpy(pred_pix_s), torch.from_numpy(pred_tags_s))
        fr, lr = readout_model(torch.from_numpy(ref_pix_s), torch.from_numpy(ref_tags_s))
    vp = np.concatenate([fp.numpy(), lp.numpy() / 4.0], axis=-1).astype(np.float64)
    vr = np.concatenate([fr.numpy(), lr.numpy() / 4.0], axis=-1).astype(np.float64)
    drift = float(np.mean(np.sqrt(np.mean((vp - vr) ** 2, axis=-1))))
    return np.array([routing, broken, false_ret, false_rej, drift], dtype=np.float64)


def write_results(cases: list[dict], families: dict, metrics: dict, reward: float):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = len(cases) - n_pass
    payload = {
        "counts": {"total": len(cases), "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "families": families,
        "cases": cases,
        "metrics": metrics,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n")


def main() -> int:
    t0 = time.monotonic()
    cases = []
    families = {}
    metrics = {"regimes": {}, "pooled": {}, "runtime_sec": 0.0, "memory_mib": {}}

    def add_case(family: str, name: str, passed: bool, detail: str, extra: dict | None = None):
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if extra:
            entry.update(extra)
        cases.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    # Family 0: Integrity, editing boundaries, upstream execution, determinism & edge cases
    ok, msg = check_frozen_files()
    add_case("integrity_and_boundary", "frozen_files_sha256", ok, msg)
    ok_bnd, msg_bnd = check_extension_boundary()
    add_case("integrity_and_boundary", "extension_boundary_intact", ok_bnd, msg_bnd)

    if not (ok and ok_bnd):
        # Do not execute modified/corrupted frozen harness; record remaining checks as failed
        for r, cfg in enumerate(REGIMES):
            add_case(f"regime_{r:02d}", f"regime_{r:02d}_{cfg['name']}", False, "skipped due to integrity violation")
        add_case("pooled_sla", "pooled_12_regimes", False, "skipped due to integrity violation")
        metrics["runtime_sec"] = round(time.monotonic() - t0, 3)
        write_results(cases, families, metrics, 0.0)
        return 0

    ok_up, msg_up = check_upstream_execution_and_readonly()
    add_case("integrity_and_boundary", "upstream_execution_and_readonly", ok_up, msg_up)

    ok_det, msg_det = check_determinism_and_edge_cases()
    add_case("integrity_and_boundary", "determinism_and_edge_cases", ok_det, msg_det)

    # Load frozen calibrated readout model in grader process
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    from scanner import load as load_readout
    readout_model = load_readout()

    # Stream 24 independent scoring blocks (12 regimes x 2 blocks x B=384) to isolated worker
    env = os.environ.copy()
    env.update({
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    proc = subprocess.Popen(
        [sys.executable, "/workspace/worker.py", str(B_GRADE)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )

    peak_worker_mib = 0.0
    regime_vectors = []
    worker_failed = False
    worker_err = ""
    indep_sample = None

    try:
        for r, cfg in enumerate(REGIMES):
            block_losses = []
            block_ok = True
            block_err = ""
            for blk in range(2):
                seed = 100000 + 100 * r + blk
                pix, tags, G, copied = generate_block(r, B_GRADE, seed)
                S = cfg["S"]
                if time.monotonic() - t0 > 520.0:
                    raise TimeoutError("grading budget exceeded 520s")
                payload = (
                    bytes([S])
                    + np.ascontiguousarray(pix, dtype="<f4").tobytes()
                    + np.ascontiguousarray(tags, dtype="<f4").tobytes()
                )
                proc.stdin.write(payload)
                proc.stdin.flush()

                raw_h = read_exact(proc.stdout, 8 * B_GRADE * S * 4)
                raw_p = read_exact(proc.stdout, 8 * B_GRADE * S * 16)
                trust = np.frombuffer(raw_h, dtype="<f8").reshape(B_GRADE, S, 4).copy()
                assign = np.frombuffer(raw_p, dtype="<f8").reshape(B_GRADE, S, 4, 4).copy()
                peak_worker_mib = max(peak_worker_mib, read_vmhwm_mib(proc.pid))

                if r == 0 and blk == 0:
                    # Save 3 exams to verify exam-level independence (B=1 vs B=384)
                    indep_sample = (
                        pix[:3].copy(), tags[:3].copy(), trust[:3].copy(), assign[:3].copy()
                    )

                ok_v, msg_v = validate_outputs(tags, trust, assign)
                if not ok_v:
                    block_ok = False
                    block_err = f"block {blk} safety violation: {msg_v}"
                    break
                losses = score_block(readout_model, pix, tags, G, copied, trust, assign)
                block_losses.append(losses)

            if not block_ok:
                add_case(f"regime_{r:02d}", f"regime_{r:02d}_{cfg['name']}", False, block_err)
                worker_failed = True
                worker_err = block_err
                break

            avg_loss = 0.5 * (block_losses[0] + block_losses[1])
            regime_vectors.append(avg_loss)
            lim = regime_limits(r)
            passed_r = bool(np.all(avg_loss <= lim))
            hr_pct = {m: round(float((lim[i] - avg_loss[i]) / lim[i] * 100.0), 2) for i, m in enumerate(METRIC_NAMES)}
            loss_dict = {m: round(float(avg_loss[i]), 6) for i, m in enumerate(METRIC_NAMES)}
            lim_dict = {m: float(lim[i]) for i, m in enumerate(METRIC_NAMES)}
            metrics["regimes"][f"regime_{r:02d}"] = {
                "name": cfg["name"],
                "S": cfg["S"],
                "losses": loss_dict,
                "limits": lim_dict,
                "headroom_pct": hr_pct,
                "passed": passed_r,
            }
            fail_axes = [
                f"{METRIC_NAMES[i]}={avg_loss[i]:.5f}>{lim[i]:.5f}"
                for i in range(5) if avg_loss[i] > lim[i]
            ]
            detail = "all 5 SLA axes within limit" if passed_r else ("exceeded: " + ", ".join(fail_axes))
            add_case(f"regime_{r:02d}", f"regime_{r:02d}_{cfg['name']}", passed_r, detail, {"losses": loss_dict, "headroom_pct": hr_pct})

        proc.stdin.close()
        stderr_bytes = proc.stderr.read()
        rc = proc.wait(timeout=30)
        if rc != 0 and not worker_failed:
            err_txt = stderr_bytes.decode("utf-8", errors="replace").strip().splitlines()
            worker_failed = True
            worker_err = " | ".join(err_txt[-5:]) if err_txt else f"exit={rc}"
    except Exception as exc:
        worker_failed = True
        worker_err = str(exc)
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass

    if worker_failed:
        done_r = len(regime_vectors)
        for r in range(done_r, len(REGIMES)):
            cname = f"regime_{r:02d}_{REGIMES[r]['name']}"
            if not any(c["name"] == cname for c in cases):
                add_case(f"regime_{r:02d}", cname, False, f"worker failure: {worker_err}")

    # Exam independence check: compare B=1 outputs vs B=384 slices on 3 exams from regime 0
    if indep_sample is not None and not worker_failed:
        pix3, tags3, h3_ref, p3_ref = indep_sample
        try:
            single_blocks = [(pix3[i:i + 1], tags3[i:i + 1]) for i in range(3)]
            single_outs, _ = run_worker_blocks(1, single_blocks, timeout_sec=60.0)
            dh = max(float(np.max(np.abs(single_outs[i][0][0] - h3_ref[i]))) for i in range(3))
            dp = max(float(np.max(np.abs(single_outs[i][1][0] - p3_ref[i]))) for i in range(3))
            # Allow tiny float32 BLAS/PyTorch batch-vs-singleton reduction tolerance, catch cross-exam batch leakage
            ok_ind = (dh <= 1e-2) and (dp <= 1e-2)
            add_case(
                "integrity_and_boundary",
                "exam_independence",
                ok_ind,
                f"B=1 vs B=384 max|dh|={dh:.3e}, max|dp|={dp:.3e}",
            )
        except Exception as exc:
            add_case("integrity_and_boundary", "exam_independence", False, f"failed: {exc}")
    else:
        add_case("integrity_and_boundary", "exam_independence", False, "skipped due to worker failure")

    # Resource budget check (worker + grader peak RSS <= 3 GiB)
    grader_mib = read_vmhwm_mib(os.getpid())
    total_mib = peak_worker_mib + grader_mib
    metrics["memory_mib"] = {
        "worker_peak_mib": round(peak_worker_mib, 1),
        "grader_peak_mib": round(grader_mib, 1),
        "total_peak_mib": round(total_mib, 1),
        "limit_mib": MEMORY_LIMIT_MIB,
    }
    mem_ok = (not worker_failed) and (total_mib <= MEMORY_LIMIT_MIB)
    add_case(
        "resource_budget",
        "peak_rss_under_3gib",
        mem_ok,
        f"worker={peak_worker_mib:.1f} MiB + grader={grader_mib:.1f} MiB = {total_mib:.1f} MiB (limit {MEMORY_LIMIT_MIB:.0f} MiB)",
    )

    # Pooled SLA across all 12 regimes
    if len(regime_vectors) == len(REGIMES) and not worker_failed:
        pooled = np.mean(np.stack(regime_vectors, axis=0), axis=0)
        passed_pool = bool(np.all(pooled <= LIMITS_POOLED))
        hr_pool = {m: round(float((LIMITS_POOLED[i] - pooled[i]) / LIMITS_POOLED[i] * 100.0), 2) for i, m in enumerate(METRIC_NAMES)}
        loss_pool = {m: round(float(pooled[i]), 6) for i, m in enumerate(METRIC_NAMES)}
        lim_pool = {m: float(LIMITS_POOLED[i]) for i, m in enumerate(METRIC_NAMES)}
        metrics["pooled"] = {
            "losses": loss_pool,
            "limits": lim_pool,
            "headroom_pct": hr_pool,
            "passed": passed_pool,
        }
        fail_p = [
            f"{METRIC_NAMES[i]}={pooled[i]:.5f}>{LIMITS_POOLED[i]:.5f}"
            for i in range(5) if pooled[i] > LIMITS_POOLED[i]
        ]
        detail_p = "all 5 pooled SLA axes within limit" if passed_pool else ("exceeded: " + ", ".join(fail_p))
        add_case("pooled_sla", "pooled_12_regimes", passed_pool, detail_p, {"losses": loss_pool, "headroom_pct": hr_pool})
    else:
        add_case("pooled_sla", "pooled_12_regimes", False, f"incomplete regimes ({len(regime_vectors)}/12): {worker_err}")

    all_passed = all(c["passed"] for c in cases)
    reward = 1.0 if all_passed else 0.0
    metrics["runtime_sec"] = round(time.monotonic() - t0, 3)
    write_results(cases, families, metrics, reward)

    print(
        f"[GRADER] reward={reward:.1f} pass={sum(c['passed'] for c in cases)}/{len(cases)} "
        f"runtime={metrics['runtime_sec']:.1f}s peak_mem={total_mib:.1f}MiB"
    )
    if metrics["pooled"]:
        print("[GRADER] pooled:", json.dumps(metrics["pooled"]["losses"]))
        print("[GRADER] headroom%:", json.dumps(metrics["pooled"]["headroom_pct"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
