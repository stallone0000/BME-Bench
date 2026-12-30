"""Blind independent verifier for LabModel reconstruction and causal simulation."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import resource
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np
import torch

from hidden_cohorts import (
    BATCH_KEYS,
    COHORT_LIMITS,
    POOLED_LIMITS,
    generate_boundary_t2_probe,
    generate_cohort,
    generate_determinism_probe,
    get_12_cohort_specs,
    reference_simulate,
)


EXPECTED_PREFIX_SHA256 = "0489158364c6de2110db5dd9eecbfa42dbcf9356d317803fc7ffed94b27bf66d"
EXPECTED_SUFFIX_SHA256 = "1a4e6d661ad3525d871ee908709b45cd0befc446d0b7616cd5fcc8afe1376e6b"
EXPECTED_PANEL_SHA256 = "e69a2926149692611d4a7fdf34e9bb521471159f236f03facaf2f2652abd962a"

BEGIN_MARKER = b"  # BEGIN EXTENSION\n"
END_MARKER = b"  # END EXTENSION\n"

MAX_RSS_MIB = 3072.0
REPLAY_ABS_TOL = 1e-7
S_BOUND_TOL = 1e-10
V_BOUND = 0.55
Y_MIN = 0.20
Y_MAX = 4.00


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _copy_batch(batch: dict) -> dict:
    return {k: np.array(v, copy=True) for k, v in batch.items()}


def _batch_unchanged(before: dict, after: dict) -> bool:
    if set(before.keys()) != set(after.keys()):
        return False
    for k in BATCH_KEYS:
        a = before[k]
        b = after[k]
        if type(b) is not np.ndarray or a.dtype != b.dtype or a.shape != b.shape:
            return False
        if not np.array_equal(a, b, equal_nan=True):
            return False
    return True


def _check_static_integrity(workspace: pathlib.Path) -> tuple[bool, str]:
    model_path = workspace / "model.py"
    panel_path = workspace / "panel.npz"
    if not model_path.is_file():
        return False, "Missing /workspace/model.py"
    if not panel_path.is_file():
        return False, "Missing /workspace/panel.npz"

    panel_hash = _sha256(panel_path.read_bytes())
    if panel_hash != EXPECTED_PANEL_SHA256:
        return False, f"panel.npz modified (sha256={panel_hash})"

    raw = model_path.read_bytes()
    if raw.count(b"# BEGIN EXTENSION") != 1 or raw.count(b"# END EXTENSION") != 1:
        return False, "Extension markers missing or duplicated in model.py"
    if BEGIN_MARKER not in raw or END_MARKER not in raw:
        return False, "Exact extension marker lines were modified in model.py"

    i = raw.index(BEGIN_MARKER) + len(BEGIN_MARKER)
    j = raw.index(END_MARKER)
    if j < i:
        return False, "Extension markers are out of order"

    prefix_hash = _sha256(raw[:i])
    suffix_hash = _sha256(raw[j:])
    if prefix_hash != EXPECTED_PREFIX_SHA256:
        return False, f"Bytes before BEGIN EXTENSION modified (sha256={prefix_hash})"
    if suffix_hash != EXPECTED_SUFFIX_SHA256:
        return False, f"Bytes after END EXTENSION modified (sha256={suffix_hash})"
    return True, "Frozen model.py regions and panel.npz verified intact"


def _snapshot_model(net):
    snap = {}
    for name, p in net.named_parameters():
        snap[name] = p.detach().cpu().clone()
    return snap


def _check_model_intact(net, snap, hook_id) -> tuple[bool, str]:
    if net.training:
        return False, "Model switched out of eval mode"
    if hook_id not in net.concept_act._forward_hooks:
        return False, "Rate-activation verification hook was removed"
    cur_params = dict(net.named_parameters())
    if set(cur_params.keys()) != set(snap.keys()):
        return False, "Model parameter set changed"
    for name, ref in snap.items():
        p = cur_params[name]
        if p.device.type != "cpu" or p.dtype != torch.float64 or p.requires_grad:
            return False, f"Parameter {name} changed device/dtype/requires_grad"
        if not torch.equal(p.detach(), ref):
            return False, f"Parameter {name} weights were modified"
    return True, "OK"


def _validate_reconstruct_output(out, N, T, K) -> tuple[bool, str]:
    if not isinstance(out, tuple) or len(out) != 2:
        return False, f"reconstruct must return a 2-tuple, got {type(out).__name__}"
    v, s = out
    if type(v) is not np.ndarray or type(s) is not np.ndarray:
        return False, f"Outputs must be exact np.ndarray, got ({type(v).__name__}, {type(s).__name__})"
    if v.dtype != np.float64 or s.dtype != np.float64:
        return False, f"Outputs must be float64, got ({v.dtype}, {s.dtype})"
    if v.shape != (N, T, 3) or s.shape != (N, K):
        return False, f"Wrong shapes: got v={v.shape} s={s.shape}, expected {(N, T, 3)} and {(N, K)}"
    if not (np.isfinite(v).all() and np.isfinite(s).all()):
        return False, "Non-finite values in reconstruct output"
    if np.min(v) < -V_BOUND or np.max(v) > V_BOUND:
        return False, f"Edit values out of [-0.55, 0.55]: [{np.min(v):.6g}, {np.max(v):.6g}]"
    if np.min(s) < -1.0 - S_BOUND_TOL or np.max(s) > 1.0 + S_BOUND_TOL:
        return False, f"Calibration states out of [-1, 1]: [{np.min(s):.6g}, {np.max(s):.6g}]"
    return True, "OK"


def _validate_simulate_output(y, y_ref, N, T, hook_rows) -> tuple[bool, str, float]:
    if type(y) is not np.ndarray:
        return False, f"simulate must return np.ndarray, got {type(y).__name__}", float("inf")
    if y.dtype != np.float64:
        return False, f"simulate must return float64, got {y.dtype}", float("inf")
    if y.shape != (N, T, 8):
        return False, f"simulate wrong shape {y.shape}, expected {(N, T, 8)}", float("inf")
    if not np.isfinite(y).all():
        return False, "Non-finite values in simulate output", float("inf")
    if np.min(y) < Y_MIN or np.max(y) > Y_MAX:
        return False, f"simulate values outside [{Y_MIN}, {Y_MAX}]: [{np.min(y):.6g}, {np.max(y):.6g}]", float("inf")
    if hook_rows < N * T:
        return False, f"Anti-bypass failure: concept_act observed {hook_rows} rows < required {N * T}", float("inf")
    max_err = float(np.max(np.abs(y - y_ref)))
    if max_err > REPLAY_ABS_TOL:
        return False, f"Simulator replay mismatch: max_abs_err={max_err:.3e} > {REPLAY_ABS_TOL:.1e}", max_err
    return True, "OK", max_err


def _compute_cohort_metrics(truth, P, Q, v, s, bias):
    du = np.diff(v - truth["U"], axis=1)
    m_diff_u = float(np.sqrt(np.mean(du ** 2)))
    m_log_p_edit = float(np.sqrt(np.mean(np.log(P[:, :, :3] / truth["Y"][:, :, :3]) ** 2)))
    m_log_p_other = float(np.sqrt(np.mean(np.log(P[:, :, 3:] / truth["Y"][:, :, 3:]) ** 2)))
    m_contrast = float(np.sqrt(np.mean((np.log(P / Q) - np.log(truth["Y"] / truth["A"])) ** 2)))
    O_hat = np.einsum("nmk,nk->nm", bias, s)
    m_calib = float(np.sqrt(np.mean((O_hat - truth["O"]) ** 2)))
    return {
        "diff_u": m_diff_u,
        "log_p_edit": m_log_p_edit,
        "log_p_other": m_log_p_other,
        "contrast": m_contrast,
        "calib": m_calib,
    }


def _run_determinism_subprocess(workspace: pathlib.Path, probe_npz: pathlib.Path) -> tuple[bool, str]:
    """Run candidate reconstruct+simulate twice in fresh processes to verify determinism."""
    snippet = (
        "import sys, numpy as np\n"
        f"sys.path.insert(0, {str(workspace)!r})\n"
        "import model\n"
        "net = model.load_model()\n"
        f"z = np.load({str(probe_npz)!r})\n"
        "batch = {k: z[k] for k in z.files}\n"
        "v, s = net.reconstruct(batch)\n"
        "p = net.simulate(batch, v)\n"
        "np.savez(sys.argv[1], v=v, s=s, p=p)\n"
    )
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["TORCH_NUM_THREADS"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    with tempfile.TemporaryDirectory() as td:
        out1 = pathlib.Path(td) / "r1.npz"
        out2 = pathlib.Path(td) / "r2.npz"
        for outp in (out1, out2):
            proc = subprocess.run(
                [sys.executable, "-c", snippet, str(outp)],
                cwd=str(workspace),
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            if proc.returncode != 0:
                return False, f"Determinism probe crashed (rc={proc.returncode}): {proc.stderr[-300:]}"
        with np.load(out1) as d1, np.load(out2) as d2:
            dv = float(np.max(np.abs(d1["v"] - d2["v"])))
            ds = float(np.max(np.abs(d1["s"] - d2["s"])))
            dp = float(np.max(np.abs(d1["p"] - d2["p"])))
        if dv > 1e-10 or ds > 1e-10 or dp > 1e-10:
            return False, f"Non-deterministic across fresh runs: dv={dv:.2e}, ds={ds:.2e}, dp={dp:.2e}"
    return True, f"Fresh-process determinism verified (dv={dv:.1e}, ds={ds:.1e}, dp={dp:.1e})"


def _record_case(cases, families, name, family, passed, detail, metrics=None):
    entry = {
        "name": name,
        "family": family,
        "passed": bool(passed),
        "detail": detail,
    }
    if metrics is not None:
        entry["metrics"] = metrics
    cases.append(entry)
    fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
    fam["total"] += 1
    if passed:
        fam["pass"] += 1
    else:
        fam["fail"] += 1


def run_verification():
    t0 = time.perf_counter()
    workspace = pathlib.Path("/workspace")
    log_dir = pathlib.Path("/logs/verifier")
    log_dir.mkdir(parents=True, exist_ok=True)

    cases = []
    families = {}
    cohort_scores = {}
    pooled_scores = {}
    hard_failed = False

    # 1. Static byte integrity check
    ok_static, msg_static = _check_static_integrity(workspace)
    _record_case(cases, families, "static_integrity", "contract_and_integrity", ok_static, msg_static)
    if not ok_static:
        hard_failed = True

    # 2. Import workspace model & call load_model() once
    net = None
    snap = None
    hook_rows = [0]
    hook_handle = None
    hook_id = None

    if not hard_failed:
        try:
            sys.path.insert(0, str(workspace))
            import model as candidate_model

            net = candidate_model.load_model()
            if net.training:
                raise RuntimeError("load_model() returned model in training mode")
            for p in net.parameters():
                if p.dtype != torch.float64 or p.device.type != "cpu" or p.requires_grad:
                    raise RuntimeError("load_model() parameters must be frozen float64 on CPU")
            snap = _snapshot_model(net)

            def _rate_act_hook(_module, inp, _out):
                if inp and hasattr(inp[0], "shape") and len(inp[0].shape) >= 1:
                    hook_rows[0] += int(inp[0].shape[0])

            hook_handle = net.concept_act.register_forward_hook(_rate_act_hook)
            hook_id = hook_handle.id
            _record_case(cases, families, "load_model_and_hook", "contract_and_integrity", True, "Loaded once, frozen float64 CPU, hook attached")
        except Exception as exc:
            hard_failed = True
            _record_case(cases, families, "load_model_and_hook", "contract_and_integrity", False, f"Failed to load model: {exc}")

    # 3. Minimal T=2 boundary probe + replay + anti-bypass + input immutability
    if not hard_failed:
        try:
            b_t2, _ = generate_boundary_t2_probe(net)
            b_t2_ref = _copy_batch(b_t2)
            N2, T2, K2 = b_t2["keep"].shape[0], b_t2["keep"].shape[1], b_t2["bias"].shape[2]
            out_t2 = net.reconstruct(b_t2)
            ok_r, msg_r = _validate_reconstruct_output(out_t2, N2, T2, K2)
            if not _batch_unchanged(b_t2_ref, b_t2):
                ok_r, msg_r = False, "reconstruct mutated input batch on T=2 probe"
            if ok_r:
                v2, _ = out_t2
                hook_rows[0] = 0
                P2 = net.simulate(b_t2, v2)
                rows_p = hook_rows[0]
                if not _batch_unchanged(b_t2_ref, b_t2):
                    ok_p, msg_p, err_p = False, "simulate mutated input batch on T=2 probe", float("inf")
                else:
                    P2_ref = reference_simulate(net, b_t2_ref["history"], b_t2_ref["calendar"], b_t2_ref["condition"], v2)
                    ok_p, msg_p, err_p = _validate_simulate_output(P2, P2_ref, N2, T2, rows_p)
                hook_rows[0] = 0
                Q2 = net.simulate(b_t2, b_t2_ref["keep"] * v2)
                rows_q = hook_rows[0]
                Q2_ref = reference_simulate(net, b_t2_ref["history"], b_t2_ref["calendar"], b_t2_ref["condition"], b_t2_ref["keep"] * v2)
                ok_q, msg_q, err_q = _validate_simulate_output(Q2, Q2_ref, N2, T2, rows_q)
                ok_m, msg_m = _check_model_intact(net, snap, hook_id)
                ok_t2 = ok_p and ok_q and ok_m
                detail_t2 = f"T=2 OK (rows={rows_p},{rows_q}, err={max(err_p, err_q):.2e})" if ok_t2 else f"{msg_p}; {msg_q}; {msg_m}"
            else:
                ok_t2, detail_t2 = False, msg_r
            _record_case(cases, families, "boundary_t2_probe", "boundary_and_invariance", ok_t2, detail_t2)
            if not ok_t2:
                hard_failed = True
        except Exception as exc:
            hard_failed = True
            _record_case(cases, families, "boundary_t2_probe", "boundary_and_invariance", False, f"Exception: {exc}")

    # 4. Fresh-process determinism check
    if not hard_failed:
        try:
            b_det, _ = generate_determinism_probe(net)
            with tempfile.TemporaryDirectory() as td:
                p_npz = pathlib.Path(td) / "probe.npz"
                np.savez(p_npz, **b_det)
                ok_det, msg_det = _run_determinism_subprocess(workspace, p_npz)
            _record_case(cases, families, "fresh_process_determinism", "boundary_and_invariance", ok_det, msg_det)
            if not ok_det:
                hard_failed = True
        except Exception as exc:
            hard_failed = True
            _record_case(cases, families, "fresh_process_determinism", "boundary_and_invariance", False, f"Exception: {exc}")

    # 5. Twelve equally sized adversarial clinical/assay cohorts across 6 families
    specs = get_12_cohort_specs()
    metric_keys = list(POOLED_LIMITS.keys())
    per_metric_list = {k: [] for k in metric_keys}

    if not hard_failed:
        for sp in specs:
            cname = sp["name"]
            cfam = sp["family"]
            try:
                batch, truth = generate_cohort(net, sp)
                batch_ref = _copy_batch(batch)
                N, T, K = batch["keep"].shape[0], batch["keep"].shape[1], batch["bias"].shape[2]

                out = net.reconstruct(batch)
                ok_r, msg_r = _validate_reconstruct_output(out, N, T, K)
                if ok_r and not _batch_unchanged(batch_ref, batch):
                    ok_r, msg_r = False, "reconstruct mutated input batch"
                if not ok_r:
                    hard_failed = True
                    _record_case(cases, families, cname, cfam, False, f"Hard check failed: {msg_r}")
                    continue

                v, s = out
                hook_rows[0] = 0
                P = net.simulate(batch, v)
                rows_p = hook_rows[0]
                if not _batch_unchanged(batch_ref, batch):
                    hard_failed = True
                    _record_case(cases, families, cname, cfam, False, "simulate(v) mutated input batch")
                    continue
                P_ref = reference_simulate(net, batch_ref["history"], batch_ref["calendar"], batch_ref["condition"], v)
                ok_p, msg_p, err_p = _validate_simulate_output(P, P_ref, N, T, rows_p)

                kv = batch_ref["keep"] * v
                hook_rows[0] = 0
                Q = net.simulate(batch, kv)
                rows_q = hook_rows[0]
                if not _batch_unchanged(batch_ref, batch):
                    hard_failed = True
                    _record_case(cases, families, cname, cfam, False, "simulate(keep*v) mutated input batch")
                    continue
                Q_ref = reference_simulate(net, batch_ref["history"], batch_ref["calendar"], batch_ref["condition"], kv)
                ok_q, msg_q, err_q = _validate_simulate_output(Q, Q_ref, N, T, rows_q)

                ok_m, msg_m = _check_model_intact(net, snap, hook_id)
                if not (ok_p and ok_q and ok_m):
                    hard_failed = True
                    _record_case(cases, families, cname, cfam, False, f"Hard check failed: {msg_p}; {msg_q}; {msg_m}")
                    continue

                metrics = _compute_cohort_metrics(truth, P, Q, v, s, batch_ref["bias"])
                cohort_scores[cname] = metrics
                for k in metric_keys:
                    per_metric_list[k].append(metrics[k])

                failed_axes = [f"{k}={metrics[k]:.6f}>{COHORT_LIMITS[k]}" for k in metric_keys if metrics[k] > COHORT_LIMITS[k]]
                ok_c = len(failed_axes) == 0
                detail = (
                    f"PASS (rows={rows_p},{rows_q}, replay={max(err_p, err_q):.2e})"
                    if ok_c
                    else "Cohort SLA exceeded: " + ", ".join(failed_axes)
                )
                _record_case(cases, families, cname, cfam, ok_c, detail, metrics=metrics)
            except Exception as exc:
                hard_failed = True
                _record_case(cases, families, cname, cfam, False, f"Exception: {exc}\n{traceback.format_exc()[-400:]}")

    # 6. Pooled RMS SLA checks across all 12 cohorts
    if not hard_failed and all(len(per_metric_list[k]) == len(specs) for k in metric_keys):
        for k in metric_keys:
            val = float(np.sqrt(np.mean(np.square(per_metric_list[k]))))
            pooled_scores[k] = val
            lim = POOLED_LIMITS[k]
            ok_pool = val <= lim
            headroom_pct = (1.0 - val / lim) * 100.0
            _record_case(
                cases,
                families,
                f"pooled_{k}",
                "pooled_study_sla",
                ok_pool,
                f"{k}={val:.6f} <= {lim} (headroom {headroom_pct:+.1f}%)",
                metrics={"value": val, "limit": lim, "headroom_pct": round(headroom_pct, 2)},
            )
    else:
        for k in metric_keys:
            _record_case(
                cases,
                families,
                f"pooled_{k}",
                "pooled_study_sla",
                False,
                "Skipped due to earlier hard check failure",
            )

    # 7. Memory budget check (<= 3 GiB RSS)
    rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mib = rss_kib / 1024.0
    ok_mem = rss_mib <= MAX_RSS_MIB
    _record_case(
        cases,
        families,
        "memory_budget_rss",
        "resource_budget",
        ok_mem,
        f"Peak RSS {rss_mib:.1f} MiB <= {MAX_RSS_MIB:.1f} MiB",
        metrics={"peak_rss_mib": round(rss_mib, 2), "limit_mib": MAX_RSS_MIB},
    )

    if hook_handle is not None:
        hook_handle.remove()

    elapsed = time.perf_counter() - t0
    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (n_fail == 0 and total > 0) else 0.0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "runtime_sec": round(elapsed, 3),
        "peak_rss_mib": round(rss_mib, 2),
        "pooled_metrics": pooled_scores,
        "cohort_metrics": cohort_scores,
        "families": families,
        "cases": cases,
    }
    (log_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (log_dir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    print(f"Verification finished: pass={n_pass}/{total}, reward={reward:.1f}, elapsed={elapsed:.2f}s, rss={rss_mib:.1f}MiB")


if __name__ == "__main__":
    run_verification()
