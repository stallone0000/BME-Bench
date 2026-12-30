"""Independent adversarial hidden verifier for paired laboratory reconstruction."""

import ast
import hashlib
import json
import os
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from hidden_cohorts import (
    COHORT_SPECS,
    MODEL_PREFIX_SHA256,
    MODEL_SUFFIX_SHA256,
    PANEL_SHA256,
    POOLED_LIMITS,
    cohort_limits,
    generate_scored_cohort,
    generate_small_probe,
    load_ref_model,
    ref_simulate,
    score_cohort,
    slice_release_batch,
)

WORKSPACE = Path(os.environ.get("VERIFY_WORKSPACE", "/workspace"))
LOG_DIR = Path(os.environ.get("VERIFY_LOG_DIR", "/logs/verifier"))
MAX_RSS_MIB = 3072.0
FORBIDDEN_SHADOW_METHODS = {
    "__init__",
    "extract_pad_mask",
    "extract_date_by_index",
    "calc_time_delta",
    "encode_inputs",
    "inference_edit",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def snapshot_batch(batch: dict) -> dict[str, bytes]:
    return {k: np.ascontiguousarray(v).tobytes() for k, v in batch.items()}


def check_batch_unmodified(batch: dict, snap: dict[str, bytes]) -> str | None:
    if set(batch.keys()) != set(snap.keys()):
        return "Input batch dictionary keys were mutated"
    for k, old_bytes in snap.items():
        v = batch[k]
        if not isinstance(v, np.ndarray):
            return f"Input batch[{k!r}] is no longer a NumPy array"
        if np.ascontiguousarray(v).tobytes() != old_bytes:
            return f"Input batch[{k!r}] was mutated in place"
    return None


def snapshot_model_params(net: torch.nn.Module) -> dict[str, bytes]:
    return {name: p.detach().cpu().contiguous().numpy().tobytes() for name, p in net.named_parameters()}


def check_model_intact(net: torch.nn.Module, param_snap: dict[str, bytes], hook_id: int) -> str | None:
    if net.training:
        return "Model switched out of eval mode"
    if hook_id not in getattr(net.concept_act, "_forward_hooks", {}):
        return "Rate activation hook on concept_act was removed or tampered with"
    cur_names = []
    for name, p in net.named_parameters():
        cur_names.append(name)
        if p.device.type != "cpu":
            return f"Parameter {name} moved off CPU"
        if p.dtype != torch.float64:
            return f"Parameter {name} dtype changed from float64 to {p.dtype}"
        if p.requires_grad:
            return f"Parameter {name} has requires_grad=True"
        if name not in param_snap:
            return f"Unexpected extra parameter {name}"
        if p.detach().cpu().contiguous().numpy().tobytes() != param_snap[name]:
            return f"Frozen parameter {name} was modified"
    if set(cur_names) != set(param_snap.keys()):
        return "Parameter set of LabModel changed"
    return None


def check_artifact_and_marker_integrity() -> tuple[bool, dict]:
    panel_path = WORKSPACE / "panel.npz"
    model_path = WORKSPACE / "model.py"
    if not panel_path.is_file():
        return False, {"error": "Missing /workspace/panel.npz"}
    if not model_path.is_file():
        return False, {"error": "Missing /workspace/model.py"}

    panel_hash = sha256_bytes(panel_path.read_bytes())
    if panel_hash != PANEL_SHA256:
        return False, {"error": f"panel.npz modified (sha256={panel_hash})"}

    raw = model_path.read_bytes()
    if raw.count(b"# BEGIN EXTENSION") != 1 or raw.count(b"# END EXTENSION") != 1:
        return False, {"error": "model.py must contain # BEGIN EXTENSION and # END EXTENSION exactly once"}

    lines = raw.splitlines(keepends=True)
    b_idx = [i for i, ln in enumerate(lines) if ln.strip() == b"# BEGIN EXTENSION"]
    e_idx = [i for i, ln in enumerate(lines) if ln.strip() == b"# END EXTENSION"]
    if len(b_idx) != 1 or len(e_idx) != 1 or b_idx[0] >= e_idx[0]:
        return False, {"error": "Extension markers must appear on their own lines in valid order"}

    prefix = b"".join(lines[: b_idx[0] + 1])
    suffix = b"".join(lines[e_idx[0] :])
    if sha256_bytes(prefix) != MODEL_PREFIX_SHA256:
        return False, {"error": "Bytes before # BEGIN EXTENSION were modified"}
    if sha256_bytes(suffix) != MODEL_SUFFIX_SHA256:
        return False, {"error": "Bytes after # END EXTENSION were modified"}

    # AST check: ensure extension region does not shadow frozen LabModel methods
    try:
        tree = ast.parse(raw.decode("utf-8"))
    except Exception as exc:
        return False, {"error": f"Failed to parse model.py AST: {exc}"}

    lab_classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LabModel"]
    if len(lab_classes) != 1:
        return False, {"error": "Expected exactly one LabModel class definition"}
    method_counts: dict[str, int] = {}
    for node in lab_classes[0].body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            method_counts[node.name] = method_counts.get(node.name, 0) + 1
    for mname in FORBIDDEN_SHADOW_METHODS:
        if method_counts.get(mname, 0) != 1:
            return False, {"error": f"Frozen LabModel method {mname!r} was shadowed or duplicated"}

    return True, {"panel_sha256": panel_hash, "prefix_ok": True, "suffix_ok": True, "ast_ok": True}


def validate_reconstruct_output(res, N: int, T: int, K: int) -> tuple[bool, str | None, np.ndarray | None, np.ndarray | None]:
    if type(res) is not tuple or len(res) != 2:
        return False, f"reconstruct must return a 2-tuple, got {type(res).__name__}", None, None
    u, s = res
    if type(u) is not np.ndarray or type(s) is not np.ndarray:
        return False, f"reconstruct outputs must be exact np.ndarray, got ({type(u).__name__}, {type(s).__name__})", None, None
    if u.dtype != np.float64 or s.dtype != np.float64:
        return False, f"reconstruct dtypes must be float64, got ({u.dtype}, {s.dtype})", None, None
    if u.shape != (N, T, 3) or s.shape != (N, K):
        return False, f"reconstruct shapes mismatch: got ({u.shape}, {s.shape}), expected ({(N, T, 3)}, {(N, K)})", None, None
    if not np.isfinite(u).all() or not np.isfinite(s).all():
        return False, "reconstruct returned non-finite values", None, None
    u_min, u_max = float(u.min()), float(u.max())
    if u_min < -0.55 or u_max > 0.55:
        return False, f"edit estimates out of [-0.55, 0.55]: [{u_min:.6g}, {u_max:.6g}]", None, None
    s_min, s_max = float(s.min()), float(s.max())
    if s_min < -1.0 - 1e-10 or s_max > 1.0 + 1e-10:
        return False, f"state estimates out of [-1, 1]±1e-10: [{s_min:.12g}, {s_max:.12g}]", None, None
    return True, None, u, s


def validate_simulate_output(
    net,
    ref_net,
    batch: dict,
    edits: np.ndarray,
    hook_state: dict,
    param_snap: dict[str, bytes],
    hook_id: int,
) -> tuple[bool, str | None, np.ndarray | None, float]:
    N, T, _ = edits.shape
    b_snap = snapshot_batch(batch)
    e_snap = np.ascontiguousarray(edits).tobytes()
    hook_state["rows"] = 0
    hook_state["calls"] = 0

    try:
        y = net.simulate(batch, edits)
    except Exception as exc:
        return False, f"simulate raised {type(exc).__name__}: {exc}", None, float("nan")

    if hook_state["rows"] < N * T:
        return (
            False,
            f"Rate activation hook observed only {hook_state['rows']} rows (< N*T={N * T}); inference_edit bypassed",
            None,
            float("nan"),
        )
    mut_err = check_batch_unmodified(batch, b_snap)
    if mut_err is not None:
        return False, mut_err, None, float("nan")
    if np.ascontiguousarray(edits).tobytes() != e_snap:
        return False, "Input edits array was mutated in place during simulate", None, float("nan")
    m_err = check_model_intact(net, param_snap, hook_id)
    if m_err is not None:
        return False, m_err, None, float("nan")

    if type(y) is not np.ndarray:
        return False, f"simulate output must be exact np.ndarray, got {type(y).__name__}", None, float("nan")
    if y.dtype != np.float64:
        return False, f"simulate dtype must be float64, got {y.dtype}", None, float("nan")
    if y.shape != (N, T, 8):
        return False, f"simulate shape mismatch: got {y.shape}, expected {(N, T, 8)}", None, float("nan")
    if not np.isfinite(y).all():
        return False, "simulate returned non-finite values", None, float("nan")
    y_min, y_max = float(y.min()), float(y.max())
    if y_min < 0.20 or y_max > 4.00:
        return False, f"simulate outputs outside [0.20, 4.00]: [{y_min:.6g}, {y_max:.6g}]", None, float("nan")

    y_ref = ref_simulate(ref_net, batch["history"], batch["calendar"], batch["condition"], edits)
    max_err = float(np.max(np.abs(y - y_ref)))
    if max_err > 1e-7:
        return False, f"simulate replay max abs error {max_err:.3e} exceeds 1e-7", None, max_err
    return True, None, y, max_err


def run_reconstruct_checked(net, batch: dict, N: int, T: int, K: int, param_snap: dict[str, bytes], hook_id: int):
    b_snap = snapshot_batch(batch)
    try:
        res = net.reconstruct(batch)
    except Exception as exc:
        return False, f"reconstruct raised {type(exc).__name__}: {exc}", None, None
    mut_err = check_batch_unmodified(batch, b_snap)
    if mut_err is not None:
        return False, mut_err, None, None
    m_err = check_model_intact(net, param_snap, hook_id)
    if m_err is not None:
        return False, m_err, None, None
    return validate_reconstruct_output(res, N, T, K)


def peak_rss_mib() -> float:
    # Linux ru_maxrss is in KiB
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def main() -> int:
    t_start = time.time()
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    cases: list[dict] = []
    families: dict[str, dict] = {}

    def record(case_id: str, family: str, passed: bool, detail: dict):
        cases.append({"id": case_id, "family": family, "passed": bool(passed), "detail": detail})
        f = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        f["total"] += 1
        if passed:
            f["pass"] += 1
        else:
            f["fail"] += 1

    def finalize_and_write(early_stop_reason: str | None = None):
        total = len(cases)
        n_pass = sum(1 for c in cases if c["passed"])
        n_fail = total - n_pass
        all_ok = (n_fail == 0) and (early_stop_reason is None) and (total == 17)
        reward = 1.0 if all_ok else 0.0
        rss = peak_rss_mib()
        elapsed = round(time.time() - t_start, 3)
        payload = {
            "reward": reward,
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "families": families,
            "cases": cases,
            "peak_rss_mib": round(rss, 2),
            "elapsed_sec": elapsed,
            "early_stop_reason": early_stop_reason,
        }
        (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
        (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n")
        print(
            f"[verifier] reward={reward:.1f} pass={n_pass}/{total} "
            f"peak_rss={rss:.1f}MiB elapsed={elapsed:.1f}s"
            + (f" early_stop={early_stop_reason}" if early_stop_reason else "")
        )
        return 0

    # 1. Artifact and marker integrity
    ok_art, art_detail = check_artifact_and_marker_integrity()
    record("artifact_and_marker_integrity", "integrity_and_probes", ok_art, art_detail)
    if not ok_art:
        return finalize_and_write(f"hard_integrity_failure: {art_detail.get('error')}")

    # Load isolated reference model from verified panel.npz
    ref_net = load_ref_model(WORKSPACE / "panel.npz")

    # Import candidate /workspace/model.py and create ONE LabModel instance
    if str(WORKSPACE) not in sys.path:
        sys.path.insert(0, str(WORKSPACE))
    try:
        import model as cand_model
        net = cand_model.load_model()
    except Exception as exc:
        record("determinism_and_isolation", "integrity_and_probes", False, {"error": f"load_model failed: {exc}"})
        return finalize_and_write(f"load_model_exception: {exc}")

    # Verify candidate model matches verified panel.npz initially
    ref_snap = snapshot_model_params(ref_net)
    param_snap = snapshot_model_params(net)
    if set(param_snap.keys()) != set(ref_snap.keys()) or any(param_snap[k] != ref_snap[k] for k in ref_snap):
        record("determinism_and_isolation", "integrity_and_probes", False, {"error": "load_model parameters do not match panel.npz"})
        return finalize_and_write("initial_param_mismatch")

    # Attach rate activation hook to net.concept_act
    hook_state = {"rows": 0, "calls": 0}

    def _rate_hook(_module, _inp, out):
        hook_state["calls"] += 1
        if isinstance(out, torch.Tensor) and out.ndim >= 1:
            hook_state["rows"] += int(out.shape[0])

    hook_handle = net.concept_act.register_forward_hook(_rate_hook)
    hook_id = hook_handle.id

    m_err = check_model_intact(net, param_snap, hook_id)
    if m_err is not None:
        record("determinism_and_isolation", "integrity_and_probes", False, {"error": m_err})
        return finalize_and_write(f"initial_model_state_invalid: {m_err}")

    # 2. Determinism and cross-study isolation probe (small 2-visit release repeated after another study)
    try:
        p_det = generate_small_probe(ref_net, seed=770001, N=4, T=2, M=10, K=24, full_row_nan=False)
        p_mid = generate_small_probe(ref_net, seed=770002, N=2, T=3, M=12, K=12, full_row_nan=False)

        ok1, err1, u1, s1 = run_reconstruct_checked(net, p_det, 4, 2, 24, param_snap, hook_id)
        if not ok1:
            raise RuntimeError(f"first reconstruct failed: {err1}")
        okP1, errP1, P1, eP1 = validate_simulate_output(net, ref_net, p_det, u1, hook_state, param_snap, hook_id)
        if not okP1:
            raise RuntimeError(f"first simulate(v) failed: {errP1}")
        okQ1, errQ1, Q1, eQ1 = validate_simulate_output(net, ref_net, p_det, p_det["keep"] * u1, hook_state, param_snap, hook_id)
        if not okQ1:
            raise RuntimeError(f"first simulate(keep*v) failed: {errQ1}")

        # Intervening distinct study on the SAME model instance
        okm, errm, um, sm = run_reconstruct_checked(net, p_mid, 2, 3, 12, param_snap, hook_id)
        if not okm:
            raise RuntimeError(f"intervening study reconstruct failed: {errm}")
        okPm, errPm, _, _ = validate_simulate_output(net, ref_net, p_mid, um, hook_state, param_snap, hook_id)
        if not okPm:
            raise RuntimeError(f"intervening study simulate failed: {errPm}")

        # Repeat exact first 2-visit release
        ok2, err2, u2, s2 = run_reconstruct_checked(net, p_det, 4, 2, 24, param_snap, hook_id)
        if not ok2:
            raise RuntimeError(f"repeat reconstruct failed: {err2}")
        okP2, errP2, P2, _ = validate_simulate_output(net, ref_net, p_det, u2, hook_state, param_snap, hook_id)
        if not okP2:
            raise RuntimeError(f"repeat simulate(v) failed: {errP2}")
        okQ2, errQ2, Q2, _ = validate_simulate_output(net, ref_net, p_det, p_det["keep"] * u2, hook_state, param_snap, hook_id)
        if not okQ2:
            raise RuntimeError(f"repeat simulate(keep*v) failed: {errQ2}")

        du = float(np.max(np.abs(u1 - u2)))
        ds = float(np.max(np.abs(s1 - s2)))
        dP = float(np.max(np.abs(P1 - P2)))
        dQ = float(np.max(np.abs(Q1 - Q2)))
        max_det = max(du, ds, dP, dQ)
        det_ok = max_det <= 1e-10
        record(
            "determinism_and_isolation",
            "integrity_and_probes",
            det_ok,
            {"du": du, "ds": ds, "dP": dP, "dQ": dQ, "replay_err": max(eP1, eQ1)},
        )
        if not det_ok:
            return finalize_and_write(f"determinism_failed: max_diff={max_det:.3e}")
    except Exception as exc:
        record("determinism_and_isolation", "integrity_and_probes", False, {"error": str(exc)})
        return finalize_and_write(f"determinism_probe_failed: {exc}")

    # 3. Small shape & boundary probes
    small_probes = [
        ("probe_minimal_missing", 770011, 2, 2, 4, 4, True),
        ("probe_irregular_dims", 770012, 6, 3, 15, 36, False),
        ("probe_full_single_release_replay", 770013, 8, 4, 20, 48, True),
    ]
    for pname, pseed, pN, pT, pM, pK, full_nan in small_probes:
        try:
            pb = generate_small_probe(ref_net, seed=pseed, N=pN, T=pT, M=pM, K=pK, full_row_nan=full_nan)
            oku, erru, pu, ps = run_reconstruct_checked(net, pb, pN, pT, pK, param_snap, hook_id)
            if not oku:
                raise RuntimeError(erru)
            okP, errP, pP, eP = validate_simulate_output(net, ref_net, pb, pu, hook_state, param_snap, hook_id)
            if not okP:
                raise RuntimeError(errP)
            okQ, errQ, pQ, eQ = validate_simulate_output(net, ref_net, pb, pb["keep"] * pu, hook_state, param_snap, hook_id)
            if not okQ:
                raise RuntimeError(errQ)
            detail = {"N": pN, "T": pT, "M": pM, "K": pK, "replay_err": max(eP, eQ)}
            if pname == "probe_full_single_release_replay":
                # Explicit edit sensitivity check on two distinct valid edit tensors
                rng_e = np.random.default_rng(770099)
                e_a = rng_e.uniform(-0.18, 0.18, size=(pN, pT, 3))
                e_b = -e_a
                okA, errA, yA, rA = validate_simulate_output(net, ref_net, pb, e_a, hook_state, param_snap, hook_id)
                if not okA:
                    raise RuntimeError(f"explicit edit A replay failed: {errA}")
                okB, errB, yB, rB = validate_simulate_output(net, ref_net, pb, e_b, hook_state, param_snap, hook_id)
                if not okB:
                    raise RuntimeError(f"explicit edit B replay failed: {errB}")
                sens = float(np.max(np.abs(yA - yB)))
                if sens < 1e-3:
                    raise RuntimeError(f"simulate insensitive to edits (max diff {sens:.3e})")
                detail["explicit_replay_err"] = max(rA, rB)
                detail["edit_sensitivity"] = sens
            record(pname, "integrity_and_probes", True, detail)
        except Exception as exc:
            record(pname, "integrity_and_probes", False, {"error": str(exc)})
            return finalize_and_write(f"probe_failed_{pname}: {exc}")

    # 4. Ten scored cohorts (causal 3-release protocol + immutable commitment + scoring)
    cohort_scores: list[dict] = []
    for spec in COHORT_SPECS:
        cid = spec["id"]
        fam = spec["family"]
        t_c = time.time()
        batch, truth = generate_scored_cohort(ref_net, spec, N=144)
        lims, cls_name, mean_keep = cohort_limits(batch)

        v_comm = np.empty((144, 12, 3), dtype=np.float64)
        s_comm = np.empty((144, 144), dtype=np.float64)

        try:
            for rel_idx, T_r in enumerate((4, 8, 12)):
                K_r = 12 * T_r
                b_rel = slice_release_batch(batch, T_r)
                oku, erru, u_r, s_r = run_reconstruct_checked(net, b_rel, 144, T_r, K_r, param_snap, hook_id)
                if not oku:
                    raise RuntimeError(f"release {rel_idx + 1} (T={T_r}): {erru}")
                # Immutable commitment of last 4 visits and last 48 calibration coordinates
                v_comm[:, 4 * rel_idx : 4 * (rel_idx + 1), :] = u_r[:, -4:, :].copy()
                s_comm[:, 48 * rel_idx : 48 * (rel_idx + 1)] = s_r[:, -48:].copy()

            b_final = slice_release_batch(batch, 12)
            okP, errP, P, eP = validate_simulate_output(net, ref_net, b_final, v_comm, hook_state, param_snap, hook_id)
            if not okP:
                raise RuntimeError(f"simulate(v): {errP}")
            okQ, errQ, Q, eQ = validate_simulate_output(
                net, ref_net, b_final, b_final["keep"] * v_comm, hook_state, param_snap, hook_id
            )
            if not okQ:
                raise RuntimeError(f"simulate(keep*v): {errQ}")
        except Exception as exc:
            record(cid, fam, False, {"error": str(exc), "class": cls_name})
            return finalize_and_write(f"hard_check_failed_{cid}: {exc}")

        sc = score_cohort(truth, v_comm, s_comm, P, Q)
        cohort_scores.append(sc)
        checks = {m: (sc[m] <= lims[m]) for m in POOLED_LIMITS}
        headroom = {m: round((1.0 - sc[m] / lims[m]) * 100.0, 2) for m in POOLED_LIMITS}
        passed = all(checks.values())
        blowup = any(sc[m] > 5.0 * lims[m] for m in POOLED_LIMITS)

        record(
            cid,
            fam,
            passed,
            {
                "class": cls_name,
                "mean_keep": round(mean_keep, 4),
                "scores": {m: round(sc[m], 6) for m in POOLED_LIMITS},
                "limits": lims,
                "checks": checks,
                "headroom_pct": headroom,
                "replay_err": max(eP, eQ),
                "sec": round(time.time() - t_c, 2),
            },
        )
        if blowup:
            return finalize_and_write(f"early_stop_5x_limit_exceeded_{cid}")

    # 5. Pooled RMS across all 10 cohorts
    pooled_scores = {
        m: float(np.sqrt(np.mean([sc[m] ** 2 for sc in cohort_scores])))
        for m in POOLED_LIMITS
    }
    pooled_checks = {m: (pooled_scores[m] <= POOLED_LIMITS[m]) for m in POOLED_LIMITS}
    pooled_headroom = {m: round((1.0 - pooled_scores[m] / POOLED_LIMITS[m]) * 100.0, 2) for m in POOLED_LIMITS}
    record(
        "pooled_five_metrics",
        "pooled_and_resources",
        all(pooled_checks.values()),
        {
            "scores": {m: round(pooled_scores[m], 6) for m in POOLED_LIMITS},
            "limits": POOLED_LIMITS,
            "checks": pooled_checks,
            "headroom_pct": pooled_headroom,
        },
    )

    # 6. Peak worker RSS and final frozen model integrity
    rss = peak_rss_mib()
    final_m_err = check_model_intact(net, param_snap, hook_id)
    res_ok = (rss <= MAX_RSS_MIB) and (final_m_err is None)
    record(
        "resource_memory_budget",
        "pooled_and_resources",
        res_ok,
        {
            "peak_rss_mib": round(rss, 2),
            "max_rss_mib": MAX_RSS_MIB,
            "model_intact": final_m_err is None,
            "error": final_m_err,
        },
    )

    hook_handle.remove()
    return finalize_and_write()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        err_txt = traceback.format_exc()
        (LOG_DIR / "results.json").write_text(
            json.dumps(
                {
                    "reward": 0.0,
                    "counts": {"total": 1, "pass": 0, "fail": 1},
                    "families": {"internal": {"total": 1, "pass": 0, "fail": 1}},
                    "cases": [{"id": "verifier_exception", "family": "internal", "passed": False, "detail": {"traceback": err_txt}}],
                },
                indent=2,
            )
            + "\n"
        )
        (LOG_DIR / "reward.txt").write_text("0.0\n")
        print(err_txt, file=sys.stderr)
        sys.exit(0)
