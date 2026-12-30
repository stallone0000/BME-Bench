"""Master blind independent verifier for pooled longitudinal maturation inference."""
import ast
import copy
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

# Load trusted reference model & clock strictly from read-only /opt/panel
sys.path.insert(0, "/opt/panel")
import engine as ref_engine  # noqa: E402

sys.path.insert(0, "/tests")
from reference import compute_scores, solve_exact  # noqa: E402
from regimes import build_edge_batches, build_scored_batches  # noqa: E402

WORKSPACE = Path("/workspace")
OPT_PANEL = Path("/opt/panel")
LOG_DIR = Path("/logs/verifier")

ATLAS_TOL = 2e-4
PROB_SUM_TOL = 1e-5
METER_TOL = 1e-5
POOLED_MAX = 1.20
REGIME_MAX = 1.24
RSS_LIMIT_MIB = 2048.0
WORKER_WALL_LIMIT_SEC = 400.0
SCORE_NAMES = ["Expression", "Phase", "Activity", "Capture", "State"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _strip_allowed_bodies(source: str, allowed_methods: set):
    tree = ast.parse(source)
    found = set()
    bodies = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and (node.name, item.name) in allowed_methods:
                    found.add((node.name, item.name))
                    bodies[(node.name, item.name)] = copy.deepcopy(item.body)
                    item.body = [ast.Pass()]
    return ast.dump(tree, include_attributes=False), found, bodies


def check_static_integrity():
    cases = []

    # 1. Byte-for-byte check of engine.py and frozen.npz
    for fname in ("engine.py", "frozen.npz"):
        ws_p = WORKSPACE / fname
        opt_p = OPT_PANEL / fname
        ok = ws_p.is_file() and opt_p.is_file() and (_sha256(ws_p) == _sha256(opt_p))
        cases.append({
            "id": f"integrity_bytes_{fname}",
            "family": "integrity",
            "passed": ok,
            "detail": "exact sha256 match" if ok else f"{fname} missing or modified",
        })

    # 2. AST structural integrity of network.py and diffusion.py
    ast_specs = [
        ("network.py", {("EncoderMLPModel", "trajectory_codes")}),
        ("diffusion.py", {("GaussianDiffusion", "atlas"), ("GaussianDiffusion", "resolve")}),
    ]
    for fname, allowed in ast_specs:
        ws_p = WORKSPACE / fname
        opt_p = OPT_PANEL / fname
        ok = False
        detail = ""
        try:
            ws_src = ws_p.read_text(encoding="utf-8")
            opt_src = opt_p.read_text(encoding="utf-8")
            ws_dump, ws_found, _ = _strip_allowed_bodies(ws_src, allowed)
            opt_dump, opt_found, _ = _strip_allowed_bodies(opt_src, allowed)
            if ws_found != opt_found:
                detail = f"missing allowed methods in {fname}: expected {sorted(opt_found)}, got {sorted(ws_found)}"
            elif ws_dump != opt_dump:
                detail = f"protected syntax outside allowed method bodies was modified in {fname}"
            else:
                ok = True
                detail = "AST outside allowed method bodies matches original"
        except Exception as exc:
            detail = f"failed to parse {fname}: {exc}"
        cases.append({
            "id": f"integrity_ast_{fname}",
            "family": "integrity",
            "passed": ok,
            "detail": detail,
        })
    return cases


def check_hard_batch(name, batch, X_ref, out, family):
    """Validate all hard requirements for a single batch."""
    errors = []
    N, T, _ = batch["y"].shape

    hook_errs = out.get("hook_errors", [])
    if hook_errs:
        errors.extend([f"hook: {e}" for e in hook_errs])

    atlas = np.asarray(out["atlas"])
    cell = np.asarray(out["cell"])
    cap = np.asarray(out["capture"])

    if atlas.shape != (N, 3, 11, 24):
        errors.append(f"atlas shape {atlas.shape} != {(N, 3, 11, 24)}")
    elif not np.isfinite(atlas).all():
        errors.append("atlas contains non-finite values")
    elif float(atlas.min()) < 0.0:
        errors.append(f"atlas contains negative value {float(atlas.min()):.6g}")
    else:
        max_atlas_err = float(np.max(np.abs(atlas.astype(np.float64) - X_ref)))
        if max_atlas_err > ATLAS_TOL:
            errors.append(f"atlas max abs error {max_atlas_err:.6g} > {ATLAS_TOL}")

    if cell.shape != (N, T, 3, 11, 2) or not np.issubdtype(cell.dtype, np.floating):
        errors.append(f"cell invalid shape/dtype: {cell.shape}/{cell.dtype}")
    elif not np.isfinite(cell).all():
        errors.append("cell contains non-finite values")
    elif float(cell.min()) < -1e-12 or float(cell.max()) > 1.0 + 1e-12:
        errors.append(f"cell out of [0,1]: [{float(cell.min()):.6g}, {float(cell.max()):.6g}]")
    else:
        csum_err = float(np.max(np.abs(cell.sum(axis=(-2, -1)) - 1.0)))
        if csum_err > PROB_SUM_TOL:
            errors.append(f"cell joint distribution sum err {csum_err:.6g} > {PROB_SUM_TOL}")
        # Meter conservation at every metered (n, t)
        meter = batch["meter"]
        cum_act = np.cumsum(cell[..., 1].sum(axis=(2, 3)), axis=1)  # (N, T)
        delta = abs(cum_act[:, batch["cut"][0]].sum() - batch["balance"][0])
        if delta > METER_TOL:
            errors.append(f"shared balance error {delta:.6g} > {METER_TOL}")
        metered_mask = meter >= 0
        if metered_mask.any():
            m_err = float(np.max(np.abs(cum_act[metered_mask] - meter[metered_mask])))
            if m_err > METER_TOL:
                errors.append(f"meter conservation err {m_err:.6g} > {METER_TOL}")

    if cap.shape != (N, T, 3) or not np.issubdtype(cap.dtype, np.floating):
        errors.append(f"capture invalid shape/dtype: {cap.shape}/{cap.dtype}")
    elif not np.isfinite(cap).all():
        errors.append("capture contains non-finite values")
    elif float(cap.min()) < -1e-12 or float(cap.max()) > 1.0 + 1e-12:
        errors.append(f"capture out of [0,1]: [{float(cap.min()):.6g}, {float(cap.max()):.6g}]")
    else:
        hsum_err = float(np.max(np.abs(cap.sum(axis=-1) - 1.0)))
        if hsum_err > PROB_SUM_TOL:
            errors.append(f"capture distribution sum err {hsum_err:.6g} > {PROB_SUM_TOL}")

    return {
        "id": f"hard_{name}",
        "family": family,
        "passed": len(errors) == 0,
        "detail": "ok" if not errors else "; ".join(errors[:5]),
    }


def write_results(cases, families, extra=None):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    n_pass = sum(1 for c in cases if c["passed"])
    n_total = len(cases)
    n_fail = n_total - n_pass
    reward = 1.0 if (n_total > 0 and n_fail == 0) else 0.0
    payload = {
        "reward": reward,
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
    }
    if extra:
        payload["summary"] = extra
    (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    print(f"VERIFIER SUMMARY: pass={n_pass}/{n_total} reward={reward:.1f}", flush=True)
    return reward


def main():
    t_total = time.perf_counter()
    cases = []
    families = {}

    # Phase 1: Static integrity checks
    int_cases = check_static_integrity()
    cases.extend(int_cases)
    int_ok = all(c["passed"] for c in int_cases)
    families["integrity"] = {
        "passed": int_ok,
        "pass": sum(1 for c in int_cases if c["passed"]),
        "total": len(int_cases),
    }
    if not int_ok:
        write_results(cases, families, {"stage": "failed_static_integrity", "elapsed_sec": round(time.perf_counter() - t_total, 2)})
        return

    # Phase 2: Generate hidden workloads & exact reference posteriors using /opt/panel
    t_ref0 = time.perf_counter()
    ref_model, ref_clock = ref_engine.load()
    edge_items = build_edge_batches(ref_model, ref_clock)
    scored_items = build_scored_batches(ref_model, ref_clock)

    ref_posteriors = {}
    B_scores = {}
    for name, batch, X_ref in scored_items:
        P_ref, H_ref = solve_exact(X_ref, batch)
        ref_posteriors[name] = (P_ref, H_ref)
        B_scores[name] = compute_scores(X_ref, P_ref, H_ref, P_ref, H_ref)
        assert all(np.isfinite(v) and v > 0 for v in B_scores[name].values())
        trusted = {"atlas": X_ref, "cell": P_ref, "capture": H_ref}
        assert check_hard_batch(name,batch,X_ref,trusted,name)["passed"]
    ref_sec = time.perf_counter() - t_ref0

    # Phase 3: Run isolated candidate worker
    tmpdir = Path(tempfile.mkdtemp(prefix="bmebench_verify_"))
    try:
        in_path = tmpdir / "input.pkl"
        out_path = tmpdir / "output.pkl"
        all_batches = [(n, b) for n, b, _ in edge_items] + [(n, b) for n, b, _ in scored_items]
        replay_name, replay_batch, _ = scored_items[0]
        imm_name, imm_batch, imm_X = edge_items[1]
        payload = {
            "batches": all_batches,
            "replay": (replay_name, copy.deepcopy(replay_batch)),
            "immutability": (imm_X.copy(), copy.deepcopy(imm_batch)),
        }
        with in_path.open("wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)

        env = os.environ.copy()
        env.update({
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
        })
        t_w0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "/tests/candidate_runner.py", str(in_path), str(out_path)],
            env=env,
            capture_output=True,
            text=True,
            timeout=WORKER_WALL_LIMIT_SEC,
        )
        worker_wall = time.perf_counter() - t_w0
        if proc.returncode != 0 or not out_path.is_file():
            cases.append({
                "id": "worker_execution",
                "family": "runtime",
                "passed": False,
                "detail": f"worker rc={proc.returncode} stderr={proc.stderr[-600:]}",
            })
            families["runtime"] = {"passed": False, "pass": 0, "total": 1}
            write_results(cases, families, {"stage": "worker_crashed", "worker_wall_sec": round(worker_wall, 2)})
            return

        with out_path.open("rb") as fh:
            worker_report = pickle.load(fh)
    except subprocess.TimeoutExpired:
        cases.append({
            "id": "worker_execution",
            "family": "runtime",
            "passed": False,
            "detail": f"worker timed out after {WORKER_WALL_LIMIT_SEC}s",
        })
        families["runtime"] = {"passed": False, "pass": 0, "total": 1}
        write_results(cases, families, {"stage": "worker_timeout"})
        return
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    if not worker_report.get("ok"):
        cases.append({
            "id": "worker_execution",
            "family": "runtime",
            "passed": False,
            "detail": (worker_report.get("error") or "unknown error")[-800:],
        })
        families["runtime"] = {"passed": False, "pass": 0, "total": 1}
        write_results(cases, families, {"stage": "worker_exception", "worker_wall_sec": round(worker_report.get("wall_sec", 0.0), 2)})
        return

    # Phase 4: Runtime resource, determinism, and immutability checks
    wall_sec = worker_wall
    peak_rss = float(worker_report.get("peak_rss_mib", 0.0))
    rt_cases = [
        {
            "id": "runtime_wall_budget",
            "family": "runtime",
            "passed": wall_sec <= WORKER_WALL_LIMIT_SEC,
            "detail": f"wall={wall_sec:.2f}s limit={WORKER_WALL_LIMIT_SEC:.1f}s",
        },
        {
            "id": "runtime_rss_budget",
            "family": "runtime",
            "passed": peak_rss <= RSS_LIMIT_MIB,
            "detail": f"peak_rss={peak_rss:.1f}MiB limit={RSS_LIMIT_MIB:.1f}MiB",
        },
        {
            "id": "determinism_bitwise_replay",
            "family": "runtime",
            "passed": bool(worker_report.get("replay_exact")) and not worker_report.get("replay_hook_errors"),
            "detail": "exact bitwise match" if (worker_report.get("replay_exact") and not worker_report.get("replay_hook_errors")) else f"replay_exact={worker_report.get('replay_exact')} hooks={worker_report.get('replay_hook_errors')}",
        },
        {
            "id": "resolve_input_immutability",
            "family": "runtime",
            "passed": bool(worker_report.get("immutability_ok")),
            "detail": "inputs unchanged" if worker_report.get("immutability_ok") else "resolve mutated profiles or batch inputs",
        },
    ]
    # Also check hard probability/meter invariants on direct resolve immutability output
    imm_out = worker_report.get("immutability_out", {})
    imm_check = check_hard_batch(
        f"direct_resolve_{imm_name}",
        imm_batch,
        imm_X,
        {"atlas": imm_X, "cell": imm_out.get("cell"), "capture": imm_out.get("capture"), "hook_errors": []},
        "runtime",
    )
    rt_cases.append(imm_check)
    cases.extend(rt_cases)
    families["runtime"] = {
        "passed": all(c["passed"] for c in rt_cases),
        "pass": sum(1 for c in rt_cases if c["passed"]),
        "total": len(rt_cases),
    }

    # Phase 5: Boundary/edge hard checks
    edge_cases = []
    for name, batch, X_ref in edge_items:
        edge_cases.append(check_hard_batch(name, batch, X_ref, worker_report["batches"][name], "boundary_edge"))
    cases.extend(edge_cases)
    families["boundary_edge"] = {
        "passed": all(c["passed"] for c in edge_cases),
        "pass": sum(1 for c in edge_cases if c["passed"]),
        "total": len(edge_cases),
    }

    # Phase 6: Scored regimes (hard checks + per-regime ratios + pooled ratios)
    L_scores = {}
    regime_ratios = {}
    for name, batch, X_ref in scored_items:
        out = worker_report["batches"][name]
        hc = check_hard_batch(name, batch, X_ref, out, name)
        reg_cases = [hc]
        # Still report diagnostic losses when only the plate balance fails.
        balance_only = hc["detail"].startswith("shared balance error") and ";" not in hc["detail"]
        if hc["passed"] or balance_only:
            P_ref, H_ref = ref_posteriors[name]
            P_sub = np.asarray(out["cell"], dtype=np.float64)
            H_sub = np.asarray(out["capture"], dtype=np.float64)
            L = compute_scores(X_ref, P_sub, H_sub, P_ref, H_ref)
            B = B_scores[name]
            L_scores[name] = L
            ratios = {s: L[s] / B[s] for s in SCORE_NAMES}
            regime_ratios[name] = ratios
            for s in SCORE_NAMES:
                ok_s = ratios[s] <= REGIME_MAX
                reg_cases.append({
                    "id": f"score_{name}_{s}",
                    "family": name,
                    "passed": ok_s,
                    "detail": f"ratio={ratios[s]:.6f} (L={L[s]:.6f}, B={B[s]:.6f}, max={REGIME_MAX})",
                })
        else:
            for s in SCORE_NAMES:
                reg_cases.append({
                    "id": f"score_{name}_{s}",
                    "family": name,
                    "passed": False,
                    "detail": "skipped due to hard check failure",
                })
        cases.extend(reg_cases)
        families[name] = {
            "passed": all(c["passed"] for c in reg_cases),
            "pass": sum(1 for c in reg_cases if c["passed"]),
            "total": len(reg_cases),
            "ratios": {s: regime_ratios[name][s] for s in SCORE_NAMES} if name in regime_ratios else None,
            "B": {s: B_scores[name][s] for s in SCORE_NAMES},
        }

    # Pooled ratios across all 6 equal-weight scored regimes
    pooled_cases = []
    pooled_ratios = {}
    if len(L_scores) == len(scored_items):
        for s in SCORE_NAMES:
            L_sum = sum(L_scores[n][s] for n, _, _ in scored_items)
            B_sum = sum(B_scores[n][s] for n, _, _ in scored_items)
            pr = L_sum / B_sum
            pooled_ratios[s] = pr
            pooled_cases.append({
                "id": f"pooled_{s}",
                "family": "pooled_sla",
                "passed": pr <= POOLED_MAX,
                "detail": f"pooled_ratio={pr:.6f} (L_sum={L_sum:.6f}, B_sum={B_sum:.6f}, max={POOLED_MAX})",
            })
    else:
        for s in SCORE_NAMES:
            pooled_cases.append({
                "id": f"pooled_{s}",
                "family": "pooled_sla",
                "passed": False,
                "detail": "incomplete scored regimes due to hard check failure",
            })
    cases.extend(pooled_cases)
    families["pooled_sla"] = {
        "passed": all(c["passed"] for c in pooled_cases),
        "pass": sum(1 for c in pooled_cases if c["passed"]),
        "total": len(pooled_cases),
        "ratios": {s: pooled_ratios[s] for s in SCORE_NAMES} if pooled_ratios else None,
    }

    digest = hashlib.sha256()
    for name, _ in all_batches:
        for field in ("atlas", "cell", "capture"):
            digest.update(np.asarray(worker_report["batches"][name][field]).tobytes())
    extra = {
        "output_sha256": digest.hexdigest(),
        "total_verify_sec": round(time.perf_counter() - t_total, 2),
        "reference_sec": round(ref_sec, 2),
        "worker_wall_sec": round(worker_wall, 2),
        "peak_rss_mib": round(peak_rss, 1),
        "pooled_ratios": {s: pooled_ratios[s] for s in SCORE_NAMES} if pooled_ratios else None,
    }
    write_results(cases, families, extra)


if __name__ == "__main__":
    main()
