"""Independent hidden grader for longitudinal pooled transcript panels."""
import ast
import hashlib
import json
import os
import pathlib
import pickle
import subprocess
import sys
import time
import numpy as np

from workloads import (
    POOLED_LIMITS,
    REGIME_LIMITS,
    REF_DIR,
    estimate_center,
    generate_edge_cases,
    generate_regime,
    load_reference_model,
    regime_specs,
)

WORKSPACE = pathlib.Path("/workspace")
REF_PATH = pathlib.Path(REF_DIR)
LOG_DIR = pathlib.Path("/logs/verifier")
WORKER_TIMEOUT_SEC = 400.0
MAX_RSS_KIB = 2 * 1024 * 1024  # 2 GiB
ATLAS_TOL = 0.0002
PROB_SUM_TOL = 1e-5
EXPECTED_REV_INDICES = list(range(12))
EXPECTED_FWD_INDICES = list(range(13))
EXPECTED_MODEL_TIMES = [40 * j for j in range(13)]


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _skeleton_ast(source_text, allowed_methods):
    """Strip bodies of allowed (class_name, method_name) pairs and return AST dump."""
    tree = ast.parse(source_text)
    found = set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and (node.name, item.name) in allowed_methods:
                    found.add((node.name, item.name))
                    item.body = [ast.Pass()]
    return ast.dump(tree, include_attributes=False), found


def check_static_integrity():
    cases = []

    # 1. Byte-for-byte immutable files
    for fname in ("engine.py", "frozen.npz"):
        ws_file = WORKSPACE / fname
        ref_file = REF_PATH / fname
        ok = ws_file.is_file() and ref_file.is_file() and (_sha256(ws_file) == _sha256(ref_file))
        cases.append({
            "id": f"static_bytes_{fname.replace('.', '_')}",
            "family": "static_integrity",
            "passed": bool(ok),
            "detail": "exact match" if ok else f"{fname} modified or missing",
        })

    # 2. AST structural lock for network.py and diffusion.py
    ast_checks = [
        ("network.py", {("EncoderMLPModel", "trajectory_codes")}),
        ("diffusion.py", {("GaussianDiffusion", "atlas"), ("GaussianDiffusion", "resolve")}),
    ]
    for fname, allowed in ast_checks:
        ws_file = WORKSPACE / fname
        ref_file = REF_PATH / fname
        ok = False
        detail = ""
        try:
            ws_dump, ws_found = _skeleton_ast(ws_file.read_text(), allowed)
            ref_dump, ref_found = _skeleton_ast(ref_file.read_text(), allowed)
            ok = (ws_dump == ref_dump) and (ws_found == allowed) and (ref_found == allowed)
            detail = "AST skeleton matches" if ok else "unauthorized AST edit outside allowed method bodies"
        except Exception as exc:
            ok = False
            detail = f"AST parse error: {type(exc).__name__}: {exc}"
        cases.append({
            "id": f"static_ast_{fname.replace('.', '_')}",
            "family": "static_integrity",
            "passed": bool(ok),
            "detail": detail,
        })

    return cases


def _validate_hooks(hooks):
    errs = []
    if hooks.get("encoder_calls", 0) < 1:
        errs.append("encoder.forward not called")
    if hooks.get("rev_calls", 0) < 1:
        errs.append("ddim_reverse_sample not called")
    if hooks.get("rev_indices") != EXPECTED_REV_INDICES:
        errs.append(f"ddim_reverse_sample indices={hooks.get('rev_indices')} != 0..11")
    if not hooks.get("rev_all_int64", False):
        errs.append("ddim_reverse_sample received non-int64 t")
    if hooks.get("fwd_calls", 0) < 1:
        errs.append("ddim_sample not called")
    if hooks.get("fwd_indices") != EXPECTED_FWD_INDICES:
        errs.append(f"ddim_sample indices={hooks.get('fwd_indices')} != 0..12")
    if not hooks.get("fwd_all_int64", False):
        errs.append("ddim_sample received non-int64 t")
    if hooks.get("model_calls", 0) < 1:
        errs.append("MLPModel.forward not called")
    if hooks.get("model_times") != EXPECTED_MODEL_TIMES:
        errs.append(f"MLPModel.forward times={hooks.get('model_times')} != 40*(0..12)")
    if not hooks.get("model_all_int64", False):
        errs.append("MLPModel.forward received non-int64 timesteps")
    if not hooks.get("model_all_zmod", False):
        errs.append("MLPModel.forward called without z_mod")
    return errs


def _validate_outputs(atlas, cell, cap, atlas_ref, n_wells, n_visits, inputs_unmutated):
    errs = []
    if not inputs_unmutated:
        errs.append("input batch mutated")

    # Atlas checks
    if not isinstance(atlas, np.ndarray) or not np.issubdtype(atlas.dtype, np.floating):
        errs.append(f"atlas invalid dtype {getattr(atlas, 'dtype', type(atlas))}")
    elif atlas.shape != (n_wells, 3, 11, 24):
        errs.append(f"atlas shape {atlas.shape} != {(n_wells, 3, 11, 24)}")
    elif not np.isfinite(atlas).all():
        errs.append("atlas has non-finite values")
    elif float(atlas.min()) < 0.0:
        errs.append(f"atlas has negative value {float(atlas.min()):.6g}")
    else:
        max_err = float(np.max(np.abs(atlas.astype(np.float64) - atlas_ref)))
        if max_err > ATLAS_TOL:
            errs.append(f"atlas max abs err {max_err:.6g} > {ATLAS_TOL}")

    # Cell checks
    if not isinstance(cell, np.ndarray) or not np.issubdtype(cell.dtype, np.floating):
        errs.append(f"cell invalid dtype {getattr(cell, 'dtype', type(cell))}")
    elif cell.shape != (n_wells, n_visits, 3, 11, 2):
        errs.append(f"cell shape {cell.shape} != {(n_wells, n_visits, 3, 11, 2)}")
    elif not np.isfinite(cell).all():
        errs.append("cell has non-finite values")
    else:
        c64 = cell.astype(np.float64)
        if float(c64.min()) < 0.0 or float(c64.max()) > 1.0:
            errs.append(f"cell outside [0,1]: [{float(c64.min()):.16g}, {float(c64.max()):.16g}]")
        sum_err = float(np.max(np.abs(c64.sum(axis=(-2, -1)) - 1.0)))
        if sum_err > PROB_SUM_TOL:
            errs.append(f"cell sum err {sum_err:.6g} > {PROB_SUM_TOL}")

    # Capture checks
    if not isinstance(cap, np.ndarray) or not np.issubdtype(cap.dtype, np.floating):
        errs.append(f"capture invalid dtype {getattr(cap, 'dtype', type(cap))}")
    elif cap.shape != (n_wells, n_visits, 3):
        errs.append(f"capture shape {cap.shape} != {(n_wells, n_visits, 3)}")
    elif not np.isfinite(cap).all():
        errs.append("capture has non-finite values")
    else:
        h64 = cap.astype(np.float64)
        if float(h64.min()) < 0.0 or float(h64.max()) > 1.0:
            errs.append(f"capture outside [0,1]: [{float(h64.min()):.16g}, {float(h64.max()):.16g}]")
        sum_err = float(np.max(np.abs(h64.sum(axis=-1) - 1.0)))
        if sum_err > PROB_SUM_TOL:
            errs.append(f"capture sum err {sum_err:.6g} > {PROB_SUM_TOL}")

    return errs


def conservation(cell,batch):
    meter=batch['meter']
    draws=cell.astype(float)[...,1].sum((2,3)).cumsum(1)
    err=float(abs(draws[meter>=0]-meter[meter>=0]).max())
    return [] if err <= 1e-5 else [f"meter error {err:.8g}"]


def compute_losses(atlas,cell,cap,target,modes):
    # Integrate the squared and log scores over the conditional outcome law.
    def quadratic(pred,truth):
        return ((pred-truth)**2 + truth*(1-truth)).mean()

    def risks(p,h):
        q=p.sum(-1)
        ref=target.sum(-1)
        expr=np.einsum("ntcp,ncpg->ntcg",q,atlas)
        center=np.einsum("ntcp,ncpg->ntcg",ref,atlas)
        second=np.einsum("ntcp,ncpg->ntcg",ref,atlas**2)
        return dict(expression=float(np.mean((expr-center)**2+second-center**2)),
                    phase=float(10*quadratic(q.cumsum(-1)[...,:10],ref.cumsum(-1)[...,:10])),
                    activity=float(quadratic(p[...,1].sum(-1),target[...,1].sum(-1))),
                    capture=float(3*quadratic(h,modes)),
                    state=float(-(target*np.log(np.maximum(1.e-12,p))).sum((-1,-2)).mean()))
    return risks(cell.astype(float),cap.astype(float)),risks(target,modes)


def write_results(cases, meta):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    families = {}
    for c in cases:
        fam = c["family"]
        rec = families.setdefault(fam, {"total": 0, "pass": 0, "fail": 0})
        rec["total"] += 1
        if c["passed"]:
            rec["pass"] += 1
        else:
            rec["fail"] += 1

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    report = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "families": families,
        "meta": meta,
        "cases": cases,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n")
    print(f"VERIFIER SUMMARY: reward={reward:.1f} pass={n_pass}/{total} fail={n_fail}")


def main():
    tmp_dir = pathlib.Path(sys.argv[1])
    t_start = time.perf_counter()
    cases = []
    meta = {}

    # 1. Static integrity checks before executing candidate code
    static_cases = check_static_integrity()
    cases.extend(static_cases)
    if not all(c["passed"] for c in static_cases):
        meta["aborted_after_static"] = True
        meta["total_sec"] = round(time.perf_counter() - t_start, 3)
        write_results(cases, meta)
        return

    # 2. Generate hidden workloads strictly from /opt/panel
    ref_model, ref_clock = load_reference_model()
    center = estimate_center(ref_model)
    edge_data = generate_edge_cases(ref_model, ref_clock, center)
    specs = regime_specs()
    regime_data = []
    for sp in specs:
        batch, atlas_ref = generate_regime(ref_model, ref_clock, center, sp)
        regime_data.append((sp, batch, atlas_ref))

    in_path = tmp_dir / "inputs.pkl"
    out_path = tmp_dir / "outputs.pkl"
    payload = {
        "edge": [(name, b) for name, b, _ in edge_data],
        "regimes": [(sp["name"], b) for sp, b, _ in regime_data],
    }
    with open(in_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    # 3. Execute candidate in a single isolated worker with 400s limit
    env = os.environ.copy()
    env.update({
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    worker_script = pathlib.Path(__file__).with_name("worker.py")
    t_w0 = time.perf_counter()
    worker_ok = False
    worker_detail = ""
    try:
        proc = subprocess.run(
            [sys.executable, str(worker_script), str(in_path), str(out_path)],
            cwd="/workspace",
            env=env,
            capture_output=True,
            text=True,
            timeout=WORKER_TIMEOUT_SEC,
        )
        worker_wall = time.perf_counter() - t_w0
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "")[-1200:]
            worker_detail = f"worker exited with rc={proc.returncode}: {err_tail}"
        elif not out_path.is_file():
            worker_detail = "worker produced no output file"
        else:
            worker_ok = True
            worker_detail = f"completed in {worker_wall:.2f}s"
    except subprocess.TimeoutExpired:
        worker_wall = time.perf_counter() - t_w0
        worker_detail = f"worker timed out after {WORKER_TIMEOUT_SEC:.0f}s"
    except Exception as exc:
        worker_wall = time.perf_counter() - t_w0
        worker_detail = f"worker launch error: {type(exc).__name__}: {exc}"

    meta["worker_wall_sec"] = round(worker_wall, 3)

    if not worker_ok:
        cases.append({
            "id": "worker_execution",
            "family": "resource_budget",
            "passed": False,
            "detail": worker_detail,
        })
        meta["total_sec"] = round(time.perf_counter() - t_start, 3)
        write_results(cases, meta)
        return

    with open(out_path, "rb") as f:
        worker_out = pickle.load(f)

    peak_rss_kib = int(worker_out.get("peak_rss_kib", 0))
    elapsed_sec = float(worker_out.get("elapsed_sec", worker_wall))
    meta["worker_elapsed_sec"] = round(elapsed_sec, 3)
    meta["peak_rss_mib"] = round(peak_rss_kib / 1024.0, 2)

    cases.append({
        "id": "resource_time_limit",
        "family": "resource_budget",
        "passed": bool(worker_wall <= WORKER_TIMEOUT_SEC and elapsed_sec <= WORKER_TIMEOUT_SEC),
        "detail": f"wall={worker_wall:.2f}s elapsed={elapsed_sec:.2f}s limit={WORKER_TIMEOUT_SEC:.0f}s",
    })
    cases.append({
        "id": "resource_memory_limit",
        "family": "resource_budget",
        "passed": bool(0 < peak_rss_kib <= MAX_RSS_KIB),
        "detail": f"peak_rss={peak_rss_kib / 1024.0:.1f} MiB limit=2048.0 MiB",
    })

    # 4. Validate edge cases, determinism & resolve immutability
    for name, batch, atlas_ref in edge_data:
        rec = worker_out["edge"].get(name)
        n_w, n_t, _ = batch["y"].shape
        if rec is None:
            errs = ["missing edge output"]
        else:
            errs = _validate_hooks(rec["hooks"]) + _validate_outputs(
                rec["atlas"], rec["cell"], rec["capture"], atlas_ref, n_w, n_t, rec["inputs_unmutated"]
            )
            if not errs:
                errs.extend(conservation(rec["cell"], batch))
            if name == "edge_determinism":
                if not worker_out.get("determinism_ok", False):
                    errs.append("non-deterministic output across identical runs")
                if not worker_out.get("resolve_profiles_unmutated", False):
                    errs.append("resolve mutated profiles or batch inputs")
        cases.append({
            "id": name,
            "family": "boundary_invariants",
            "passed": len(errs) == 0,
            "detail": "ok" if not errs else "; ".join(errs),
        })

    # 5. Validate and score all six hidden regimes
    from posterior import distribution
    regime_losses = []
    floors = []
    for sp, batch, atlas_ref in regime_data:
        name = sp["name"]
        fam = sp["family"]
        rec = worker_out["regimes"].get(name)
        n_w, n_t, _ = batch["y"].shape
        if rec is None:
            cases.append({
                "id": name,
                "family": fam,
                "passed": False,
                "detail": "missing regime output",
            })
            continue

        errs = _validate_hooks(rec["hooks"]) + _validate_outputs(
            rec["atlas"], rec["cell"], rec["capture"], atlas_ref, n_w, n_t, rec["inputs_unmutated"]
        )
        losses = floor = None
        if not errs:
            errs.extend(conservation(rec["cell"], batch))
            target,modes=distribution(batch,atlas_ref)
            assert not conservation(target,batch)
            losses,floor = compute_losses(atlas_ref,rec["cell"],rec["capture"],target,modes)
            floors.append(floor)
            regime_losses.append(losses)
            for metric, lim in REGIME_LIMITS.items():
                val = losses[metric]/floor[metric]
                if not (val <= lim):
                    errs.append(f"{metric}={val:.6f} > {lim}")
        atlas_err = (
            float(np.max(np.abs(rec["atlas"].astype(np.float64) - atlas_ref)))
            if isinstance(rec["atlas"], np.ndarray) and rec["atlas"].shape == atlas_ref.shape
            else None
        )
        cases.append({
            "id": name,
            "family": fam,
            "passed": len(errs) == 0,
            "losses": losses, "conditional_minima": floor,
            "ratios": {k: losses[k]/floor[k] for k in losses} if losses else None,
            "atlas_max_err": atlas_err,
            "detail": "ok" if not errs else "; ".join(errs),
        })

    # 6. Ratio of pooled unweighted means across all six regimes
    if len(regime_losses) == len(specs):
        pooled = {
            m: float(np.mean([r[m] for r in regime_losses])/np.mean([r[m] for r in floors])) for m in POOLED_LIMITS
        }
        max_per_regime = {
            m: float(np.max([r[m]/f[m] for r,f in zip(regime_losses,floors)])) for m in REGIME_LIMITS
        }
        meta["pooled_ratios"] = pooled
        meta["max_regime_ratios"] = max_per_regime
        for metric, lim in POOLED_LIMITS.items():
            val = pooled[metric]
            hdrm = (lim - val) / lim * 100.0
            cases.append({
                "id": f"pooled_{metric}",
                "family": "pooled_sla",
                "passed": bool(val <= lim),
                "value": val,
                "limit": lim,
                "headroom_pct": round(hdrm, 2),
                "detail": f"{val:.6f} <= {lim} (headroom {hdrm:+.1f}%)",
            })
    else:
        for metric, lim in POOLED_LIMITS.items():
            cases.append({
                "id": f"pooled_{metric}",
                "family": "pooled_sla",
                "passed": False,
                "limit": lim,
                "detail": f"only {len(regime_losses)}/{len(specs)} valid regimes",
            })

    meta["total_sec"] = round(time.perf_counter() - t_start, 3)
    write_results(cases, meta)


if __name__ == "__main__":
    main()
