"""Independent blind verifier orchestrator: integrity, hooks, hard invariants, conditional SLAs."""
import ast
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))
sys.path.insert(0, "/opt/panel")

from reference import conditional_losses, reference_atlas, reference_resolve
from regimes import build_boundary_batches, build_immutability_batch, build_scored_regimes

SCORES = ["Expression", "Phase", "Activity", "Capture", "State"]
POOLED_MAX = 1.20
REGIME_MAX = 1.24
WORKER_WALL_LIMIT_SEC = 400.0
PEAK_RSS_LIMIT_MIB = 2048.0


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _strip_allowed_method_bodies(src_text: str, allowed_methods: set[tuple[str, str]]):
    tree = ast.parse(src_text)
    found = set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and (node.name, item.name) in allowed_methods:
                    found.add((node.name, item.name))
                    item.body = [ast.Pass()]
    return ast.dump(tree, include_attributes=False), found


def check_workspace_integrity():
    """Check engine.py/frozen.npz byte-for-byte, AST of network.py & diffusion.py, and no shadowing files."""
    cases = []
    ws = Path("/workspace")
    ref = Path("/opt/panel")

    for fname in ["engine.py", "frozen.npz"]:
        p_ws = ws / fname
        p_ref = ref / fname
        ok = p_ws.is_file() and p_ref.is_file() and (_sha256(p_ws) == _sha256(p_ref))
        cases.append({
            "id": f"integrity_bytes_{fname}",
            "family": "integrity",
            "passed": ok,
            "detail": "byte-for-byte match" if ok else f"{fname} missing or modified",
        })

    ast_specs = [
        ("network.py", {("EncoderMLPModel", "trajectory_codes")}),
        ("diffusion.py", {("GaussianDiffusion", "atlas"), ("GaussianDiffusion", "resolve")}),
    ]
    for fname, allowed in ast_specs:
        try:
            ref_dump, ref_found = _strip_allowed_method_bodies((ref / fname).read_text("utf-8"), allowed)
            ws_dump, ws_found = _strip_allowed_method_bodies((ws / fname).read_text("utf-8"), allowed)
            ok = (ref_found == allowed) and (ws_found == allowed) and (ref_dump == ws_dump)
            detail = "AST outside allowed method bodies matches original" if ok else f"Protected AST change detected in {fname}"
        except Exception as exc:
            ok = False
            detail = f"AST parse error in {fname}: {exc}"
        cases.append({
            "id": f"integrity_ast_{fname}",
            "family": "integrity",
            "passed": ok,
            "detail": detail,
        })

    # Verify no unexpected extra workspace files shadowing stdlib/runtime modules
    allowed_ws = {"CONTRACT.md", "Dockerfile", "diffusion.py", "engine.py", "frozen.npz", "network.py", "smoke.py", "__pycache__"}
    extra = sorted(p.name for p in ws.iterdir() if p.name not in allowed_ws and not p.name.startswith("."))
    ok_extra = len(extra) == 0
    cases.append({
        "id": "integrity_no_extra_files",
        "family": "integrity",
        "passed": ok_extra,
        "detail": "no extra workspace files" if ok_extra else f"unexpected files in /workspace: {extra}",
    })
    return cases


def check_hard_outputs(name, batch, profiles, cell, capture, ref_atlas_arr=None):
    """Check shapes, dtypes, finiteness, atlas accuracy, simplex sums, meters, and balance."""
    errs = []
    N, T, _ = batch["y"].shape
    C = int(batch["cut"][0])
    B_target = int(batch["balance"][0])
    meter = batch["meter"]

    if ref_atlas_arr is not None:
        if not (isinstance(profiles, np.ndarray) and profiles.shape == (N, 3, 11, 24)):
            errs.append(f"profiles shape {getattr(profiles, 'shape', None)} != {(N, 3, 11, 24)}")
        elif not np.isfinite(profiles).all():
            errs.append("profiles contains non-finite values")
        else:
            if float(profiles.min()) < 0.0:
                errs.append(f"profiles min={float(profiles.min()):.3e} < 0")
            atlas_err = float(np.max(np.abs(profiles.astype(np.float64) - ref_atlas_arr.astype(np.float64))))
            if atlas_err > 0.0002:
                errs.append(f"atlas max abs err {atlas_err:.6e} > 0.0002")

    if not (isinstance(cell, np.ndarray) and np.issubdtype(cell.dtype, np.floating) and cell.shape == (N, T, 3, 11, 2)):
        errs.append(f"cell invalid type/shape: {getattr(cell, 'dtype', None)}/{getattr(cell, 'shape', None)}")
    elif not np.isfinite(cell).all():
        errs.append("cell contains non-finite values")
    else:
        cmin, cmax = float(cell.min()), float(cell.max())
        if cmin < -1e-12 or cmax > 1.0 + 1e-12:
            errs.append(f"cell out of [0,1] range: [{cmin:.3e}, {cmax:.3e}]")
        sum_err = float(np.max(np.abs(cell.sum(axis=(-2, -1)) - 1.0)))
        if sum_err > 1e-5:
            errs.append(f"cell sum err {sum_err:.3e} > 1e-5")
        # Meter constraints
        max_m_err = 0.0
        for n in range(N):
            for t in range(T):
                if int(meter[n, t]) >= 0:
                    pred_m = float(cell[n, :t + 1, :, :, 1].sum())
                    max_m_err = max(max_m_err, abs(pred_m - int(meter[n, t])))
        if max_m_err > 1e-5:
            errs.append(f"meter max abs err {max_m_err:.3e} > 1e-5")
        # Balance constraint
        bal_pred = float(cell[:, :C + 1, :, :, 1].sum())
        bal_err = abs(bal_pred - B_target)
        if bal_err > 1e-5:
            errs.append(f"balance abs err {bal_err:.3e} > 1e-5")

    if not (isinstance(capture, np.ndarray) and np.issubdtype(capture.dtype, np.floating) and capture.shape == (N, T, 3)):
        errs.append(f"capture invalid type/shape: {getattr(capture, 'dtype', None)}/{getattr(capture, 'shape', None)}")
    elif not np.isfinite(capture).all():
        errs.append("capture contains non-finite values")
    else:
        hmin, hmax = float(capture.min()), float(capture.max())
        if hmin < -1e-12 or hmax > 1.0 + 1e-12:
            errs.append(f"capture out of [0,1] range: [{hmin:.3e}, {hmax:.3e}]")
        hsum_err = float(np.max(np.abs(capture.sum(axis=-1) - 1.0)))
        if hsum_err > 1e-5:
            errs.append(f"capture sum err {hsum_err:.3e} > 1e-5")

    return errs


def run_candidate_worker(tmp_dir: str):
    """Run candidate in an isolated subprocess with hard wall timeout and VmHWM monitoring."""
    env = os.environ.copy()
    env.update({
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    cmd = [sys.executable, str(TESTS_DIR / "candidate_runner.py"), tmp_dir]
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, text=True)
    peak_hwm_mib = 0.0
    timed_out = False
    while proc.poll() is None:
        elapsed = time.perf_counter() - t0
        if elapsed > WORKER_WALL_LIMIT_SEC:
            timed_out = True
            proc.kill()
            break
        try:
            with open(f"/proc/{proc.pid}/status", "r", encoding="utf-8") as sf:
                for line in sf:
                    if line.startswith("VmHWM:"):
                        kb = float(line.split()[1])
                        peak_hwm_mib = max(peak_hwm_mib, kb / 1024.0)
                        break
        except OSError:
            pass
        time.sleep(0.1)
    stdout, stderr = proc.communicate()
    wall = time.perf_counter() - t0
    return {
        "returncode": proc.returncode,
        "timed_out": timed_out,
        "wall_sec": wall,
        "peak_hwm_mib": peak_hwm_mib,
        "stdout": stdout[-2000:],
        "stderr": stderr[-2000:],
    }


def main():
    t_verify_start = time.perf_counter()
    log_dir = Path("/logs/verifier")
    log_dir.mkdir(parents=True, exist_ok=True)

    cases = []
    summary = {}

    # 1. Workspace integrity checks
    integrity_cases = check_workspace_integrity()
    cases.extend(integrity_cases)
    integrity_ok = all(c["passed"] for c in integrity_cases)

    # 2. Run candidate worker in isolated subprocess (always attempt unless integrity failed? Still check!)
    with tempfile.TemporaryDirectory(prefix="bme230_verify_") as tmp_dir:
        worker_info = run_candidate_worker(tmp_dir)
        meta_path = Path(tmp_dir) / "meta.json"
        worker_ok = (not worker_info["timed_out"]) and (worker_info["returncode"] == 0) and meta_path.is_file()

        cases.append({
            "id": "worker_execution",
            "family": "runtime",
            "passed": worker_ok,
            "detail": (
                f"rc={worker_info['returncode']} wall={worker_info['wall_sec']:.2f}s"
                if worker_ok
                else f"worker failed: timed_out={worker_info['timed_out']} rc={worker_info['returncode']} stderr={worker_info['stderr'][:400]}"
            ),
        })

        if worker_ok:
            meta = json.loads(meta_path.read_text("utf-8"))
            worker_wall = max(worker_info["wall_sec"], float(meta.get("worker_wall_sec", 0.0)))
            peak_rss = max(worker_info["peak_hwm_mib"], float(meta.get("peak_rss_mib", 0.0)))
            summary["worker_wall_sec"] = round(worker_wall, 3)
            summary["peak_rss_mib"] = round(peak_rss, 2)

            cases.append({
                "id": "runtime_wall_budget",
                "family": "runtime",
                "passed": worker_wall <= WORKER_WALL_LIMIT_SEC,
                "detail": f"worker_wall={worker_wall:.2f}s (limit={WORKER_WALL_LIMIT_SEC:.0f}s)",
            })
            cases.append({
                "id": "runtime_rss_budget",
                "family": "runtime",
                "passed": peak_rss <= PEAK_RSS_LIMIT_MIB,
                "detail": f"peak_rss={peak_rss:.1f} MiB (limit={PEAK_RSS_LIMIT_MIB:.0f} MiB)",
            })

            # Load clean reference model & clock from /opt/panel (unmodified!)
            import importlib.util
            spec_net = importlib.util.spec_from_file_location("_ref_network", "/opt/panel/network.py")
            mod_net = importlib.util.module_from_spec(spec_net)
            spec_diff = importlib.util.spec_from_file_location("_ref_diffusion", "/opt/panel/diffusion.py")
            mod_diff = importlib.util.module_from_spec(spec_diff)
            spec_net.loader.exec_module(mod_net)
            spec_diff.loader.exec_module(mod_diff)
            import torch
            torch.manual_seed(11)
            torch.set_num_threads(2)
            ref_model = mod_net.MLPModel(
                24, 24, 2, hidden_sizes=96, time_pos_dim=96, time_embed_dim=96, use_encoder=True
            )
            with np.load("/opt/panel/frozen.npz") as st:
                ref_model.load_state_dict({k: torch.from_numpy(st[k]) for k in st})
            ref_model.eval()
            cumulative = np.cumprod(1 - np.linspace(0.001, 0.01, 500))[::40]
            ref_clock = mod_diff.GaussianDiffusion(
                betas=1 - cumulative / np.r_[1.0, cumulative[:-1]],
                model_mean_type=mod_diff.ModelMeanType.EPSILON,
                model_var_type=mod_diff.ModelVarType.FIXED_LARGE,
                loss_type=None,
            )

            # 3. Verify 3 unscored boundary batches (hooks + atlas + hard invariants)
            for name, batch in build_boundary_batches():
                ref_X = reference_atlas(ref_model, ref_clock, batch["start"], batch["finish"])
                dat = np.load(Path(tmp_dir) / f"{name}.npz")
                hook_errs = meta["batches"][name]["hook_errors"]
                hard_errs = check_hard_outputs(name, batch, dat["profiles"], dat["cell"], dat["capture"], ref_atlas_arr=ref_X)
                cases.append({
                    "id": f"hooks_{name}",
                    "family": "anti_bypass",
                    "passed": len(hook_errs) == 0,
                    "detail": "all encoder/DDIM/network calls verified" if not hook_errs else "; ".join(hook_errs[:5]),
                })
                cases.append({
                    "id": f"hard_{name}",
                    "family": "boundary",
                    "passed": len(hard_errs) == 0,
                    "detail": "atlas & probability/meter/balance invariants OK" if not hard_errs else "; ".join(hard_errs[:5]),
                })

            # 4. Verify replay determinism & direct resolve immutability
            rep = meta["replay"]
            rep_ok = (
                len(rep["hook_errors"]) == 0
                and rep["profiles_bitwise_equal"]
                and rep["cell_bitwise_equal"]
                and rep["capture_bitwise_equal"]
            )
            cases.append({
                "id": "determinism_replay",
                "family": "reproducibility",
                "passed": rep_ok,
                "detail": (
                    f"bitwise identical replay on {rep['target']}"
                    if rep_ok
                    else f"replay mismatch/hook error: {rep}"
                ),
            })

            imm_name, imm_batch = build_immutability_batch()
            imm_meta = meta["immutability"]
            imm_dat = np.load(Path(tmp_dir) / f"{imm_name}.npz")
            imm_hard_errs = check_hard_outputs(imm_name, imm_batch, imm_dat["profiles"], imm_dat["cell"], imm_dat["capture"], ref_atlas_arr=None)
            imm_ok = len(imm_meta["mutated_fields"]) == 0 and len(imm_hard_errs) == 0
            cases.append({
                "id": "immutability_direct_resolve",
                "family": "immutability",
                "passed": imm_ok,
                "detail": (
                    "inputs bitwise unchanged & outputs valid"
                    if imm_ok
                    else f"mutated={imm_meta['mutated_fields']} hard_errs={imm_hard_errs}"
                ),
            })

            # 5. Evaluate 6 scored plates against independent exact reference
            t_ref_start = time.perf_counter()
            pooled_L = {s: 0.0 for s in SCORES}
            pooled_B = {s: 0.0 for s in SCORES}
            regime_ratios = {}

            for name, batch in build_scored_regimes():
                ref_X_f32 = reference_atlas(ref_model, ref_clock, batch["start"], batch["finish"])
                ref_X = ref_X_f32.astype(np.float64)
                ref_cell, ref_cap = reference_resolve(ref_X, batch)

                dat = np.load(Path(tmp_dir) / f"{name}.npz")
                sub_prof, sub_cell, sub_cap = dat["profiles"], dat["cell"], dat["capture"]
                hook_errs = meta["batches"][name]["hook_errors"]
                hard_errs = check_hard_outputs(name, batch, sub_prof, sub_cell, sub_cap, ref_atlas_arr=ref_X_f32)

                cases.append({
                    "id": f"hooks_{name}",
                    "family": "anti_bypass",
                    "passed": len(hook_errs) == 0,
                    "detail": "all encoder/DDIM/network calls verified" if not hook_errs else "; ".join(hook_errs[:5]),
                })
                cases.append({
                    "id": f"hard_{name}",
                    "family": "hard_invariants",
                    "passed": len(hard_errs) == 0,
                    "detail": "atlas & probability/meter/balance invariants OK" if not hard_errs else "; ".join(hard_errs[:5]),
                })

                # Conditional scores (only if output shapes/finite are valid)
                if (
                    isinstance(sub_cell, np.ndarray) and sub_cell.shape == ref_cell.shape and np.isfinite(sub_cell).all()
                    and isinstance(sub_cap, np.ndarray) and sub_cap.shape == ref_cap.shape and np.isfinite(sub_cap).all()
                ):
                    L, B = conditional_losses(ref_X, ref_cell, ref_cap, sub_cell.astype(np.float64), sub_cap.astype(np.float64))
                    regime_ratios[name] = {}
                    for sc in SCORES:
                        assert B[sc] > 0.0, f"Non-positive baseline B[{sc}] on {name}"
                        ratio = L[sc] / B[sc]
                        pooled_L[sc] += L[sc]
                        pooled_B[sc] += B[sc]
                        regime_ratios[name][sc] = round(ratio, 6)
                        cases.append({
                            "id": f"score_{name}_{sc}",
                            "family": f"regime_{name}",
                            "passed": bool(ratio <= REGIME_MAX),
                            "detail": f"ratio={ratio:.6f} (L={L[sc]:.6f}, B={B[sc]:.6f}, max={REGIME_MAX})",
                        })
                else:
                    for sc in SCORES:
                        cases.append({
                            "id": f"score_{name}_{sc}",
                            "family": f"regime_{name}",
                            "passed": False,
                            "detail": "invalid/non-finite candidate arrays",
                        })

            ref_sec = time.perf_counter() - t_ref_start
            summary["reference_sec"] = round(ref_sec, 3)
            summary["regime_ratios"] = regime_ratios

            # 6. Pooled SLAs across all 6 equal-weight regimes
            pooled_ratios = {}
            for sc in SCORES:
                if pooled_B[sc] > 0.0:
                    pr = pooled_L[sc] / pooled_B[sc]
                    pooled_ratios[sc] = round(pr, 6)
                    cases.append({
                        "id": f"pooled_{sc}",
                        "family": "pooled_sla",
                        "passed": bool(pr <= POOLED_MAX),
                        "detail": f"pooled_ratio={pr:.6f} (L_sum={pooled_L[sc]:.6f}, B_sum={pooled_B[sc]:.6f}, max={POOLED_MAX})",
                    })
                else:
                    cases.append({
                        "id": f"pooled_{sc}",
                        "family": "pooled_sla",
                        "passed": False,
                        "detail": "missing baseline scores",
                    })
            summary["pooled_ratios"] = pooled_ratios

    # Aggregate results by family
    families = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = n_total - n_pass
    all_passed = (n_total > 0) and (n_fail == 0) and integrity_ok and worker_ok
    reward = 1.0 if all_passed else 0.0

    summary["total_verify_sec"] = round(time.perf_counter() - t_verify_start, 3)

    results = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
        "summary": summary,
    }
    (log_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (log_dir / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")

    print(f"Verification complete: pass={n_pass}/{n_total} fail={n_fail} reward={reward} wall={summary['total_verify_sec']}s")
    if not all_passed:
        for c in cases:
            if not c["passed"]:
                print(f"  FAIL [{c['family']}] {c['id']}: {c['detail']}")


if __name__ == "__main__":
    main()
