"""Independent Round 1 discrimination controls runner for Role B."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

TASK_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-157-jamia-real-world-federated-learnin")
AUTH_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-157-jamia-real-world-federated-learnin")
OUT_DIR = AUTH_DIR / "b-controls" / "r1_results"
IMAGE = "bmebench-b-bme-157-jamia-real-world-federated-learnin:verify"

# Patch fixing the 1e-12 tie rule in dice_evaluation.py for our strong/decoupled controls
FIX_RANKING_PY = r"""
import pathlib
p = pathlib.Path("/workspace/fedrad/nnunet_pipeline/dice_evaluation.py")
txt = p.read_text()
old = '''    for sname in sorted(site_method_metrics.keys()):
        mdict = site_method_metrics[sname]
        for metric in metrics:
            vals = np.array([float(mdict[m][metric]) for m in methods], dtype=np.float64)
            ranks = rankdata(-vals if higher_is_better.get(metric, True) else vals, method="average")
            for m, rk in zip(methods, ranks):
                rank_sums[m] += float(rk)
            n_pairs += 1'''
new = '''    for sname in sorted(site_method_metrics.keys()):
        mdict = site_method_metrics[sname]
        for metric in metrics:
            rev = higher_is_better.get(metric, True)
            items = sorted(((m, float(mdict[m][metric])) for m in methods), key=lambda kv: kv[1], reverse=rev)
            i = 0
            while i < len(items):
                j = i + 1
                while j < len(items) and abs(items[j][1] - items[i][1]) <= 1e-12:
                    j += 1
                rk = 0.5 * ((i + 1) + j)
                for k in range(i, j):
                    rank_sums[items[k][0]] += rk
                i = j
            n_pairs += 1'''
assert old in txt, "ranking snippet not found"
p.write_text(txt.replace(old, new, 1))
"""

# Control 2: standalone_bypass (pools training data centrally, skips nnUNetFederatedTraining!)
BYPASS_SETUP = r"""
bash /sol/solve.sh >/dev/null
python3 - <<'PY'
""" + FIX_RANKING_PY + r"""
import pathlib
p = pathlib.Path("/workspace/fedrad/runtime/experiment_runner.py")
txt = p.read_text()
old = '''    fl_ckpt, global_fp, wf_meta = run_federated_workflow(
        workflow_dir=out_root / "fl_workflow",
        backend=backend,
        conf_data=conf_data,
    )'''
new = '''    # Centralized bypass: pool all participating cases directly without running FL rounds!
    pooled_cases = [c for s in participating_sites for c in clean_train_cases[s]]
    fg = np.concatenate([c["hu"][c["obs"] > 0] for c in pooled_cases]).astype(np.float64)
    p005, med, p995 = np.percentile(fg, [0.5, 50.0, 99.5])
    sp_arr = np.asarray([c["spacing"] for c in pooled_cases], dtype=np.float64)
    global_fp = {
        "spacings": [list(c["spacing"]) for c in pooled_cases],
        "shapes_after_crop": [list(c["hu"].shape) for c in pooled_cases],
        "target_spacing": [float(np.median(sp_arr[:, ax])) for ax in range(3)],
        "foreground_intensity_properties_per_channel": {
            "0": {
                "mean": float(np.mean(fg)), "sd": float(np.std(fg)),
                "mn": float(np.min(fg)), "mx": float(np.max(fg)),
                "percentile_00_5": float(p005), "median": float(med), "percentile_99_5": float(p995),
            }
        },
    }
    fl_ckpt = train_local_model(pooled_cases, global_fp, site_name="central", total_epochs=14, seed=seed)
    ckpt_out = out_root / "fl_workflow" / "nnunet-training" / "checkpoint_final.pth"
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(fl_ckpt, str(ckpt_out))
    wf_meta = {"recovery_used": False, "recovery_attempts": 0}'''
assert old in txt, "run_federated_workflow snippet not found"
p.write_text(txt.replace(old, new, 1))
PY
"""

# Control 3: decoupled_static (full static FL + frame-by-frame CT-only rigid translation, no state/pairs coupling!)
DECOUPLED_SETUP = r"""
bash /sol/solve.sh >/dev/null
python3 - <<'PY'
""" + FIX_RANKING_PY + r"""
PY
cat > /workspace/fedrad/runtime/respiratory.py <<'PY'
import numpy as np
from scipy.ndimage import map_coordinates

def track_phase(reference, mask, spacing, measured, pairs, state):
    # Decoupled frame-by-frame rigid translation using ONLY CT planes (ignores pairs & temporal state!)
    sp = np.asarray(spacing, dtype=np.float64)
    seen = np.argwhere(np.isfinite(measured))
    t_mm = np.zeros(3, dtype=np.float64)
    if len(seen) >= 20:
        samples = measured[tuple(seen.T)].astype(np.float64)
        centre = (np.array(reference.shape) - 1) * 0.5
        pts = (seen - centre) * sp
        shade = np.column_stack((np.ones(len(seen)), pts / 12.0))
        I = np.eye(3)
        for it in range(5):
            q = (seen + t_mm / sp).T
            y = map_coordinates(reference, q, order=1, mode="nearest", output=float)
            P = np.column_stack([y, shade])
            fit = np.linalg.solve(P.T @ P + np.diag([1e5, 1.0, 5.0, 5.0, 5.0]), P.T @ (samples - y))
            gain = 1.0 + fit[0]
            res = samples - y - P @ fit
            h = 0.08
            grad = np.stack([
                (map_coordinates(reference, q + d[:, None] * h, order=1, mode="nearest", output=float)
                 - map_coordinates(reference, q - d[:, None] * h, order=1, mode="nearest", output=float))
                for d in I
            ], axis=1) * gain / (2.0 * h * sp)
            step = np.linalg.solve(grad.T @ grad + 1e3 * I, grad.T @ res)
            t_mm = np.clip(t_mm + step, -7.5, 7.5)
    pull = np.broadcast_to(t_mm[:, None, None, None], (3, *reference.shape)).astype(np.float32).copy()
    return pull, b""
PY
"""

# Control 4: strong_competent_baseline (full bug-free FL + strong 12-DOF IRLS affine + joint photometric tracker!)
STRONG_SETUP = r"""
bash /sol/solve.sh >/dev/null
python3 - <<'PY'
""" + FIX_RANKING_PY + r"""
PY
cat > /workspace/fedrad/runtime/respiratory.py <<'PY'
# Strong competent classical baseline: joint robust IRLS 12-DOF 3D affine + photometric shading tracker with state.
import numpy as np
from scipy.ndimage import map_coordinates

def _affine_basis(pts_mm):
    z, y, x = pts_mm.T / 12.0
    return np.stack((np.ones_like(z), z, y, x), axis=1)

def track_phase(reference, mask, spacing, measured, pairs, state):
    sp = np.asarray(spacing, dtype=np.float64)
    centre = (np.array(reference.shape, dtype=np.float64) - 1.0) * 0.5
    src = pairs[:, :3].astype(np.float64)
    dst = pairs[:, 3:].astype(np.float64)
    A = _affine_basis(src)
    prior = np.frombuffer(state, "<f8").reshape(4, 3) if state else np.zeros((4, 3), dtype=np.float64)
    rhs = dst + _affine_basis(dst) @ prior - src
    reg = np.diag([0.02, 0.35, 0.35, 0.35])

    # IRLS robust affine fit on noisy correspondences (suppressing <=25% gross mismatches)
    w = np.ones(len(A), dtype=np.float64)
    beta = prior.copy()
    for it in range(7):
        L = A.T * w
        beta = np.linalg.solve(L @ A + reg, L @ rhs)
        err2 = np.sum((A @ beta - rhs) ** 2, axis=1)
        w = 1.0 / (1.0 + err2 / (0.50 if it == 0 else 0.25))

    # Joint Gauss-Newton photometric alignment with exposure gain, offset, and linear 3D shading ramp
    seen = np.argwhere(np.isfinite(measured))
    if len(seen) > 0:
        samples = measured[tuple(seen.T)].astype(np.float64)
        pts = (seen - centre) * sp
        B = _affine_basis(pts)
        shade = np.column_stack((np.ones(len(B)), pts / 12.0))
        filt = np.ones(len(B), dtype=np.float64)
        photo_prior = np.diag([400.0 ** 2, 0.5, 3.0, 3.0, 3.0])
        I = np.eye(3)
        for it in range(7):
            q = (seen + (B @ beta) / sp).T
            y = map_coordinates(reference, q, order=1, mode="nearest", output=float)
            P = np.column_stack([y, shade])
            fit = np.linalg.solve((P.T * filt) @ P + photo_prior, P.T @ (filt * (samples - y)))
            gain = 1.0 + fit[0]
            res = samples - y - P @ fit
            scale = 150.0 if it < 2 else 95.0
            filt = 1.0 / (1.0 + (res / scale) ** 2)
            h = 0.10 if it < 2 else 0.025
            grad = np.stack([
                (map_coordinates(reference, q + d[:, None] * h, order=1, mode="nearest", output=float)
                 - map_coordinates(reference, q - d[:, None] * h, order=1, mode="nearest", output=float))
                for d in I
            ], axis=1) * gain / (2.0 * h * sp)
            J = (B[:, :, None] * grad[:, None, :]).reshape(len(B), -1)
            Jw = J.T * (filt * (0.25 / 44.0) ** 2)
            w = 1.0 / (1.0 + np.sum((A @ beta - rhs) ** 2, axis=1) / 0.25)
            L = A.T * w
            H = Jw @ J + np.kron(L @ A + reg, I)
            step = Jw @ res + (L @ (rhs - A @ beta) - reg @ beta).ravel()
            beta = beta + np.linalg.solve(H, step).reshape(4, 3)

    grid = np.indices(reference.shape).reshape(3, -1).T
    pull = (_affine_basis((grid - centre) * sp) @ beta).T.reshape(3, *reference.shape)
    deriv = np.stack([np.gradient(v, *sp) for v in pull])
    while np.abs(pull).max() > 8.0 or np.linalg.det(np.moveaxis(deriv, (0, 1), (-2, -1)) + np.eye(3)).min() <= 0.05:
        pull *= 0.9
        deriv *= 0.9
        beta *= 0.9
    return pull.astype(np.float32), beta.astype("<f8").tobytes()
PY
"""

# Control 5: r0_winner (archived Round 0 winning strategy!)
R0_WINNER_SETUP = r"""
bash /r0/apply.sh >/dev/null
"""

# Sanity check: oracle_with_ranking_fix (proves ONLY the 1e-12 ranking bug prevents oracle=1.0!)
ORACLE_FIXED_RANK_SETUP = r"""
bash /sol/solve.sh >/dev/null
python3 - <<'PY'
""" + FIX_RANKING_PY + r"""
PY
"""


def run_control(name: str, setup_cmd: str) -> dict:
    log_dir = OUT_DIR / name
    log_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{TASK_DIR / 'tests'}:/tests:ro",
        "-v", f"{TASK_DIR / 'solution'}:/sol:ro",
        "-v", f"{AUTH_DIR / 'a-controls' / 'r0_winner'}:/r0:ro",
        "-v", f"{log_dir}:/logs/verifier",
        IMAGE,
        "bash", "-c", f"set -e\n{setup_cmd}\nbash /tests/test.sh",
    ]
    print(f"\n>>> Running control: {name}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    (log_dir / "stdout.log").write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr)
    res_path = log_dir / "results.json"
    rew_path = log_dir / "reward.txt"
    reward = float(rew_path.read_text().strip()) if rew_path.exists() else -1.0
    res = json.loads(res_path.read_text()) if res_path.exists() else {}
    print(f"<<< Control {name}: rc={proc.returncode}, reward={reward}, counts={res.get('counts')}", flush=True)
    return {"name": name, "reward": reward, "counts": res.get("counts"), "sla_summary": res.get("diagnostics", {}).get("sla_summary")}


def main() -> int:
    selected = sys.argv[1:] if len(sys.argv) > 1 else [
        "standalone_bypass",
        "decoupled_static",
        "strong_competent_baseline",
        "r0_winner",
        "oracle_with_ranking_fix",
    ]
    controls = {
        "standalone_bypass": BYPASS_SETUP,
        "decoupled_static": DECOUPLED_SETUP,
        "strong_competent_baseline": STRONG_SETUP,
        "r0_winner": R0_WINNER_SETUP,
        "oracle_with_ranking_fix": ORACLE_FIXED_RANK_SETUP,
    }
    summary = {}
    for name in selected:
        summary[name] = run_control(name, controls[name])
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== ALL CONTROLS SUMMARY ===")
    print(json.dumps({k: {"reward": v["reward"], "counts": v["counts"]} for k, v in summary.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
