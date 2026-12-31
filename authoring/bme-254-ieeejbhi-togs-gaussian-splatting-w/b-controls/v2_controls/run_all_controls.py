"""Run 7 independent wrong controls against the frozen /tests/test.sh verifier inside Docker."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-254-ieeejbhi-togs-gaussian-splatting-w")
TESTS_DIR = TASK_DIR / "tests"
SOL_DIR = TASK_DIR / "solution"
CTRL_DIR = Path(__file__).resolve().parent
OUT_DIR = CTRL_DIR / "out"
IMAGE = "bmebench-b-bme-254-ieeejbhi-togs-gaussian-splatting-w:verify"


def make_wrapper_install_cmd(mode: str) -> str:
    """Return bash snippet that modifies /workspace for the given control mode."""
    if mode == "ctrl1_nop":
        return "true"

    if mode == "ctrl2_standalone_bypass":
        return r"""
python3 - <<'PY'
from pathlib import Path
gr = Path("/workspace/gaussian_renderer/__init__.py").read_text()
gr = gr.replace("raise NotImplementedError", "print('bypass-stdout')\n    return {'bypass': True}")
gr = gr.replace("return opacity[:, 0]", "return opacity[:, 0] + 1e-3")
Path("/workspace/gaussian_renderer/__init__.py").write_text(gr)

gm = Path("/workspace/scene/gaussian_model.py").read_text()
gm = gm.replace(
    "raise NotImplementedError",
    "N, K = self.get_time_opacity.shape; B = int(self.scan['branch'].max()) + 1; F = self.scan['image'].shape[0]\n"
    "        return np.full((N, K), 0.1, np.float64), np.ones((B,), np.float64), np.zeros((F, 2), np.float64)"
)
Path("/workspace/scene/gaussian_model.py").write_text(gm)
PY
"""

    if mode in (
        "ctrl3_decoupled_no_channel_no_flex",
        "ctrl4_archived_r1_winner_no_flex_single_bank",
        "ctrl5_strong_competent_no_flex_two_bank_switches",
        "ctrl6_strong_competent_flex_static_ab",
    ):
        cfg_map = {
            "ctrl3_decoupled_no_channel_no_flex": "use_flex=False, ab_mode='none', maxiter_stage1=35, maxiter_stage2=90",
            "ctrl4_archived_r1_winner_no_flex_single_bank": "use_flex=False, ab_mode='per_frame_single_bank_unidir', maxiter_stage1=35, maxiter_stage2=95",
            "ctrl5_strong_competent_no_flex_two_bank_switches": "use_flex=False, ab_mode='per_frame_two_bank', maxiter_stage1=35, maxiter_stage2=95",
            "ctrl6_strong_competent_flex_static_ab": "use_flex=True, ab_mode='const_two_bank', maxiter_stage1=40, maxiter_stage2=110",
        }
        kw = cfg_map[mode]
        return f"""
cp /ctrl/solver_core.cpp /workspace/ctrl_solver_core.cpp
cp /ctrl/solver_driver.py /workspace/ctrl_solver_driver.py
python3 - <<'PY'
from pathlib import Path
# Make ctrl_solver_driver point to local /workspace/ctrl_solver_core.cpp
sd = Path("/workspace/ctrl_solver_driver.py").read_text()
sd = sd.replace('Path(__file__).resolve().parent / "solver_core.cpp"', 'Path("/workspace/ctrl_solver_core.cpp")')
Path("/workspace/ctrl_solver_driver.py").write_text(sd)

gr = Path("/workspace/gaussian_renderer/__init__.py").read_text()
gr = gr.replace(
    "raise NotImplementedError",
    "import ctrl_solver_driver; ctrl_solver_driver._get_lib(); return (uv.copy(), axial.copy(), radial.copy())"
)
Path("/workspace/gaussian_renderer/__init__.py").write_text(gr)

gm = Path("/workspace/scene/gaussian_model.py").read_text()
gm = gm.replace(
    "raise NotImplementedError",
    "import ctrl_solver_driver; uv, ax, rad = state; return ctrl_solver_driver.solve_study(self.scan, uv, ax, rad, {kw})"
)
Path("/workspace/scene/gaussian_model.py").write_text(gm)
PY
"""

    if mode == "ctrl7_ultra_oracle_ablation_static_ab":
        # Exact oracle architecture with per-frame flex (g,h) + branchwise variable projection passage(),
        # but constraining response (a, b) to be frame-constant (no abrupt detector mode switches).
        return r"""
bash /sol/solve.sh
python3 - <<'PY'
from pathlib import Path
gm_p = Path("/workspace/scene/gaussian_model.py")
s = gm_p.read_text()
# Replace c (F, 4) with frame-averaged response broadcast across all frames in forward & adjoint
old = """            resp = c
            dc = np.zeros_like(resp)"""
new = """            c_mean = np.mean(c, axis=0, keepdims=True)
            resp = np.ascontiguousarray(np.broadcast_to(c_mean, c.shape).copy())
            dc = np.zeros_like(resp)"""
assert old in s
s = s.replace(old, new, 1)
old2 = """            val += regularize(c-.225,dc,.055)"""
new2 = """            dc[:] = np.mean(dc, axis=0, keepdims=True)
            val += regularize(c-.225,dc,.055)"""
assert old2 in s
s = s.replace(old2, new2, 1)
gm_p.write_text(s)
PY
"""
    raise ValueError(mode)


def run_control(mode: str) -> dict:
    out_sub = OUT_DIR / mode
    out_sub.mkdir(parents=True, exist_ok=True)
    setup_cmd = make_wrapper_install_cmd(mode)
    full_cmd = f"set -e\n{setup_cmd}\nbash /tests/test.sh\n"

    proc = subprocess.run(
        [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-e", "OMP_WAIT_POLICY=PASSIVE",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{CTRL_DIR}:/ctrl:ro",
            "-v", f"{SOL_DIR}:/sol:ro",
            "-v", f"{out_sub}:/logs/verifier",
            IMAGE,
            "bash", "-c", full_cmd,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=620,
    )
    res_path = out_sub / "results.json"
    rew_path = out_sub / "reward.txt"
    reward = float(rew_path.read_text().strip()) if rew_path.exists() else -1.0
    results = json.loads(res_path.read_text()) if res_path.exists() else {}
    print(f"[{mode}] exit={proc.returncode} reward={reward} stdout={proc.stdout.strip()}", flush=True)
    if proc.returncode != 0:
        print(f"  stderr: {proc.stderr[-500:]}", flush=True)
    return {"mode": mode, "reward": reward, "results": results}


def main() -> int:
    modes = sys.argv[1:] if len(sys.argv) > 1 else [
        "ctrl1_nop",
        "ctrl2_standalone_bypass",
        "ctrl3_decoupled_no_channel_no_flex",
        "ctrl4_archived_r1_winner_no_flex_single_bank",
        "ctrl5_strong_competent_no_flex_two_bank_switches",
        "ctrl6_strong_competent_flex_static_ab",
        "ctrl7_ultra_oracle_ablation_static_ab",
    ]
    summary = []
    for m in modes:
        r = run_control(m)
        res = r["results"]
        s = res.get("summary", {})
        c = res.get("counts", {})
        fams = {k: v["passed"] for k, v in res.get("families", {}).items()}
        summary.append({
            "mode": m,
            "reward": r["reward"],
            "counts": c,
            "completed_studies": s.get("completed_studies"),
            "early_rejected": s.get("early_rejected"),
            "early_reject_metric": s.get("early_reject_metric"),
            "elapsed_sec": s.get("elapsed_sec"),
            "failed_families": [k for k, ok in fams.items() if not ok],
            "pooled": res.get("metrics", {}).get("Pooled", {}),
        })
    (OUT_DIR / "controls_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== CONTROLS SUMMARY ===")
    for item in summary:
        print(
            f"  {item['mode']:48s} reward={item['reward']} pass={item['counts'].get('pass')}/{item['counts'].get('total')} "
            f"studies={item['completed_studies']}/192 early={item['early_rejected']}({item['early_reject_metric']}) "
            f"t={item['elapsed_sec']}s failed_fams={len(item['failed_families'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
