"""Run all 7 independent Role B wrong controls against the frozen hidden verifier."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import run_controls as rc

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-287-neurips-deft-disentanglement-enhan")
TESTS_DIR = TASK_DIR / "tests"
BCTRL_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-287-neurips-deft-disentanglement-enhan/b-controls")
OUT_DIR = BCTRL_DIR / "controls_r2"
DOCKER_IMAGE = "bmebench-b-bme-287-neurips-deft-disentanglement-enhan:verify"

# Control 7: Stateful cross-cohort leaking candidate (modifies output slightly based on prior call count)
CTRL_STATEFUL = rc.PREFIX_TEXT + """    _call_counter = 0

    @staticmethod
    def prepare(eeg, maps, calibration):
        GaussianBranchDisentangler._call_counter += 1
        b, w = eeg.shape[:2]
        bias = 0.01 * GaussianBranchDisentangler._call_counter
        grid = torch.full((b, 1, w, 6), bias, dtype=torch.float32)
        prior = torch.full((b, 6), bias, dtype=torch.float32)
        logp = torch.zeros(b, w, 6, dtype=torch.float32)
        return grid, prior, logp
"""


def run_one(name: str, model_code: str | None) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_dir = OUT_DIR / f"logs_{name}"
    log_dir.mkdir(parents=True, exist_ok=True)
    for f in log_dir.glob("*"):
        f.unlink()

    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{log_dir}:/logs/verifier:rw",
    ]
    if model_code is not None:
        mpath = OUT_DIR / f"model_{name}.py"
        mpath.write_text(model_code, encoding="utf-8")
        cmd.extend(["-v", f"{mpath}:/workspace/model.py:ro"])
    cmd.extend([DOCKER_IMAGE, "bash", "/tests/test.sh"])

    subprocess.run(cmd, capture_output=True, text=True, check=False)
    results = json.loads((log_dir / "results.json").read_text(encoding="utf-8"))
    reward = float((log_dir / "reward.txt").read_text(encoding="utf-8").strip())
    print(
        f"[{name}] reward={reward:.1f} pass={results['counts']['pass']}/{results['counts']['total']} "
        f"time={results.get('runtime', {}).get('total_prepare_sec', 0)}s",
        flush=True,
    )
    if results.get("metrics"):
        for k, v in results["metrics"].items():
            print(
                f"   {k:15s}: mean={v['mean']:.5f} (ceil {v['mean_ceiling']:.5f}, hr={v['mean_headroom_pct']:+.1f}%) | "
                f"max={v['max']:.5f} ({v['max_cohort']}, ceil {v['single_ceiling']:.5f}, hr={v['single_headroom_pct']:+.1f}%)",
                flush=True,
            )
    else:
        failed = [c for c in results["cases"] if not c["passed"]]
        for c in failed[:4]:
            print(f"   FAIL {c['name']}: {c['detail']}", flush=True)
    return {"name": name, "reward": reward, "results": results}


def main() -> None:
    controls = [
        ("1_nop", None),
        ("2_standalone_bypass", rc.CTRL_BYPASS),
        ("3_decoupled_cortical_only", rc.CTRL_DECOUPLED),
        ("4_strong_competent_static_gain", rc.CTRL_STRONG_COMPETENT),
        ("5_drift_no_debias_const_logp", rc.CTRL_NO_DEBIAS_CONST_LOGP),
        ("6_strong_als_drifting_gain", rc.CTRL_STRONG_ALS_DRIFT),
        ("7_stateful_cross_cohort_leak", CTRL_STATEFUL),
    ]
    summary = []
    for name, code in controls:
        summary.append(run_one(name, code))
    (OUT_DIR / "controls_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
