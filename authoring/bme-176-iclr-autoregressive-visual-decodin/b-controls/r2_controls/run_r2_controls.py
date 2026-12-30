#!/usr/bin/env python3
"""Run all Round-2 independent wrong controls against the frozen hidden verifier in Docker."""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-176-iclr-autoregressive-visual-decodin")
CTRL_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-176-iclr-autoregressive-visual-decodin/b-controls/r2_controls")
OUT_DIR = CTRL_DIR / "out"
IMAGE_TAG = "bmebench-b-bme-176-iclr-autoregressive-visual-decodin:verify"


def make_inverse_wrapper(fn_name: str) -> str:
    return (
        "import sys\n"
        "sys.path.insert(0, '/ctrl')\n"
        f"from controls_lib import {fn_name} as infer\n"
    )


def make_var_eeg_with_ext(ext_path: Path) -> bytes:
    base = (TASK_DIR / "environment/models/var_eeg.py").read_bytes()
    marker = b"    # Extension point. Keep this line and all preceding lines unchanged.\n"
    prefix = base[:base.index(marker) + len(marker)]
    return prefix + ext_path.read_bytes()


def run_control(name: str, inverse_src: str, render_ext_path: Path):
    log_dir = OUT_DIR / name
    if log_dir.exists():
        shutil.rmtree(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"bme176_ctrl_{name}_") as td:
        td_path = Path(td)
        inv_path = td_path / "inverse.py"
        inv_path.write_text(inverse_src, encoding="utf-8")
        ve_path = td_path / "var_eeg.py"
        ve_path.write_bytes(make_var_eeg_with_ext(render_ext_path))

        cmd = [
            "docker", "run", "--rm", "--cpus=2", "-m", "4g",
            "-e", "OPENBLAS_NUM_THREADS=1",
            "-e", "OMP_NUM_THREADS=1",
            "-e", "MKL_NUM_THREADS=1",
            "-e", "TORCH_NUM_THREADS=1",
            "-v", f"{TASK_DIR / 'tests'}:/tests:ro",
            "-v", f"{CTRL_DIR}:/ctrl:ro",
            "-v", f"{inv_path}:/workspace/inverse.py:ro",
            "-v", f"{ve_path}:/workspace/models/var_eeg.py:ro",
            "-v", f"{log_dir}:/logs/verifier",
            IMAGE_TAG,
            "bash", "/tests/test.sh",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=420)
        (log_dir / "stdout.txt").write_text(res.stdout, encoding="utf-8")
        (log_dir / "stderr.txt").write_text(res.stderr, encoding="utf-8")

    results = json.loads((log_dir / "results.json").read_text(encoding="utf-8"))
    reward = float((log_dir / "reward.txt").read_text(encoding="utf-8").strip())
    c = results["counts"]
    fams_failed = [k for k, v in results["families"].items() if v["fail"] > 0]
    print(
        f"[{name:30s}] reward={reward:.1f} pass={c['pass']}/{c['total']} fail={c['fail']} "
        f"elapsed={results.get('elapsed_sec', 0):.1f}s failed_families={len(fams_failed)} ({', '.join(fams_failed[:4])})",
        flush=True,
    )
    if "pooled" in results.get("metrics", {}):
        pm = results["metrics"]["pooled"]
        print(
            "   pooled: "
            + " ".join(f"{k[:6]}={pm[k]:.3f}" for k in [
                "initial_coordinates", "final_coordinates", "root_brier",
                "event_log_loss", "contrast", "localized_contrast",
            ]),
            flush=True,
        )
    return {"name": name, "reward": reward, "counts": c, "failed_families": fams_failed, "metrics": results.get("metrics", {})}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Build verification Docker image from environment/Dockerfile
    print(f"Building {IMAGE_TAG}...", flush=True)
    subprocess.run(
        ["docker", "build", "-t", IMAGE_TAG, str(TASK_DIR / "environment")],
        check=True,
    )

    valid_ext = CTRL_DIR / "valid_render_ext.py"
    bypass_ext = CTRL_DIR / "bypass_render_ext.py"

    # For ctrl2_standalone_bypass, use oracle's inverse.py (to prove render bypass alone causes 0.0!)
    oracle_inv = (TASK_DIR / "solution/inverse.py").read_text(encoding="utf-8")

    controls = [
        ("ctrl2_standalone_bypass", oracle_inv, bypass_ext),
        ("ctrl3_decoupled_naive", make_inverse_wrapper("infer_decoupled_naive"), valid_ext),
        ("ctrl4_round1_winning_strategy", make_inverse_wrapper("infer_round1_winning_strategy"), valid_ext),
        ("ctrl5_strong_no_pickup_z", make_inverse_wrapper("infer_strong_no_pickup_z"), valid_ext),
        ("ctrl6_strong_unimodal_vi", make_inverse_wrapper("infer_strong_unimodal_vi"), valid_ext),
        ("ctrl7_strong_2step_no_foil", make_inverse_wrapper("infer_strong_2step_no_foil"), valid_ext),
    ]

    summary = []
    for name, inv_src, ext_p in controls:
        summary.append(run_control(name, inv_src, ext_p))

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    all_zero = all(s["reward"] == 0.0 for s in summary)
    print(f"\nALL CONTROLS FAILED (reward==0.0): {all_zero} ({sum(s['reward']==0.0 for s in summary)}/{len(summary)})", flush=True)


if __name__ == "__main__":
    main()
