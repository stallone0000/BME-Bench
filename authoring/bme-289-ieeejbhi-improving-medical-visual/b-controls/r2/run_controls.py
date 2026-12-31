#!/usr/bin/env python3
"""Run wrong controls against frozen /tests/ inside the verify Docker image."""

import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

TASK_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-289-ieeejbhi-improving-medical-visual")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
CTRL_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-289-ieeejbhi-improving-medical-visual/b-controls/r2")
OUT_DIR = CTRL_DIR / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
IMAGE = "bmebench-b-bme-289-ieeejbhi-improving-medical-visual:verify"
MARKER = "# === extension ==="


def make_extended(starter_path, ext_path):
    starter = starter_path.read_text(encoding="utf-8")
    idx = starter.index(MARKER)
    prefix = starter[: idx + len(MARKER)] + "\n"
    return prefix + ext_path.read_text(encoding="utf-8")


def run_control(name, files_map):
    tmp = pathlib.Path(tempfile.mkdtemp(prefix=f"ctrl_{name}_"))
    ws = tmp / "workspace"
    logs = tmp / "logs"
    ws.mkdir()
    logs.mkdir()
    try:
        for fname in ("alignment.py", "encoder.py", "smoke.py", "CONTRACT.md"):
            shutil.copy2(ENV_DIR / fname, ws / fname)
        for fname, content in files_map.items():
            (ws / fname).write_text(content, encoding="utf-8")
        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-e", "CUDA_VISIBLE_DEVICES=",
            "-v", f"{ws}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{logs}:/logs",
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=960)
        reward = (logs / "verifier" / "reward.txt").read_text().strip()
        results = json.loads((logs / "verifier" / "results.json").read_text())
        (OUT_DIR / f"{name}.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"[{name}] rc={res.returncode} reward={reward} counts={results['counts']} elapsed={results.get('elapsed_sec')}s")
        if results.get("pooled_metrics"):
            pm = {k: round(v, 4) for k, v in results["pooled_metrics"].items()}
            print(f"    pooled={pm}")
        if results.get("error"):
            print(f"    error={results['error'][:160]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    selected = set(sys.argv[1:]) if len(sys.argv) > 1 else {
        "ctrl1_nop", "ctrl2_bypass", "ctrl3_decoupled", "ctrl4_strong",
        "ctrl4b_strong_cal", "ctrl5_r1_winner", "ctrl6_slotcap",
    }
    if "ctrl1_nop" in selected:
        run_control("ctrl1_nop", {})
    if "ctrl2_bypass" in selected:
        run_control("ctrl2_bypass", {
            "alignment.py": (CTRL_DIR / "ctrl2_bypass_alignment.py").read_text(encoding="utf-8"),
        })
    if "ctrl3_decoupled" in selected:
        run_control("ctrl3_decoupled", {
            "alignment.py": make_extended(ENV_DIR / "alignment.py", CTRL_DIR / "ctrl3_decoupled_alignment.py"),
            "encoder.py": make_extended(ENV_DIR / "encoder.py", CTRL_DIR / "ctrl3_decoupled_encoder.py"),
        })
    if "ctrl4_strong" in selected:
        run_control("ctrl4_strong", {
            "alignment.py": make_extended(ENV_DIR / "alignment.py", CTRL_DIR / "ctrl4_strong_alignment.py"),
            "encoder.py": make_extended(ENV_DIR / "encoder.py", CTRL_DIR / "ctrl4_strong_encoder.py"),
        })
    if "ctrl4b_strong_cal" in selected:
        run_control("ctrl4b_strong_cal", {
            "alignment.py": make_extended(ENV_DIR / "alignment.py", CTRL_DIR / "ctrl4b_strong_cal_alignment.py"),
            "encoder.py": make_extended(ENV_DIR / "encoder.py", CTRL_DIR / "ctrl4_strong_encoder.py"),
        })
    if "ctrl5_r1_winner" in selected:
        r1_dir = CTRL_DIR.parent.parent / "a-controls" / "r1_winner"
        run_control("ctrl5_r1_winner", {
            "alignment.py": (r1_dir / "alignment.py").read_text(encoding="utf-8"),
            "encoder.py": (r1_dir / "encoder.py").read_text(encoding="utf-8"),
            "phantom_fit.py": (r1_dir / "phantom_fit.py").read_text(encoding="utf-8"),
        })
    if "ctrl6_slotcap" in selected:
        run_control("ctrl6_slotcap", {
            "alignment.py": make_extended(ENV_DIR / "alignment.py", CTRL_DIR / "ctrl3_decoupled_alignment.py"),
            "encoder.py": make_extended(ENV_DIR / "encoder.py", CTRL_DIR / "ctrl6_slotcap_encoder.py"),
        })


if __name__ == "__main__":
    main()
