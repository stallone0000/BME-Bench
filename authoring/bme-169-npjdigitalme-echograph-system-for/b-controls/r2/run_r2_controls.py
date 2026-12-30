"""Run all Round-2 independent wrong controls in clean isolated Docker containers."""
import json
import os
import subprocess
import sys

TASK_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-169-npjdigitalme-echograph-system-for"
CTRL_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-169-npjdigitalme-echograph-system-for/b-controls"
R2_DIR = os.path.join(CTRL_DIR, "r2")
OUT_DIR = os.path.join(R2_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)

CONTROLS = [
    ("ctrl1_nop", None, None),
    ("ctrl2_standalone_bypass", os.path.join(R2_DIR, "ctrl2_standalone_bypass.py"), os.path.join(R2_DIR, "rewards_exact.py")),
    ("ctrl3_decoupled_marginal", os.path.join(CTRL_DIR, "ctrl3_decoupled_marginal.py"), os.path.join(R2_DIR, "rewards_exact.py")),
    ("ctrl4_round1_archived_strategy", os.path.join(CTRL_DIR, "ctrl6_strong_batch_joint_coord.py"), os.path.join(R2_DIR, "rewards_exact.py")),
    ("ctrl5_r2_strong_competent", os.path.join(R2_DIR, "ctrl5_r2_strong_competent.py"), os.path.join(R2_DIR, "rewards_exact.py")),
]

IMAGE = "bmebench-b-bme-169-npjdigitalme-echograph-system-for:verify"

for name, rel_path, rew_path in CONTROLS:
    res_dir = os.path.join(OUT_DIR, name)
    os.makedirs(res_dir, exist_ok=True)
    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{TASK_DIR}/tests:/tests:ro",
        "-v", f"{res_dir}:/logs/verifier",
    ]
    if rel_path is not None:
        cmd.extend(["-v", f"{rel_path}:/workspace/relation.py:ro"])
    if rew_path is not None:
        cmd.extend(["-v", f"{rew_path}:/workspace/rewards.py:ro"])
    cmd.extend([IMAGE, "bash", "/tests/test.sh"])
    print(f"=== Running {name} ===", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    with open(os.path.join(res_dir, "reward.txt")) as f:
        rew = f.read().strip()
    with open(os.path.join(res_dir, "results.json")) as f:
        data = json.load(f)
    counts = data.get("counts", {})
    pooled = data.get("metrics", {}).get("Pooled", {})
    print(f"  {name}: reward={rew} counts={counts} pooled={pooled}", flush=True)
    failed_cases = [c for c in data.get("cases", []) if not c["pass"]]
    print(f"  failed ({len(failed_cases)}): {[c['name'] for c in failed_cases[:12]]}", flush=True)
