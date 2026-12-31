"""Run wrong controls cleanly inside Docker with strict CPU/thread limits."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

BASE_ENV = "/data/shared/benchmarks/bme-bench/tasks/bme-255-neurips-from-articulated-kinematic/environment"
TESTS_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-255-neurips-from-articulated-kinematic/tests"
CTRL_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-255-neurips-from-articulated-kinematic/b-controls/r2"
OUT_DIR = os.path.join(CTRL_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)


def run_ctrl(name: str, patch_script=None, custom_ws_setup=None):
    tmp = tempfile.mkdtemp(prefix=f"ctrl_{name}_")
    ws = os.path.join(tmp, "ws")
    logs = os.path.join(tmp, "logs")
    tests_cp = os.path.join(tmp, "tests")
    shutil.copytree(BASE_ENV, ws)
    shutil.copytree(TESTS_DIR, tests_cp)
    os.makedirs(logs, exist_ok=True)
    if patch_script:
        subprocess.run(
            ["python3", patch_script, os.path.join(BASE_ENV, "action_utils.py"), os.path.join(ws, "action_utils.py")],
            check=True,
        )
    if custom_ws_setup:
        custom_ws_setup(ws)
    os.chmod(ws, 0o755)
    t0 = time.monotonic()
    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2", "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2", "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{ws}:/workspace",
        "-v", f"{tests_cp}:/tests",
        "-v", f"{logs}:/logs/verifier",
        "bmebench-b-bme-255-neurips-from-articulated-kinematic:verify",
        "bash", "/tests/test.sh",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=540)
        dt = time.monotonic() - t0
        reward = open(os.path.join(logs, "reward.txt")).read().strip()
        data = json.load(open(os.path.join(logs, "results.json")))
        shutil.copy(os.path.join(logs, "results.json"), os.path.join(OUT_DIR, f"{name}.json"))
        counts = data["counts"]
        print(f"=== {name} === rc={res.returncode} time={dt:.1f}s reward={reward} counts={counts}")
        for fam, info in data["families"].items():
            print(f"  {fam}: {info}")
        if res.stdout.strip():
            print("  stdout:", res.stdout.strip().splitlines()[-1])
        if res.stderr.strip():
            print("  stderr:", res.stderr.strip()[-300:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["ctrl1_nop", "ctrl2a", "ctrl2b", "ctrl3"]
    for t in targets:
        if t == "ctrl1_nop":
            run_ctrl("ctrl1_nop", None)
        elif t == "ctrl2a":
            run_ctrl("ctrl2a_operator_shadow", os.path.join(CTRL_DIR, "ctrl2a_operator_shadow.py"))
        elif t == "ctrl2b":
            run_ctrl("ctrl2b_encoder_bypass", os.path.join(CTRL_DIR, "ctrl2b_encoder_bypass.py"))
        elif t == "ctrl3":
            run_ctrl("ctrl3_decoupled_naive", os.path.join(CTRL_DIR, "ctrl3_decoupled_naive.py"))
        elif t == "ctrl4":
            run_ctrl("ctrl4_strong_competent", os.path.join(CTRL_DIR, "ctrl4_strong_competent.py"))
        elif t == "r1_winner":
            r1_dir = "/data/shared/benchmarks/bme-bench/authoring/bme-255-neurips-from-articulated-kinematic/a-controls/r1_winner"
            def setup_r1(ws):
                for fn in os.listdir(r1_dir):
                    if fn.endswith(".py"):
                        shutil.copy(os.path.join(r1_dir, fn), os.path.join(ws, fn))
            run_ctrl("ctrl5_r1_winner", custom_ws_setup=setup_r1)
