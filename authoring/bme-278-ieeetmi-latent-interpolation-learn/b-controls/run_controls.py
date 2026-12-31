"""Runner for all Role B discrimination wrong controls."""
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

BASE = Path("/data/shared/benchmarks/bme-bench")
TASK_DIR = BASE / "tasks/bme-278-ieeetmi-latent-interpolation-learn"
CTRL_DIR = BASE / "authoring/bme-278-ieeetmi-latent-interpolation-learn/b-controls"
IMAGE = "bmebench-b-bme-278-ieeetmi-latent-interpolation-learn:verify"

CONTROLS = [
    ("ctrl2_bypass", CTRL_DIR / "ctrl2_bypass.py"),
    ("ctrl2b_monkeypatch", CTRL_DIR / "ctrl2b_monkeypatch.py"),
    ("ctrl3_naive", CTRL_DIR / "ctrl3_naive.py"),
    ("ctrl4_strong", CTRL_DIR / "ctrl4_strong.py"),
    ("ctrl5_round0_winner", CTRL_DIR / "ctrl5_round0_winner.py"),
]

for name, script_path in CONTROLS:
    ws = CTRL_DIR / "workspaces" / name
    log_dir = CTRL_DIR / "logs" / name
    if ws.exists():
        shutil.rmtree(ws)
    if log_dir.exists():
        shutil.rmtree(log_dir)
    ws.mkdir(parents=True)
    log_dir.mkdir(parents=True)

    spec = importlib.util.spec_from_file_location(name, script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.apply_control(ws, TASK_DIR / "environment")

    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{ws}:/workspace",
        "-v", f"{TASK_DIR / 'tests'}:/tests:ro",
        "-v", f"{log_dir}:/logs/verifier",
        IMAGE,
        "bash", "/tests/test.sh",
    ]
    print(f"=== Running {name} ===", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(proc.stdout.strip(), flush=True)
    if proc.stderr.strip():
        print("STDERR:", proc.stderr.strip()[-400:], flush=True)
    res = json.loads((log_dir / "results.json").read_text())
    rew = (log_dir / "reward.txt").read_text().strip()
    print(f"  reward={rew} counts={res['counts']}")
    if "summary" in res and res["summary"].get("pooled"):
        p = res["summary"]["pooled"]
        caps = res["summary"]["pooled_caps"]
        print("  pooled vs caps:", {k: f"{p[k]:.4f}/{caps[k]}" for k in caps})
    fail_fams = {k: v["fail"] for k, v in res["families"].items() if v["fail"] > 0}
    print("  failing families:", fail_fams, flush=True)
