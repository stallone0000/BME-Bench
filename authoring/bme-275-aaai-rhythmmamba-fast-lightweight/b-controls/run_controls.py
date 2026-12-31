"""Run all 4 wrong controls inside the isolated verify Docker image."""
import importlib.util
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-275-aaai-rhythmmamba-fast-lightweight")
CTRL_DIR = Path(__file__).resolve().parent
IMAGE = "bmebench-b-bme-275-aaai-rhythmmamba-fast-lightweight:verify"

CONTROLS = [
    ("ctrl1_nop", None),
    ("ctrl2_bypass", CTRL_DIR / "ctrl2_bypass.py"),
    ("ctrl3_naive", CTRL_DIR / "ctrl3_naive.py"),
    ("ctrl4_strong_baseline", CTRL_DIR / "ctrl4_strong_baseline.py"),
    ("ctrl5_ultra_competent", CTRL_DIR / "ctrl5_ultra_competent.py"),
]


def run_one(name: str, mod_path: Path | None) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix=f"bctrl_{name}_"))
    ws = tmp / "ws"
    logs = tmp / "logs"
    shutil.copytree(TASK_DIR / "environment", ws)
    logs.mkdir()
    try:
        if mod_path is not None:
            spec = importlib.util.spec_from_file_location(name, mod_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.install(ws, TASK_DIR / "environment")
        # Also test smoke.py for info
        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{ws}:/workspace",
            "-v", f"{TASK_DIR / 'tests'}:/tests:ro",
            "-v", f"{logs}:/logs/verifier",
            IMAGE,
            "bash", "-c", "(cd /workspace && python3 smoke.py >/tmp/smoke.out 2>&1; echo $? > /logs/verifier/smoke_rc.txt); bash /tests/test.sh",
        ]
        subprocess.run(cmd, check=True, timeout=240)
        reward = float((logs / "reward.txt").read_text().strip())
        smoke_rc = int((logs / "smoke_rc.txt").read_text().strip())
        res = json.loads((logs / "results.json").read_text())
        return {"name": name, "smoke_rc": smoke_rc, "reward": reward, "results": res}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    out = {}
    for name, path in CONTROLS:
        r = run_one(name, path)
        out[name] = r
        c = r["results"]["counts"]
        p = r["results"].get("pooled", {})
        print(f"[{name}] smoke_rc={r['smoke_rc']} reward={r['reward']} counts={c} elapsed={r['results'].get('elapsed_sec')}s pooled={p}")
    (CTRL_DIR / "control_results.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
