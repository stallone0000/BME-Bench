"""Run all independent wrong controls against the frozen hidden verifier in Docker."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BASE = Path("/data/shared/benchmarks/bme-bench")
TASK = BASE / "tasks/bme-197-npjdigitalme-actitect-a-generaliza"
ENV_DIR = TASK / "environment"
TESTS_DIR = TASK / "tests"
CTRL_DIR = Path(__file__).resolve().parent
OUT_DIR = CTRL_DIR / "results"
IMAGE = "bmebench-b-bme-197-npjdigitalme-actitect-a-generaliza:verify"

sys.path.insert(0, str(CTRL_DIR))
import ctrl2_bypass
import ctrl3_decoupled
import ctrl4_strong_baseline
import ctrl5_strong_gravity_baseline
import ctrl6_full_gravity_classical


def run_control(name: str, applier) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"bctrl_{name}_") as tmp:
        tmp_p = Path(tmp)
        ws = tmp_p / "workspace"
        logs = tmp_p / "logs"
        logs.mkdir()
        shutil.copytree(ENV_DIR, ws)
        if applier is not None:
            applier(ws)

        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{ws}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{logs}:/logs/verifier",
            IMAGE,
            "/tests/test.sh",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=420)
        reward = (logs / "reward.txt").read_text().strip() if (logs / "reward.txt").exists() else "MISSING"
        results = json.loads((logs / "results.json").read_text()) if (logs / "results.json").exists() else {}
        (OUT_DIR / f"{name}.json").write_text(json.dumps({"reward": reward, "results": results, "rc": res.returncode}, indent=2))
        print(f"=== Control: {name} | reward={reward} | counts={results.get('counts')} | wall={results.get('summary', {}).get('wall_sec')}s ===")
        if results.get("pooled"):
            print("  pooled:", {k: round(v, 3) for k, v in results["pooled"].items()})
        print("  families:", results.get("families"))
        return {"reward": reward, "results": results}


def main() -> int:
    targets = sys.argv[1:] or ["ctrl1_nop", "ctrl2_bypass", "ctrl3_decoupled", "ctrl4_strong_baseline", "ctrl5_strong_gravity", "ctrl6_full_gravity_classical"]
    mapping = {
        "ctrl1_nop": None,
        "ctrl2_bypass": ctrl2_bypass.apply,
        "ctrl3_decoupled": ctrl3_decoupled.apply,
        "ctrl4_strong_baseline": ctrl4_strong_baseline.apply,
        "ctrl5_strong_gravity": ctrl5_strong_gravity_baseline.apply,
        "ctrl6_full_gravity_classical": ctrl6_full_gravity_classical.apply,
    }
    for t in targets:
        run_control(t, mapping[t])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
