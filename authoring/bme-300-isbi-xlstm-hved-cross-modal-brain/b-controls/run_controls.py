"""Run all 4 independent wrong controls in fresh Docker containers against b-verifier."""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-300-isbi-xlstm-hved-cross-modal-brain")
AUTH_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-300-isbi-xlstm-hved-cross-modal-brain")
VERIFIER_DIR = AUTH_DIR / "b-verifier"
CONTROLS_DIR = AUTH_DIR / "b-controls"
IMAGE_TAG = "bmebench-b-bme-300-isbi-xlstm-hved-cross-modal-brain:verify"


def load_ctrl(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def run_one(name: str, ctrl_script: Path | None) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"bme300_ctrl_{name}_") as td:
        td_path = Path(td)
        ws = td_path / "workspace"
        logs = td_path / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        shutil.copytree(TASK_DIR / "environment", ws)
        if ctrl_script is not None:
            load_ctrl(ctrl_script).apply(ws)

        t0 = time.perf_counter()
        cmd = [
            "docker", "run", "--rm",
            "--cpus=2",
            "--memory=4g",
            "--network=none",
            "-e", "OMP_WAIT_POLICY=PASSIVE",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-v", f"{ws}:/workspace",
            "-v", f"{VERIFIER_DIR}:/tests:ro",
            "-v", f"{logs}:/logs/verifier",
            IMAGE_TAG,
            "bash", "/tests/test.sh",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=620)
        wall = time.perf_counter() - t0
        reward_txt = (logs / "reward.txt").read_text().strip() if (logs / "reward.txt").is_file() else "MISSING"
        res_json = json.loads((logs / "results.json").read_text()) if (logs / "results.json").is_file() else {}
        out_copy = CONTROLS_DIR / f"result_{name}.json"
        out_copy.write_text(json.dumps(res_json, indent=2), encoding="utf-8")
        return {
            "name": name,
            "rc": proc.returncode,
            "wall_sec": round(wall, 2),
            "reward": reward_txt,
            "counts": res_json.get("counts"),
            "families": {
                k: f"{v['pass']}/{v['total']}" for k, v in res_json.get("families", {}).items()
            },
            "pooled": res_json.get("metrics", {}).get("pooled"),
            "worst_regime": res_json.get("metrics", {}).get("worst_regime"),
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip()[:300],
        }


def main():
    controls = [
        ("ctrl1_nop", None),
        ("ctrl2_bypass", CONTROLS_DIR / "ctrl2_bypass.py"),
        ("ctrl3_decoupled", CONTROLS_DIR / "ctrl3_decoupled.py"),
        ("ctrl4_strong_baseline", CONTROLS_DIR / "ctrl4_strong_baseline.py"),
    ]
    summary = []
    for name, script in controls:
        print(f"=== Running {name} ===", flush=True)
        r = run_one(name, script)
        summary.append(r)
        print(json.dumps(r, indent=2), flush=True)
    (CONTROLS_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
