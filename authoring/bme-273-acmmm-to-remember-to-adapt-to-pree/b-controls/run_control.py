"""Helper to run a control implementation against /tests/test.sh inside Docker."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-273-acmmm-to-remember-to-adapt-to-pree")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"


def patch_editable(orig_text: str, new_body: str) -> str:
    b_marker = "# BEGIN EDIT\n"
    e_marker = "# END EDIT"
    i = orig_text.index(b_marker) + len(b_marker)
    j = orig_text.index(e_marker)
    if not new_body.endswith("\n"):
        new_body += "\n"
    return orig_text[:i] + new_body + orig_text[j:]


def run_control(
    name: str,
    util_edit: str | None,
    trainer_edit: str | None,
    raw_trainer_override: str | None = None,
    streams_per_regime: int = 24,
) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix=f"bme_ctrl_{name}_"))
    log_dir = Path(tempfile.mkdtemp(prefix=f"bme_log_{name}_"))
    try:
        shutil.copytree(ENV_DIR, tmp / "ws")
        ws = tmp / "ws"
        if util_edit is not None:
            u_path = ws / "utils" / "util.py"
            u_path.write_text(patch_editable(u_path.read_text(), util_edit), encoding="utf-8")
        if raw_trainer_override is not None:
            (ws / "trainer.py").write_text(raw_trainer_override, encoding="utf-8")
        elif trainer_edit is not None:
            t_path = ws / "trainer.py"
            t_path.write_text(patch_editable(t_path.read_text(), trainer_edit), encoding="utf-8")

        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-e", f"BME_STREAMS_PER_REGIME={streams_per_regime}",
            "-v", f"{ws}:/workspace:ro",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{log_dir}:/logs/verifier",
            "bmebench-base-neuro-signal:arm64",
            "bash", "/tests/test.sh",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        reward = (log_dir / "reward.txt").read_text().strip() if (log_dir / "reward.txt").exists() else "MISSING"
        results = json.loads((log_dir / "results.json").read_text()) if (log_dir / "results.json").exists() else {}
        print(f"=== Control: {name} | reward={reward} | pass={results.get('counts')} ===")
        if res.stderr.strip():
            print(res.stderr.strip()[-600:])
        return {"reward": reward, "results": results, "stderr": res.stderr}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(log_dir, ignore_errors=True)


if __name__ == "__main__":
    print("Import this module from control scripts.")
