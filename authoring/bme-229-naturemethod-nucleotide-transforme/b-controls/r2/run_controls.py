"""Run the frozen hidden verifier against all 5 wrong controls in isolated Docker containers."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path("/data/shared/benchmarks/bme-bench/authoring/bme-229-naturemethod-nucleotide-transforme/b-controls/r2")
TESTS = Path("/data/shared/benchmarks/bme-bench/tasks/bme-229-naturemethod-nucleotide-transforme/tests")
IMAGE = "bmebench-b-bme-229-naturemethod-nucleotide-transforme:verify"
CONTROLS = ["nop", "standalone_bypass", "decoupled_static", "r1_winner_archived", "strong_competent_baseline", "strong_competent_v2"]


def run_one(name: str) -> dict:
    ws = ROOT / name
    logs = ROOT / f"logs_{name}"
    if logs.exists():
        shutil.rmtree(logs)
    logs.mkdir(parents=True)
    # Copy workspace to a scratch dir so mount doesn't leave anything behind
    run_ws = ROOT / f"run_{name}"
    if run_ws.exists():
        shutil.rmtree(run_ws)
    shutil.copytree(ws, run_ws)

    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{run_ws}:/workspace",
        "-v", f"{TESTS}:/tests:ro",
        "-v", f"{logs}:/logs/verifier",
        IMAGE,
        "bash", "/tests/test.sh",
    ]
    t0 = time.monotonic()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=620)
    dt = time.monotonic() - t0
    shutil.rmtree(run_ws, ignore_errors=True)

    reward = (logs / "reward.txt").read_text().strip() if (logs / "reward.txt").exists() else "MISSING"
    res = json.loads((logs / "results.json").read_text()) if (logs / "results.json").exists() else {}
    return {"name": name, "rc": p.returncode, "wall_sec": round(dt, 2), "reward": reward, "results": res}


def main() -> None:
    summary = []
    for name in CONTROLS:
        print(f"=== Running control: {name} ===", flush=True)
        out = run_one(name)
        res = out["results"]
        counts = res.get("counts", {})
        fams = res.get("families", {})
        failed_fams = [k for k, v in fams.items() if not v.get("passed", False)]
        print(f"  reward={out['reward']} wall={out['wall_sec']}s counts={counts} failed_families={failed_fams}", flush=True)
        if "fidelity_pooled_limits" in fams and "pooled" in fams["fidelity_pooled_limits"]:
            print("  pooled:", {k: round(v, 5) for k, v in fams["fidelity_pooled_limits"]["pooled"].items()}, flush=True)
            print("  worst :", {k: round(v, 5) for k, v in fams["fidelity_pooled_limits"]["worst"].items()}, flush=True)
        if "per_epoch_conservation" in fams:
            print("  cons  :", fams["per_epoch_conservation"].get("max_conservation_err"), flush=True)
        summary.append(out)
    (ROOT / "controls_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
