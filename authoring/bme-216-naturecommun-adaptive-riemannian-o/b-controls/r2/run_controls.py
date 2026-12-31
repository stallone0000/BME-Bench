#!/usr/bin/env python3
"""Run oracle and all 5 Round-2 discrimination controls against frozen tests/."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

TASK_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-216-naturecommun-adaptive-riemannian-o")
CTRL_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-216-naturecommun-adaptive-riemannian-o/b-controls/r2")
IMAGE = "bmebench-b-bme-216-naturecommun-adaptive-riemannian-o:verify"

def run_one(name: str, setup_cmd: str, extra_mounts: list[str] | None = None) -> dict:
    log_dir = CTRL_DIR / f"out_{name}"
    log_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "docker", "run", "--rm", "--gpus", "all", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{TASK_DIR / 'tests'}:/tests:ro",
        "-v", f"{TASK_DIR / 'solution'}:/solution:ro",
        "-v", f"{CTRL_DIR}:/controls:ro",
        "-v", f"{log_dir}:/logs/verifier",
    ]
    for m in (extra_mounts or []):
        cmd.extend(["-v", m])
    cmd.extend([IMAGE, "bash", "-lc", f"set -e; {setup_cmd}; bash /tests/test.sh"])
    print(f"\n>>> Running control: {name}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        print(f"STDERR ({name}):\n{proc.stderr[-1000:]}")
    res_p = log_dir / "results.json"
    rew_p = log_dir / "reward.txt"
    reward = float(rew_p.read_text().strip()) if rew_p.exists() else -1.0
    res = json.loads(res_p.read_text()) if res_p.exists() else {}
    print(f"<<< {name}: reward={reward} counts={res.get('counts')} wall={res.get('runtime', {}).get('wall_sec')}s", flush=True)
    if "regimes" in res and "Pooled" in res["regimes"]:
        p = res["regimes"]["Pooled"]
        parts = [f"{m}={p[m]['value']:.5f}/{p[m]['ceiling']:.5f}({p[m]['headroom_pct']:+.1f}%)" for m in ("A","B","C","D","E","F")]
        print("    Pooled: " + " ".join(parts), flush=True)
        n_sla_fail = sum(1 for sc in res["regimes"].values() for mv in sc.values() if not mv["passed"])
        print(f"    Regime SLA fails: {n_sla_fail}/42", flush=True)
    return {"name": name, "reward": reward, "counts": res.get("counts"), "families": res.get("families"), "runtime": res.get("runtime")}

def make_ext_cmd(ext_name: str) -> str:
    return (
        "cd /workspace && "
        "sed -i '/^    # Editable extension/,$d' registration.py && "
        "echo '    # Editable extension' >> registration.py && "
        f"cat /controls/{ext_name} >> registration.py"
    )

def main():
    targets = sys.argv[1:] or [
        "oracle",
        "ctrl1_nop",
        "ctrl2_bypass",
        "ctrl3_decoupled_naive",
        "ctrl4_strong_competent",
        "ctrl5_r1_winner",
    ]
    specs = {
        "oracle": "bash /solution/solve.sh",
        "ctrl1_nop": "true",
        "ctrl2_bypass": make_ext_cmd("ctrl2_bypass.ext"),
        "ctrl3_decoupled_naive": make_ext_cmd("ctrl3_decoupled_naive.ext"),
        "ctrl4_strong_competent": make_ext_cmd("ctrl4_strong_competent.ext"),
        "ctrl5_r1_winner": "cp /controls/ctrl5_r1_winner/registration.py /controls/ctrl5_r1_winner/registration_math.py /workspace/",
    }
    summary = []
    for t in targets:
        summary.append(run_one(t, specs[t]))
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
