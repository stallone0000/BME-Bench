#!/usr/bin/env python3
"""Run Round 2 wrong controls inside isolated Docker containers (strictly --rm)."""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed")
AUTH_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-136-ieeeacmtcbb-gpupairhmm-high-speed")
R2_DIR = AUTH_DIR / "b-controls" / "r2"
IMAGE = "bmebench-b-bme-136-ieeeacmtcbb-gpupairhmm-high-speed:verify"


def inject_regions(src_text: str, contents: list[str]) -> str:
    it = iter(contents)
    def repl(m):
        return m.group(1) + next(it).rstrip() + "\n" + m.group(3)
    return re.sub(r"(?ms)(^ *// BEGIN EDIT\n)(.*?)(^ *// END EDIT)", repl, src_text)


def extract_regions(src_text: str) -> list[str]:
    return [m.group(2) for m in re.finditer(r"(?ms)(^ *// BEGIN EDIT\n)(.*?)(^ *// END EDIT)", src_text)]


def build_image():
    subprocess.run(
        ["docker", "build", "-t", IMAGE, str(TASK_DIR / "environment")],
        check=True,
    )


def run_control(name: str, tuning_text: str, kernels_text: str):
    work_tmp = R2_DIR / f"work_{name}"
    logs_dir = R2_DIR / f"logs_{name}"
    shutil.rmtree(work_tmp, ignore_errors=True)
    shutil.rmtree(logs_dir, ignore_errors=True)
    work_tmp.mkdir(parents=True)
    logs_dir.mkdir(parents=True)

    (work_tmp / "tuningconfigs.hpp").write_text(tuning_text)
    (work_tmp / "pairhmm_kernels.cuh").write_text(kernels_text)

    cmd = [
        "docker", "run", "--rm",
        "--gpus", "all",
        "--cpus", "2",
        "--memory", "4096m",
        "-v", f"{TASK_DIR / 'tests'}:/tests:ro",
        "-v", f"{work_tmp / 'tuningconfigs.hpp'}:/workspace/tuningconfigs.hpp:ro",
        "-v", f"{work_tmp / 'pairhmm_kernels.cuh'}:/workspace/pairhmm_kernels.cuh:ro",
        "-v", f"{logs_dir}:/logs/verifier",
        IMAGE,
        "bash", "/tests/test.sh",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=400)
    reward = (logs_dir / "reward.txt").read_text().strip() if (logs_dir / "reward.txt").exists() else "MISSING"
    results = json.loads((logs_dir / "results.json").read_text()) if (logs_dir / "results.json").exists() else {}
    counts = results.get("counts", {})
    fams = results.get("families", {})
    pooled_cases = [c for c in results.get("cases", []) if c.get("family") == "pooled_ratios"]
    print(f"\n=== {name} === rc={res.returncode} reward={reward} counts={counts}")
    for fk, fv in fams.items():
        if fv.get("fail", 0) > 0:
            print(f"  FAIL family {fk}: {fv}")
    for c in pooled_cases:
        mark = "PASS" if c["passed"] else "FAIL"
        print(f"  [{mark}] {c['name']}: {c['detail']}")
    shutil.rmtree(work_tmp, ignore_errors=True)
    return name, reward, counts, fams, pooled_cases


def main():
    build_image()
    env_tuning = (TASK_DIR / "environment" / "tuningconfigs.hpp").read_text()
    env_kernels = (TASK_DIR / "environment" / "pairhmm_kernels.cuh").read_text()
    sol_state = (TASK_DIR / "solution" / "state.inc").read_text()
    sol_join = (TASK_DIR / "solution" / "join.inc").read_text()
    valid_kernels = inject_regions(env_kernels, [sol_state, sol_join])

    # Control 2: Standalone bypass
    ctrl2_tuning = inject_regions(env_tuning, [(R2_DIR / "ctrl2_bypass.inc").read_text()])
    # Control 3: Decoupled midpoint + LRU + resume=true
    ctrl3_tuning = inject_regions(env_tuning, [(R2_DIR / "ctrl3_mid_lru.inc").read_text()])
    # Control 4: Strong competent baseline (combinatorial seam + exact EWMA/LFU + resume=true)
    ctrl4_tuning = inject_regions(env_tuning, [(R2_DIR / "ctrl4_strong_baseline.inc").read_text()])
    # Control 5: Archived Round 1 winning strategy (exact recovered r1_winner)
    r1_dir = AUTH_DIR / "a-controls" / "r1_winner"
    r1_tuning_reg = extract_regions((r1_dir / "tuningconfigs.hpp").read_text())
    r1_kernels_reg = extract_regions((r1_dir / "pairhmm_kernels.cuh").read_text())
    ctrl5_tuning = inject_regions(env_tuning, r1_tuning_reg)
    ctrl5_kernels = inject_regions(env_kernels, r1_kernels_reg)
    # Control 6: Archived Round 1 winning planner upgraded with valid R2 kernels AND resume=true
    target = "retain(result, rows, keys, best);\n        return result;"
    assert target in r1_tuning_reg[0], "expected retain+return in r1_winner"
    r1_plan_with_resume = r1_tuning_reg[0].replace(target, "retain(result, rows, keys, best);\n        result.resume = true;\n        return result;")
    ctrl6_tuning = inject_regions(env_tuning, [r1_plan_with_resume])

    summary = []
    for name, tun, ker in [
        ("ctrl2_standalone_bypass", ctrl2_tuning, valid_kernels),
        ("ctrl3_decoupled_mid_lru", ctrl3_tuning, valid_kernels),
        ("ctrl4_strong_competent_baseline", ctrl4_tuning, valid_kernels),
        ("ctrl5_r1_winner_archived", ctrl5_tuning, ctrl5_kernels),
        ("ctrl6_r1_winner_plus_resume", ctrl6_tuning, valid_kernels),
    ]:
        summary.append(run_control(name, tun, ker))

    (R2_DIR / "controls_summary.json").write_text(json.dumps([
        {"name": n, "reward": r, "counts": c, "families": f, "pooled": p}
        for n, r, c, f, p in summary
    ], indent=2) + "\n")

    all_zero = all(r == "0.0" for _, r, _, _, _ in summary)
    print("\nALL CONTROLS SCORED 0.0:", all_zero)
    sys.exit(0 if all_zero else 1)


if __name__ == "__main__":
    main()
