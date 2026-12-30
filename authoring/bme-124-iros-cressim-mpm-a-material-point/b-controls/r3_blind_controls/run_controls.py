#!/usr/bin/env python3
import json
import os
import subprocess
import sys

TASK_TESTS = "/data/shared/benchmarks/bme-bench/tasks/bme-124-iros-cressim-mpm-a-material-point/tests"
REF_DIR = "/home/zhousongtang/.gemini/antigravity-cli/brain/e421499c-9a5b-4102-be22-63cadcd13104/scratch/ref"
CTRL_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-124-iros-cressim-mpm-a-material-point/b-controls/r3_blind_controls"
ACTRL_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-124-iros-cressim-mpm-a-material-point/a-controls"
IMG = "bmebench-b-bme-124-iros-cressim-mpm-a-material-point:verify"

CONTROLS = [
    ("ctrl2a_tamper_observer", """
        echo "// tampered" >> /workspace/observer.cpp
        cp /ref/constitutive_models.h /workspace/core/constitutive_models.h
        cp /ref/mpm_rigid_contact.h /workspace/core/mpm_rigid_contact.h
    """),
    ("ctrl2b_standalone_bypass", """
        cp /ctrl/ctrl2_contact.h /workspace/core/mpm_rigid_contact.h
        cp /ctrl/ctrl2_identify.cpp /workspace/identify.cpp
    """),
    ("ctrl3_decoupled_naive", """
        cp /ref/constitutive_models.h /workspace/core/constitutive_models.h
        cp /ref/mpm_rigid_contact.h /workspace/core/mpm_rigid_contact.h
        cp /ctrl/ctrl3_identify.cpp /workspace/identify.cpp
    """),
    ("ctrl4_strong_competent", """
        cp /ref/constitutive_models.h /workspace/core/constitutive_models.h
        cp /ref/mpm_rigid_contact.h /workspace/core/mpm_rigid_contact.h
        cp /ctrl/ctrl4_identify.cpp /workspace/identify.cpp
    """),
    ("ctrl5_archived_r1_winner", """
        bash /actrl/r1_winner_adapted/solve.sh
    """),
    ("ctrl6_archived_a_strong", """
        bash /actrl/strong_competent_baseline/solve.sh
    """),
]

summary = {}
for name, setup_cmd in CONTROLS:
    log_out = os.path.join(CTRL_DIR, f"out_{name}")
    os.makedirs(log_out, exist_ok=True)
    cmd = [
        "docker", "run", "--rm",
        "-v", f"{TASK_TESTS}:/tests:ro",
        "-v", f"{REF_DIR}:/ref:ro",
        "-v", f"{CTRL_DIR}:/ctrl:ro",
        "-v", f"{ACTRL_DIR}:/actrl:ro",
        "-v", f"{log_out}:/logs/verifier",
        IMG,
        "bash", "-c", f"set -euo pipefail\n{setup_cmd}\nbash /tests/test.sh",
    ]
    print(f"=== Running {name} ===", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    rew_p = os.path.join(log_out, "reward.txt")
    res_p = os.path.join(log_out, "results.json")
    rew = float(open(rew_p).read().strip()) if os.path.exists(rew_p) else -1.0
    res = json.load(open(res_p)) if os.path.exists(res_p) else {}
    pooled = None
    for c in res.get("cases", []):
        if c.get("name") == "f7_pooled_gates" and "metrics" in c:
            pooled = c["metrics"].get("pooled_errors")
    fam_summary = {k: f"{v['pass']}/{v['total']}" for k, v in res.get("families", {}).items()}
    summary[name] = {
        "reward": rew,
        "counts": res.get("counts"),
        "elapsed_sec": res.get("elapsed_sec"),
        "families": fam_summary,
        "pooled_errors": pooled,
    }
    print(f"  reward={rew} counts={res.get('counts')} elapsed={res.get('elapsed_sec')}s", flush=True)
    print(f"  families={fam_summary}", flush=True)
    if pooled:
        print(f"  pooled={pooled}", flush=True)

with open(os.path.join(CTRL_DIR, "controls_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print("\nALL CONTROLS DONE.")
