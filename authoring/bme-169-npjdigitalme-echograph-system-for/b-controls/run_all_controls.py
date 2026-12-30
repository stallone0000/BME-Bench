"""Run all Role B discrimination controls against the frozen hidden verifier."""
import json
import os
import shutil
import subprocess
import tempfile
import time

BASE = "/data/shared/benchmarks/bme-bench"
TASK = f"{BASE}/tasks/bme-169-npjdigitalme-echograph-system-for"
AUTH = f"{BASE}/authoring/bme-169-npjdigitalme-echograph-system-for"
CTRL_DIR = f"{AUTH}/b-controls"
OUT_DIR = f"{CTRL_DIR}/results"
IMAGE = "bmebench-b-bme-169-npjdigitalme-echograph-system-for:verify"

os.makedirs(OUT_DIR, exist_ok=True)


def run_one(name: str, rel_src: str | None, rew_src: str | None, extra_files: list[str] | None = None):
    print(f"\n=== Running control: {name} ===", flush=True)
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"bctrl_{name}_") as td:
        log_dir = os.path.join(td, "logs")
        os.makedirs(log_dir, exist_ok=True)

        cmd = [
            "docker", "run", "--rm",
            "--cpus=2", "--memory=4g",
            "-v", f"{TASK}/tests:/tests:ro",
            "-v", f"{log_dir}:/logs/verifier",
        ]
        if rel_src is not None:
            cmd += ["-v", f"{rel_src}:/workspace/relation.py:ro"]
        if rew_src is not None:
            cmd += ["-v", f"{rew_src}:/workspace/rewards.py:ro"]
        if extra_files:
            for src_path in extra_files:
                fname = os.path.basename(src_path)
                cmd += ["-v", f"{src_path}:/workspace/{fname}:ro"]
        cmd += [IMAGE, "bash", "/tests/test.sh"]

        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=620)
        elapsed = time.monotonic() - t0

        reward_path = os.path.join(log_dir, "reward.txt")
        results_path = os.path.join(log_dir, "results.json")
        reward = open(reward_path).read().strip() if os.path.exists(reward_path) else "MISSING"
        res = json.load(open(results_path)) if os.path.exists(results_path) else {}

        shutil.copy(results_path, os.path.join(OUT_DIR, f"{name}_results.json")) if os.path.exists(results_path) else None
        shutil.copy(reward_path, os.path.join(OUT_DIR, f"{name}_reward.txt")) if os.path.exists(reward_path) else None

        counts = res.get("counts", {})
        fams = res.get("families", {})
        failed_fams = [k for k, v in fams.items() if not v.get("passed", False)]
        pooled = res.get("metrics", {}).get("pooled", {})
        print(
            f"  [{name}] rc={proc.returncode} reward={reward} "
            f"pass={counts.get('pass')}/{counts.get('total')} elapsed={elapsed:.1f}s\n"
            f"  stdout: {proc.stdout.strip()}\n"
            f"  failed_families ({len(failed_fams)}): {failed_fams}\n"
            f"  pooled: { {k: round(v, 5) for k, v in pooled.items()} }",
            flush=True,
        )
        return reward, res


def main():
    # Control 1: nop
    run_one("ctrl1_nop", None, None)

    # Control 2: standalone_bypass
    run_one(
        "ctrl2_standalone_bypass",
        f"{CTRL_DIR}/ctrl2_standalone_bypass.py",
        f"{CTRL_DIR}/rewards_exact.py",
    )

    # Control 3: decoupled_marginal
    run_one(
        "ctrl3_decoupled_marginal",
        f"{CTRL_DIR}/ctrl3_decoupled_marginal.py",
        f"{CTRL_DIR}/rewards_exact.py",
    )

    # Control 4: strong_competent_baseline
    run_one(
        "ctrl4_strong_competent_baseline",
        f"{CTRL_DIR}/ctrl4_strong_competent_baseline.py",
        f"{CTRL_DIR}/rewards_exact.py",
    )

    # Control 5: archived Round 0 winning strategy (from a-controls/r0_winner)
    r0_dir = f"{AUTH}/a-controls/r0_winner"
    if os.path.isdir(r0_dir):
        r0_files = [os.path.join(r0_dir, f) for f in sorted(os.listdir(r0_dir)) if f.endswith(".py")]
        rel = os.path.join(r0_dir, "relation.py") if os.path.exists(os.path.join(r0_dir, "relation.py")) else None
        rew = os.path.join(r0_dir, "rewards.py") if os.path.exists(os.path.join(r0_dir, "rewards.py")) else None
        extras = [p for p in r0_files if os.path.basename(p) not in ("relation.py", "rewards.py")]
        run_one("ctrl5_r0_winner", rel, rew, extras)


if __name__ == "__main__":
    main()
