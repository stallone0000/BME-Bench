"""Run all 5 independent wrong discrimination controls against frozen tests/."""
import json
import subprocess
import sys
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-188-neurips-more-brain-routed-mixture")
AUTH_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-188-neurips-more-brain-routed-mixture")
B_CTRL = AUTH_DIR / "b-controls"
TESTS_DIR = TASK_DIR / "tests"
IMAGE = "bmebench-b-bme-188-neurips-more-brain-routed-mixture:verify"
OUT_DIR = B_CTRL / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_control(name, setup_cmd, extra_mounts=()):
    log_dir = OUT_DIR / name
    log_dir.mkdir(parents=True, exist_ok=True)
    for f in ("reward.txt", "results.json"):
        p = log_dir / f
        if p.exists():
            p.unlink()
    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{B_CTRL}:/b-controls:ro",
        "-v", f"{log_dir}:/logs/verifier",
    ]
    for m in extra_mounts:
        cmd.extend(["-v", m])
    cmd.extend([
        IMAGE, "bash", "-lc",
        f"{setup_cmd} && /tests/test.sh",
    ])
    print(f"--- Running control: {name} ---", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=660)
    print(proc.stdout.strip(), flush=True)
    if proc.stderr.strip():
        print("STDERR:", proc.stderr.strip()[:400], flush=True)
    rew = (log_dir / "reward.txt").read_text().strip()
    res = json.loads((log_dir / "results.json").read_text())
    fams_failed = [k for k, v in res["families"].items() if v["fail"] > 0]
    print(f"==> {name}: reward={rew}, counts={res['counts']}, failed_families={fams_failed}", flush=True)
    return rew, res


def main():
    controls = [
        ("1_nop", "true", ()),
        ("2_standalone_bypass", "python3 /b-controls/control_standalone_bypass.py", ()),
        ("3_decoupled_static", "python3 /b-controls/control_decoupled_static.py", ()),
        ("4_strong_competent_baseline", "python3 /b-controls/control_strong_competent.py", ()),
        ("5_r1_winner", "cp /r1_winner/brain_moe_encoder.py /r1_winner/routers.py /r1_winner/visual_recovery.py /workspace/",
         (f"{AUTH_DIR / 'a-controls' / 'r1_winner'}:/r1_winner:ro",)),
    ]
    summary = {}
    for name, setup_cmd, mounts in controls:
        rew, res = run_control(name, setup_cmd, mounts)
        summary[name] = {
            "reward": float(rew),
            "counts": res["counts"],
            "elapsed_sec": res.get("elapsed_sec"),
            "failed_families": [k for k, v in res["families"].items() if v["fail"] > 0],
        }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== ALL CONTROLS SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
