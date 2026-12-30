"""Execute all wrong controls against the frozen hidden verifier in Docker (--rm)."""
import json
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-131-physicsinmed-dp-mdm-detail-preserv/b-controls")
TESTS_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-131-physicsinmed-dp-mdm-detail-preserv/tests")
IMAGE = "bmebench-b-bme-131-physicsinmed-dp-mdm-detail-preserv:verify"

sys.path.insert(0, str(ROOT))
import make_control2_bypass
import make_control3_decoupled
import make_control4_strong_baseline
import make_control5_affine_cgsense

CONTROLS = [
    ("control2_bypass", make_control2_bypass.write_control),
    ("control3_decoupled", make_control3_decoupled.write_control),
    ("control4_strong_baseline", make_control4_strong_baseline.write_control),
    ("control5_affine_cgsense", make_control5_affine_cgsense.write_control),
]

out_base = ROOT / "runs"
if out_base.exists():
    shutil.rmtree(out_base)
out_base.mkdir(parents=True)

summary = {}
for name, builder in CONTROLS:
    ws = out_base / name / "workspace"
    logs = out_base / name / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    builder(ws)
    cmd = [
        "docker", "run", "--rm",
        "--cpus=2", "--memory=4g",
        "-v", f"{ws}:/workspace:ro",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{logs}:/logs/verifier",
        IMAGE,
        "/tests/test.sh",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    res_path = logs / "results.json"
    rew_path = logs / "reward.txt"
    reward = float(rew_path.read_text().strip()) if rew_path.exists() else -1.0
    res = json.loads(res_path.read_text()) if res_path.exists() else {}
    counts = res.get("counts", {})
    fams = res.get("families", {})
    print(f"\n=== {name}: reward={reward:.1f} counts={counts} elapsed={res.get('elapsed_sec')}s ===")
    for fn, fv in fams.items():
        extra = ""
        if "means" in fv:
            extra = " " + " ".join(f"{k[:4]}={fv['means'][k]:.5f}" for k in ("Detail", "Unseen", "Decay", "Calibration", "Inlier"))
        elif "maxima" in fv:
            extra = " " + " ".join(f"{k[:4]}={fv['maxima'][k]:.5f}" for k in ("Detail", "Unseen", "Decay", "Calibration", "Inlier"))
        print(f"  {fn:26s}: {fv.get('pass')}/{fv.get('total')} all_pass={fv.get('all_pass')}{extra}")
    summary[name] = {"reward": reward, "counts": counts, "families": fams, "elapsed_sec": res.get("elapsed_sec")}

(out_base / "controls_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
