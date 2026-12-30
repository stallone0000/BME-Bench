import json
import shutil
import subprocess
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-176-iclr-autoregressive-visual-decodin")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
CTRL_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-176-iclr-autoregressive-visual-decodin/b-controls")
OUT_DIR = CTRL_DIR / "out"
IMAGE_TAG = "bmebench-b-bme-176-iclr-autoregressive-visual-decodin:verify"
MARKER = "# Extension point. Keep this line and all preceding lines unchanged.\n"

CONTROLS = [
    ("ctrl1_nop", None, None),
    ("ctrl2_standalone_bypass", "ctrl2_bypass_inverse.py", "bypass_render_snippet.py"),
    ("ctrl3_decoupled_naive", "ctrl3_decoupled_naive_inverse.py", "valid_render_snippet.py"),
    ("ctrl4_strong_vb_hmm", "ctrl4_strong_vb_hmm_inverse.py", "valid_render_snippet.py"),
    ("ctrl5_strong_ablation_trans_scatter", "ctrl5_strong_ablation_inverse.py", "valid_render_snippet.py"),
]


def build_image():
    cmd = ["docker", "build", "-t", IMAGE_TAG, str(ENV_DIR)]
    print("Building image:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def run_control(name, inv_file, render_file):
    c_out = OUT_DIR / name
    if c_out.exists():
        shutil.rmtree(c_out)
    c_out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"bctrl_{name}_") as td:
        ws = Path(td) / "workspace"
        shutil.copytree(ENV_DIR, ws)
        if inv_file is not None:
            shutil.copy2(CTRL_DIR / inv_file, ws / "inverse.py")
        if render_file is not None:
            var_path = ws / "models" / "var_eeg.py"
            raw = var_path.read_text()
            idx = raw.index(MARKER)
            prefix = raw[: idx + len(MARKER)]
            snippet = (CTRL_DIR / render_file).read_text()
            var_path.write_text(prefix + snippet)

        cmd = [
            "docker", "run", "--rm",
            "--cpus=2", "--memory=4g", "--network=none",
            "-v", f"{ws}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{c_out}:/logs/verifier",
            IMAGE_TAG,
            "bash", "/tests/test.sh",
        ]
        print(f"\n--- Running control: {name} ---")
        res = subprocess.run(cmd, capture_output=True, text=True)
        print(res.stdout.strip())
        if res.stderr.strip():
            print("STDERR:", res.stderr.strip()[:500])
        reward = (c_out / "reward.txt").read_text().strip()
        data = json.loads((c_out / "results.json").read_text())
        failed_fams = sorted([f for f, v in data["families"].items() if not v["passed"]])
        print(
            f"RESULT {name}: reward={reward}, pass={data['counts']['pass']}/{data['counts']['total']}, "
            f"fail={data['counts']['fail']}, failed_families={failed_fams}, time={data.get('runtime_sec')}s"
        )
        return dict(name=name, reward=float(reward), counts=data["counts"], failed_families=failed_fams,
                    pooled=data.get("pooled_metrics"), runtime_sec=data.get("runtime_sec"))


def main():
    build_image()
    summary = []
    for name, inv_f, rnd_f in CONTROLS:
        summary.append(run_control(name, inv_f, rnd_f))
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== CONTROL SUMMARY ===")
    for s in summary:
        print(f"{s['name']:36s} | reward={s['reward']:.1f} | {s['counts']['pass']:2d}/{s['counts']['total']:2d} pass | failed_fams={s['failed_families']}")


if __name__ == "__main__":
    main()
