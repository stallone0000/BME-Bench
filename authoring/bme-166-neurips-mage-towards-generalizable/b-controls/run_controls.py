"""Run the 4 independent wrong controls in isolated --rm Docker containers."""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-166-neurips-mage-towards-generalizable")
CONTROLS_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-166-neurips-mage-towards-generalizable/b-controls")
IMAGE_TAG = "bmebench-b-bme-166-neurips-mage-towards-generalizable:verify"


def run_control(name: str, impl_file: Path | None):
    with tempfile.TemporaryDirectory(prefix=f"bctrl_{name}_") as td:
        td_path = Path(td)
        ws = td_path / "workspace"
        logs = td_path / "logs"
        shutil.copytree(TASK_DIR / "environment", ws)
        logs.mkdir()

        if impl_file is not None:
            shutil.copy(impl_file, ws / "ctrl_impl.py")
            bb_path = ws / "backbone.py"
            raw = bb_path.read_text()
            marker = "    # Receiver extension"
            idx = raw.index(marker)
            new_bb = (
                raw[: idx + len(marker)]
                + "\n    def recover(self, received, indices, side, sigma):\n"
                + "        from ctrl_impl import recover_impl\n"
                + "        return recover_impl(self, received, indices, side, sigma)\n"
            )
            bb_path.write_text(new_bb)

        cmd = [
            "docker", "run", "--rm",
            "--cpus=2", "--memory=4g",
            "-v", f"{ws}:/workspace",
            "-v", f"{TASK_DIR / 'tests'}:/tests:ro",
            "-v", f"{logs}:/logs/verifier",
            IMAGE_TAG,
            "bash", "/tests/test.sh",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        reward = (logs / "reward.txt").read_text().strip() if (logs / "reward.txt").exists() else "MISSING"
        results = json.loads((logs / "results.json").read_text()) if (logs / "results.json").exists() else {}
        out_json = CONTROLS_DIR / f"result_{name}.json"
        out_json.write_text(json.dumps(results, indent=2) + "\n")
        counts = results.get("counts", {})
        pooled = results.get("pooled", {}).get("values", {})
        print(f"[{name:24s}] rc={res.returncode} reward={reward} counts={counts} wall={results.get('wall_time_sec', 0):.1f}s")
        if pooled:
            print("   pooled:", {k: f"{v:.6f}" for k, v in pooled.items()})
        return reward, results


def main():
    # Build verification image strictly with authorized tag
    subprocess.run(
        ["docker", "build", "-t", IMAGE_TAG, str(TASK_DIR / "environment")],
        check=True,
    )
    controls = [
        ("control1_nop", None),
        ("control2_standalone_bypass", CONTROLS_DIR / "control2_standalone_bypass.py"),
        ("control3_decoupled_l2", CONTROLS_DIR / "control3_decoupled_l2.py"),
        ("control4_strong_competent", CONTROLS_DIR / "control4_strong_competent.py"),
        ("control4b_irls_gn", CONTROLS_DIR / "control4b_irls_gn.py"),
    ]
    for name, path in controls:
        run_control(name, path)


if __name__ == "__main__":
    main()
