"""Run all Round 1 discrimination controls and oracle against tests/test.sh inside Docker."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TASK = Path("/data/shared/benchmarks/bme-bench/tasks/bme-166-neurips-mage-towards-generalizable")
AUTH = Path("/data/shared/benchmarks/bme-bench/authoring/bme-166-neurips-mage-towards-generalizable")
BCTRL = AUTH / "b-controls"
ENV_DIR = TASK / "environment"
TESTS_DIR = TASK / "tests"
IMAGE = "bmebench-base-neuro-signal:arm64"


def install_control_backbone(ws: Path, ctrl_module_path: Path) -> None:
    shutil.copy2(ctrl_module_path, ws / "ctrl_impl.py")
    bb = ws / "backbone.py"
    prefix = bb.read_text().split("    # Receiver extension\n")[0]
    bb.write_text(
        prefix
        + "    # Receiver extension\n"
        + "    def recover(self, received, indices, side, sigma):\n"
        + "        from ctrl_impl import recover_impl\n"
        + "        return recover_impl(self, received, indices, side, sigma)\n"
    )


def run_one(name: str, setup_fn) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"bctrl_{name}_") as td:
        td_p = Path(td)
        ws = td_p / "workspace"
        logs = td_p / "logs"
        logs.mkdir()
        shutil.copytree(ENV_DIR, ws)
        setup_fn(ws)
        cmd = [
            "docker", "run", "--rm",
            "--network", "none",
            "--cpus", "2",
            "--memory", "4096m",
            "-v", f"{ws}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{logs}:/logs/verifier",
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=620)
        reward_p = logs / "reward.txt"
        results_p = logs / "results.json"
        reward = float(reward_p.read_text().strip()) if reward_p.exists() else -1.0
        report = json.loads(results_p.read_text()) if results_p.exists() else {"error": res.stderr}
        out_p = BCTRL / f"r1_result_{name}.json"
        out_p.write_text(json.dumps({"reward": reward, "report": report}, indent=2) + "\n")
        cnt = report.get("counts", {})
        summ = report.get("summary", {})
        print(f"[{name:30s}] reward={reward:.1f} pass={cnt.get('pass')}/{cnt.get('total')} elapsed={summ.get('total_elapsed_sec')}s pooled={summ.get('pooled_ppm')}")
        return {"name": name, "reward": reward, "counts": cnt, "summary": summ}


def setup_nop(ws: Path) -> None:
    pass


def setup_oracle(ws: Path) -> None:
    src = (TASK / "solution/inverse.py").read_text()
    helpers, body = src.split("def recover(model, received, indices, side, sigma):")
    import textwrap
    bb = ws / "backbone.py"
    prefix = bb.read_text().split("    # Receiver extension")[0]
    bb.write_text(
        prefix
        + "    # Receiver extension\n"
        + "    def recover(self, received, indices, side, sigma):\n"
        + "        model = self\n"
        + textwrap.indent(body, "    ")
        + "\n\n"
        + helpers
    )


def setup_r0_winner(ws: Path) -> None:
    r0 = AUTH / "a-controls/r0_winner"
    shutil.copy2(r0 / "backbone.py", ws / "backbone.py")
    shutil.copy2(r0 / "eeg_receiver.py", ws / "eeg_receiver.py")


def main():
    runs = [
        ("control1_nop", setup_nop),
        ("control2_standalone_bypass", lambda ws: install_control_backbone(ws, BCTRL / "r1_control2_standalone_bypass.py")),
        ("control3_decoupled_static", lambda ws: install_control_backbone(ws, BCTRL / "r1_control3_decoupled_static.py")),
        ("control4a_strong_alternating", lambda ws: install_control_backbone(ws, BCTRL / "r1_control4a_strong_alternating.py")),
        ("control4b_strong_cauchy_irls", lambda ws: install_control_backbone(ws, BCTRL / "r1_control4b_strong_cauchy_irls.py")),
        ("control5_r0_winner", setup_r0_winner),
        ("oracle", setup_oracle),
    ]
    all_res = []
    for name, fn in runs:
        all_res.append(run_one(name, fn))
    (BCTRL / "r1_summary.json").write_text(json.dumps(all_res, indent=2) + "\n")


if __name__ == "__main__":
    main()
