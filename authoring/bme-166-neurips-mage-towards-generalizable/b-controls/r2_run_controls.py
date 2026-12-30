"""Run all Round 2 independent discrimination controls inside Docker using the authorized verify tag."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import textwrap
from pathlib import Path

TASK = Path("/data/shared/benchmarks/bme-bench/tasks/bme-166-neurips-mage-towards-generalizable")
AUTH = Path("/data/shared/benchmarks/bme-bench/authoring/bme-166-neurips-mage-towards-generalizable")
BCTRL = AUTH / "b-controls"
ENV_DIR = TASK / "environment"
TESTS_DIR = TASK / "tests"
IMAGE = "bmebench-b-bme-166-neurips-mage-towards-generalizable:verify"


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


def setup_nop(ws: Path) -> None:
    pass


def setup_r0_winner(ws: Path) -> None:
    r0 = AUTH / "a-controls/r0_winner"
    shutil.copy2(r0 / "backbone.py", ws / "backbone.py")
    shutil.copy2(r0 / "eeg_receiver.py", ws / "eeg_receiver.py")


def run_one(name: str, setup_fn) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"bctrl_r2_{name}_") as td:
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
        out_p = BCTRL / f"r2_result_{name}.json"
        out_p.write_text(json.dumps({"reward": reward, "report": report}, indent=2) + "\n")
        cnt = report.get("counts", {})
        summ = report.get("summary", {})
        fams = report.get("families", {})
        failed_fams = [k for k, v in fams.items() if v.get("fail", 0) > 0]
        print(
            f"[{name:30s}] reward={reward:.1f} pass={cnt.get('pass')}/{cnt.get('total')} "
            f"failed_fams={len(failed_fams)} elapsed={summ.get('total_elapsed_sec', 0):.2f}s "
            f"pooled_V={summ.get('pooled_ppm', {}).get('voltage', 'N/A')}"
        )
        return {"name": name, "reward": reward, "counts": cnt, "families": fams, "summary": summ}


def main():
    # Build authorized verify tag
    subprocess.run(["docker", "build", "-t", IMAGE, str(ENV_DIR)], check=True)
    try:
        runs = [
            ("control1_nop", setup_nop),
            ("control2_standalone_bypass", lambda ws: install_control_backbone(ws, BCTRL / "r1_control2_standalone_bypass.py")),
            ("control3_decoupled_static", lambda ws: install_control_backbone(ws, BCTRL / "r1_control3_decoupled_static.py")),
            ("control4a_strong_alternating", lambda ws: install_control_backbone(ws, BCTRL / "r1_control4a_strong_alternating.py")),
            ("control4b_strong_cauchy_irls", lambda ws: install_control_backbone(ws, BCTRL / "r2_control4b_strong_cauchy_irls.py")),
            ("control5_r0_winner", setup_r0_winner),
        ]
        all_res = [run_one(name, fn) for name, fn in runs]
        (BCTRL / "r2_summary.json").write_text(json.dumps(all_res, indent=2) + "\n")
    finally:
        subprocess.run(["docker", "rmi", "-f", IMAGE], check=False)


if __name__ == "__main__":
    main()
