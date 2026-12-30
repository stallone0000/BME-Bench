"""Run wrong controls (2, 3, 4, and archived R1 winner) in clean Docker containers."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path("/data/shared/benchmarks/bme-bench")
TASK_DIR = ROOT / "tasks/bme-166-neurips-mage-towards-generalizable"
AUTH_DIR = ROOT / "authoring/bme-166-neurips-mage-towards-generalizable"
CTRL_DIR = AUTH_DIR / "b-controls/v2"
IMAGE = "bmebench-b-bme-166-neurips-mage-towards-generalizable:verify"


def make_backbone_with_hook(orig_backbone: Path, module_name: str, out_path: Path) -> None:
    data = orig_backbone.read_bytes()
    marker = b"    # Receiver extension\n"
    idx = data.index(marker) + len(marker)
    prefix = data[:idx]
    hook = (
        f"    def recover(self, received, indices, side, sigma):\n"
        f"        from {module_name} import recover_impl\n"
        f"        return recover_impl(self, received, indices, side, sigma)\n"
    ).encode("utf-8")
    out_path.write_bytes(prefix + hook)


def run_control(name: str, mounts: list[tuple[Path, str]]) -> dict:
    log_dir = CTRL_DIR / f"logs-{name}"
    if log_dir.exists():
        shutil.rmtree(log_dir)
    log_dir.mkdir(parents=True)

    cmd = [
        "docker", "run", "--rm", "--cpus=2", "--memory=4096m",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{TASK_DIR / 'tests'}:/tests:ro",
        "-v", f"{log_dir}:/logs/verifier",
    ]
    for host_p, cont_p in mounts:
        cmd.extend(["-v", f"{host_p}:{cont_p}:ro"])
    cmd.extend([IMAGE, "bash", "/tests/test.sh"])

    print(f"=== Running control: {name} ===", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=620)
    if proc.returncode != 0:
        print(f"Container rc={proc.returncode}, stderr={proc.stderr[:500]}", flush=True)

    res = json.loads((log_dir / "results.json").read_text())
    rew = (log_dir / "reward.txt").read_text().strip()
    print(f"  reward={rew} counts={res['counts']} elapsed={res['resources'].get('total_elapsed_sec')}s rss={res['resources'].get('peak_rss_mib')}MiB", flush=True)
    pooled = res.get("metrics", {}).get("pooled_ppm")
    if pooled:
        print(f"  pooled_ppm={ {k: round(v, 2) for k, v in pooled.items()} }", flush=True)
    return res


def main() -> int:
    targets = sys.argv[1:] or ["ctrl2", "ctrl3", "ctrl4", "r1_winner"]
    orig_bb = TASK_DIR / "environment/backbone.py"

    for name in targets:
        if name == "ctrl2":
            bb = CTRL_DIR / "bb_ctrl2.py"
            make_backbone_with_hook(orig_bb, "ctrl2_standalone_bypass", bb)
            run_control("ctrl2_standalone_bypass", [
                (bb, "/workspace/backbone.py"),
                (CTRL_DIR / "ctrl2_standalone_bypass.py", "/workspace/ctrl2_standalone_bypass.py"),
            ])
        elif name == "ctrl3":
            bb = CTRL_DIR / "bb_ctrl3.py"
            make_backbone_with_hook(orig_bb, "ctrl3_decoupled_static", bb)
            run_control("ctrl3_decoupled_static", [
                (bb, "/workspace/backbone.py"),
                (CTRL_DIR / "ctrl3_decoupled_static.py", "/workspace/ctrl3_decoupled_static.py"),
            ])
        elif name == "ctrl4":
            bb = CTRL_DIR / "bb_ctrl4.py"
            make_backbone_with_hook(orig_bb, "ctrl4_strong_competent", bb)
            run_control("ctrl4_strong_competent", [
                (bb, "/workspace/backbone.py"),
                (CTRL_DIR / "ctrl4_strong_competent.py", "/workspace/ctrl4_strong_competent.py"),
            ])
        elif name == "r1_winner":
            r1_dir = AUTH_DIR / "a-controls/r1_winner"
            run_control("r1_winner", [
                (r1_dir / "backbone.py", "/workspace/backbone.py"),
                (r1_dir / "eeg_receiver.py", "/workspace/eeg_receiver.py"),
            ])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
