#!/usr/bin/env python3
"""Run all 5 independent Role B wrong controls (plus optional physics sanity check)
through the REAL frozen /tests/test.sh inside Docker (CPU-throttled, fresh container).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-297-miccai-pulmonary-embolism-risk-str")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
CONTROLS_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-297-miccai-pulmonary-embolism-risk-str/b-controls")
IMAGE = "bmebench-b-bme-297-miccai-pulmonary-embolism-risk-str:verify"
MARKER = "# EXTEND BELOW\n"


def _prefix(path: Path) -> str:
    txt = path.read_text()
    idx = txt.index(MARKER) + len(MARKER)
    return txt[:idx]


def make_workspace(ws: Path, mode: str) -> None:
    for p in ENV_DIR.iterdir():
        if p.is_file():
            shutil.copy2(p, ws / p.name)
    if mode == "ctrl1_nop":
        return
    if mode == "ctrl2_bypass":
        import sys
        sys.path.insert(0, str(CONTROLS_DIR))
        import ctrl2_bypass
        (ws / "vn_g.py").write_text(_prefix(ENV_DIR / "vn_g.py") + ctrl2_bypass.VNG_SUFFIX.lstrip("\n"))
        (ws / "scores.py").write_text(_prefix(ENV_DIR / "scores.py") + ctrl2_bypass.SCORES_SUFFIX.lstrip("\n"))
        return

    # Copy module into workspace and call it cleanly below # EXTEND BELOW
    mod_file = CONTROLS_DIR / f"{mode}.py"
    shutil.copy2(mod_file, ws / f"_{mode}_impl.py")
    (ws / "vn_g.py").write_text(
        _prefix(ENV_DIR / "vn_g.py")
        + f"import _{mode}_impl as _impl\n\ndef register(case):\n    return _impl.register(case)\n"
    )
    (ws / "scores.py").write_text(
        _prefix(ENV_DIR / "scores.py")
        + f"import _{mode}_impl as _impl\n\ndef recover(case, shifts):\n    return _impl.recover(case, shifts)\n"
    )


def run_one(mode: str) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"bctrl_{mode}_") as td:
        td_path = Path(td)
        ws = td_path / "workspace"
        logs = td_path / "logs"
        ws.mkdir()
        logs.mkdir()
        make_workspace(ws, mode)

        cmd = [
            "docker", "run", "--rm", "--cpus=2", "--network=none",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{ws}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{logs}:/logs/verifier",
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        reward = float((logs / "reward.txt").read_text().strip())
        res = json.loads((logs / "results.json").read_text())
        out_copy = CONTROLS_DIR / f"result_{mode}.json"
        out_copy.write_text(json.dumps(res, indent=2) + "\n")

        failed_fams = [k for k, v in res["families"].items() if not v["passed"]]
        print(f"[{mode:24s}] reward={reward:.1f}  pass={res['counts']['pass']:2d}/{res['counts']['total']:2d}  "
              f"fail={res['counts']['fail']:2d}  elapsed={res['elapsed_sec']:6.1f}s  "
              f"failed_families={len(failed_fams)} ({failed_fams[:4]})")
        if proc.stdout.strip():
            for line in proc.stdout.strip().splitlines()[-3:]:
                print("   ", line)
        return res


if __name__ == "__main__":
    import sys
    modes = sys.argv[1:] if len(sys.argv) > 1 else [
        "ctrl1_nop",
        "ctrl2_bypass",
        "ctrl3_decoupled_naive",
        "ctrl4_strong_competent",
        "ctrl5_strong_tv_deconv",
    ]
    for m in modes:
        run_one(m)
