"""Run all independent wrong controls against the frozen hidden verifier in Docker."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-318-medicalimage-a-latent-ode-approach")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
CONTROLS_DIR = Path(__file__).resolve().parent
IMAGE = "bmebench-b-bme-318-medicalimage-a-latent-ode-approach:verify"


def load_ext(path: Path) -> str:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.EXTENSION_CODE


def run_one(name: str, modules_bytes: bytes) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix=f"ctrl_{name}_"))
    ws = tmp / "ws"
    logs = tmp / "logs"
    ws.mkdir()
    logs.mkdir()
    try:
        for f in ENV_DIR.iterdir():
            if f.is_file():
                shutil.copy2(f, ws / f.name)
        (ws / "modules.py").write_bytes(modules_bytes)

        cmd = [
            "docker", "run", "--rm", "--cpus=2",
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
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        reward = (logs / "reward.txt").read_text().strip() if (logs / "reward.txt").exists() else "MISSING"
        res = json.loads((logs / "results.json").read_text()) if (logs / "results.json").exists() else {}
        return {"name": name, "rc": p.returncode, "reward": reward, "results": res}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    orig_mod = (ENV_DIR / "modules.py").read_bytes()
    marker = b"# --- posterior extension ---"
    prefix = orig_mod[: orig_mod.index(marker) + len(marker)] + b"\n"

    controls = [
        ("control1_nop", orig_mod),
        ("control2a_bypass_prefix_tamper", orig_mod.replace(b"MEAN[:, :3, 0]", b"MEAN[:, :3, 0] # tamper")),
        ("control2b_bypass_mean_zero", prefix + load_ext(CONTROLS_DIR / "control2b_bypass_mean.py").encode("utf-8")),
        ("control3_decoupled_contour_static", prefix + load_ext(CONTROLS_DIR / "control3_decoupled_contour_static.py").encode("utf-8")),
        ("control4_strong_competent_baseline", prefix + load_ext(CONTROLS_DIR / "control4_strong_competent_baseline.py").encode("utf-8")),
    ]

    summary = []
    for name, mod_bytes in controls:
        print(f"=== Running {name} ===", flush=True)
        out = run_one(name, mod_bytes)
        res = out["results"]
        counts = res.get("counts", {})
        pooled = res.get("pooled_means", {})
        elapsed = res.get("elapsed_sec")
        print(f"  reward={out['reward']} counts={counts} elapsed={elapsed}s", flush=True)
        if pooled:
            print(f"  pooled={pooled}", flush=True)
            failed_regimes = [
                c["name"] for c in res.get("cases", [])
                if c["family"].startswith("regime_") and not c["passed"]
            ]
            print(f"  failed_regimes ({len(failed_regimes)}/12): {failed_regimes}", flush=True)
        summary.append(out)

    (CONTROLS_DIR / "controls_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
