#!/usr/bin/env python3
"""Run all 4 blind wrong controls against tasks/.../tests/test.sh inside Docker."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import shutil
import subprocess
import tempfile

TASK_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-301-ieeejbhi-eegdm-label-efficient-eeg")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
CTRL_DIR = pathlib.Path(__file__).resolve().parent
IMAGE = "bmebench-b-bme-301-ieeejbhi-eegdm-label-efficient-eeg:verify"
MARKER = "    # Downstream extension\n"


def load_control_mod(name: str):
    spec = importlib.util.spec_from_file_location(name, CTRL_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_one(label: str, mod_name: str | None) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"bme-ctrl-{label}-") as tmp:
        tmp_p = pathlib.Path(tmp)
        ws = tmp_p / "workspace"
        logs = tmp_p / "logs"
        logs.mkdir()
        shutil.copytree(ENV_DIR, ws)

        if mod_name is not None:
            mod = load_control_mod(mod_name)
            cls_file = ws / "model/classifier.py"
            txt = cls_file.read_text()
            idx = txt.index(MARKER) + len(MARKER)
            cls_file.write_text(txt[:idx] + mod.CLASSIFIER_EXT)
            (ws / "model/decoder.py").write_text(mod.DECODER_SRC)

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
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        res_file = logs / "results.json"
        rew_file = logs / "reward.txt"
        res = json.loads(res_file.read_text()) if res_file.is_file() else {}
        rew = float(rew_file.read_text().strip()) if rew_file.is_file() else -1.0
        print(f"\n=== Control: {label} | rc={proc.returncode} | reward={rew} ===")
        if proc.stdout.strip():
            print("stdout:", proc.stdout.strip().splitlines()[-1])
        if proc.stderr.strip():
            print("stderr:", proc.stderr.strip()[:300])
        if res:
            print("counts:", res.get("counts"), "elapsed:", res.get("elapsed_sec"))
            for c in res.get("cases", []):
                if c["family"] == "aggregate_means":
                    print(f"  {c['id']:28s} [{c['status']:4s}] {c['details']}")
                elif c["status"] != "pass":
                    d = c["details"]
                    if isinstance(d, dict) and "failed_axes" in d:
                        fa = {k: f"{v['value']:.3f}>{v['ceiling']}" for k, v in d["failed_axes"].items()}
                        print(f"  {c['id']:32s} [FAIL] {fa}")
                    else:
                        print(f"  {c['id']:32s} [FAIL] {str(d)[:140]}")
        out_path = CTRL_DIR / f"result_{label}.json"
        out_path.write_text(json.dumps(res, indent=2) + "\n")
        return {"label": label, "reward": rew, "results": res}


def main():
    controls = [
        ("ctrl1_nop", None),
        ("ctrl2_bypass", "ctrl2_bypass"),
        ("ctrl3_naive", "ctrl3_naive"),
        ("ctrl4_strong_baseline", "ctrl4_strong_baseline"),
        ("ctrl5_ultra_strong", "ctrl5_ultra_strong"),
    ]
    summary = []
    for label, mod_name in controls:
        summary.append(run_one(label, mod_name))
    print("\n=== SUMMARY ===")
    for s in summary:
        r = s["results"]
        print(f"{s['label']:24s} reward={s['reward']:.1f} counts={r.get('counts')} elapsed={r.get('elapsed_sec')}s")


if __name__ == "__main__":
    main()
