#!/usr/bin/env python3
"""Run all Round 1 wrong controls inside bmebench-b-bme-176-iclr-autoregressive-visual-decodin:verify."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path("/data/shared/benchmarks/bme-bench")
TASK_DIR = ROOT / "tasks/bme-176-iclr-autoregressive-visual-decodin"
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
CTRL_DIR = ROOT / "authoring/bme-176-iclr-autoregressive-visual-decodin/b-controls"
OUT_DIR = CTRL_DIR / "r1_out"
IMAGE = "bmebench-b-bme-176-iclr-autoregressive-visual-decodin:verify"

VAR_EEG_MARKER = "    # Extension point. Keep this line and all preceding lines unchanged.\n"


def make_var_eeg(snippet_path: Path) -> str:
    base = (ENV_DIR / "models/var_eeg.py").read_text(encoding="utf-8")
    idx = base.index(VAR_EEG_MARKER) + len(VAR_EEG_MARKER)
    return base[:idx] + snippet_path.read_text(encoding="utf-8")


def run_control(name: str, inverse_code: str | None, render_snippet: Path | None):
    out_sub = OUT_DIR / name
    out_sub.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"ctrl_{name}_") as tmp:
        ws = Path(tmp) / "workspace"
        shutil.copytree(ENV_DIR, ws)
        if inverse_code is not None:
            (ws / "inverse.py").write_text(inverse_code, encoding="utf-8")
        if render_snippet is not None:
            (ws / "models/var_eeg.py").write_text(make_var_eeg(render_snippet), encoding="utf-8")
        # Copy r1_controls_lib.py ONLY if needed? No! Verifier stages ONLY inverse.py & models/var_eeg.py!
        # So inline r1_controls_lib.py directly into inverse.py!
        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=1",
            "-e", "OMP_NUM_THREADS=1",
            "-e", "MKL_NUM_THREADS=1",
            "-e", "TORCH_NUM_THREADS=1",
            "-v", f"{ws}:/workspace:ro",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{out_sub}:/logs/verifier",
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        print(f"=== Running control: {name} ===", flush=True)
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        print(res.stdout.strip(), flush=True)
        if res.stderr.strip():
            print("STDERR:", res.stderr.strip()[:500], flush=True)
        reward = float((out_sub / "reward.txt").read_text().strip())
        results = json.loads((out_sub / "results.json").read_text())
        return reward, results


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lib_src = (CTRL_DIR / "r1_controls_lib.py").read_text(encoding="utf-8")
    valid_render = CTRL_DIR / "r1_valid_render.py"
    bypass_render = CTRL_DIR / "r1_bypass_render.py"

    controls = [
        ("ctrl1_nop", None, None),
        ("ctrl2_standalone_bypass", lib_src + "\ninfer = infer_decoupled_attention_hmm\n", bypass_render),
        ("ctrl3_decoupled_attention_hmm", lib_src + "\ninfer = infer_decoupled_attention_hmm\n", valid_render),
        ("ctrl4_round0_target_only_vb", lib_src + "\ninfer = infer_round0_target_only_vb\n", valid_render),
        ("ctrl5_strong_att_pair_vb", lib_src + "\ninfer = infer_strong_att_init_pair_vb\n", valid_render),
        ("ctrl6_strong_no_adapt_pair_vb", lib_src + "\ninfer = infer_strong_no_adapt_pair_vb\n", valid_render),
    ]

    summary = {}
    for name, inv_src, rend_p in controls:
        reward, data = run_control(name, inv_src, rend_p)
        failed_fams = [f for f, v in data.get("families", {}).items() if v.get("fail", 0) > 0]
        pooled = data.get("meta", {}).get("pooled", {})
        summary[name] = {
            "reward": reward,
            "counts": data.get("counts"),
            "failed_families": failed_fams,
            "pooled": {k: round(v["value"], 4) for k, v in pooled.items()},
            "elapsed_sec": data.get("meta", {}).get("elapsed_sec"),
        }
        print(f"  -> {name}: reward={reward}, counts={data.get('counts')}, failed_fams={len(failed_fams)}, pooled={summary[name]['pooled']}", flush=True)

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== ALL CONTROLS SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
