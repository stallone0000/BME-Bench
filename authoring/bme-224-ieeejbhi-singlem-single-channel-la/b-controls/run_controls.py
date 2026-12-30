"""Run all independent wrong controls against /tests/test.sh inside Docker."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile

from controls_code import (
    PACK_DECOUPLED_SINGLE_CLIENT,
    PACK_STANDALONE_BYPASS,
    PACK_STRONG_COMPETENT_ADAM,
    PACK_STRONG_COMPETENT_TOP164_ADAM,
    RECEIVE_IMPL,
)

TASK_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-224-ieeejbhi-singlem-single-channel-la"
ENV_DIR = os.path.join(TASK_DIR, "environment")
TESTS_DIR = os.path.join(TASK_DIR, "tests")
OUT_ROOT = "/data/shared/benchmarks/bme-bench/authoring/bme-224-ieeejbhi-singlem-single-channel-la/b-controls/results"
IMAGE = "bmebench-b-bme-224-ieeejbhi-singlem-single-channel-la:verify"


def _patch_prefix(src_path: str, marker: bytes, body: str, dst_path: str) -> None:
    raw = open(src_path, "rb").read()
    idx = raw.index(marker) + len(marker)
    out = raw[:idx] + body.encode("utf-8")
    with open(dst_path, "wb") as fh:
        fh.write(out)


def run_control(name: str, receive_body: str | None, pack_body: str | None) -> dict:
    ctrl_out = os.path.join(OUT_ROOT, name)
    os.makedirs(ctrl_out, exist_ok=True)
    work_tmp = tempfile.mkdtemp(prefix=f"ctrl-{name}-")
    try:
        # Copy workspace files (hardlink weights.bin or copy)
        for fn in ["LICENSE", "CONTRACT.md", "smoke.py", "weights.bin", "model.py", "adapter.py"]:
            src = os.path.join(ENV_DIR, fn)
            dst = os.path.join(work_tmp, fn)
            shutil.copy2(src, dst)
        if receive_body is not None:
            _patch_prefix(
                os.path.join(ENV_DIR, "model.py"),
                b"    def receive(self, x):\n",
                receive_body,
                os.path.join(work_tmp, "model.py"),
            )
        if pack_body is not None:
            _patch_prefix(
                os.path.join(ENV_DIR, "adapter.py"),
                b"    def pack(self, x):\n",
                pack_body,
                os.path.join(work_tmp, "adapter.py"),
            )
        cmd = [
            "docker",
            "run",
            "--rm",
            "--cpus=2",
            "--gpus=all",
            "-e",
            "OPENBLAS_NUM_THREADS=2",
            "-e",
            "OMP_NUM_THREADS=2",
            "-e",
            "MKL_NUM_THREADS=2",
            "-e",
            "TORCH_NUM_THREADS=2",
            "-v",
            f"{work_tmp}:/workspace",
            "-v",
            f"{TESTS_DIR}:/tests:ro",
            "-v",
            f"{ctrl_out}:/logs/verifier",
            IMAGE,
            "bash",
            "/tests/test.sh",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        res_path = os.path.join(ctrl_out, "results.json")
        rew_path = os.path.join(ctrl_out, "reward.txt")
        res = json.load(open(res_path)) if os.path.isfile(res_path) else {}
        rew = open(rew_path).read().strip() if os.path.isfile(rew_path) else "MISSING"
        return {
            "name": name,
            "rc": proc.returncode,
            "reward": rew,
            "counts": res.get("counts"),
            "families": res.get("families"),
            "pooled": next(
                (c["details"] for c in res.get("cases", []) if c["name"] == "pooled_192_metrics"),
                None,
            ),
        }
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)


def main() -> None:
    controls = [
        ("01_nop", None, None),
        ("02_standalone_bypass", RECEIVE_IMPL, PACK_STANDALONE_BYPASS),
        ("03_decoupled_single_client", RECEIVE_IMPL, PACK_DECOUPLED_SINGLE_CLIENT),
        ("04_strong_competent_low95_adam", RECEIVE_IMPL, PACK_STRONG_COMPETENT_ADAM),
        ("05_strong_competent_top164_adam", RECEIVE_IMPL, PACK_STRONG_COMPETENT_TOP164_ADAM),
    ]
    summary = []
    for name, recv, pack in controls:
        print(f"Running control: {name} ...", flush=True)
        r = run_control(name, recv, pack)
        summary.append(r)
        print(
            f"  reward={r['reward']} counts={r['counts']} pooled={r['pooled']['metrics'] if r['pooled'] and 'metrics' in r['pooled'] else r['pooled']}",
            flush=True,
        )
    with open(os.path.join(OUT_ROOT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
