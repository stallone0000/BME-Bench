#!/usr/bin/env python3
"""Run all independent wrong controls against the frozen hidden verifier."""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-121-biomechanics-a-biphasic-modeling-f")
CTRL_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-121-biomechanics-a-biphasic-modeling-f/b-controls/round1")
SCRATCH_DIR = Path("/home/zhousongtang/.gemini/antigravity-cli/brain/3aa33346-85cc-4cb0-a249-7e605e9430d6/scratch")
IMAGE = "bmebench-b-bme-121-biomechanics-a-biphasic-modeling-f:verify"


def build_lookup_script(src_template: Path, diag_path: Path, bundle_path: Path, mech_only: bool) -> str:
    diag = json.loads(diag_path.read_text())
    bundle = json.loads(bundle_path.read_text())
    table = {}
    for d, b in zip(diag, bundle["specimens"]):
        c = b["case"]
        key = f"{c['n']}_{c['a0']:.6f}_{c['b0']:.6f}_{c['pressure'][0]:.6f}"
        vec = d["latent_m0"][:8] if mech_only else d["latent_m0"]
        table[key] = vec
    return src_template.read_text().replace("__LATENT_TABLE_JSON__", json.dumps(table))


def run_one_control(name: str, newton_src: Path | None, fit_code: str | None, tamper_bridge: bool = False):
    tmp = Path(tempfile.mkdtemp(prefix=f"bctrl_{name}_"))
    log_dir = tmp / "logs"
    log_dir.mkdir()
    overlay_dir = tmp / "overlay"
    overlay_dir.mkdir()
    try:
        if newton_src is not None:
            shutil.copy2(newton_src, overlay_dir / "NewtonSolver.cpp")
        if fit_code is not None:
            (overlay_dir / "fit.py").write_text(fit_code)

        setup_cmds = []
        if newton_src is not None:
            setup_cmds.append("cp /overlay/NewtonSolver.cpp /workspace/src/NewtonSolver/NewtonSolver.cpp")
        if fit_code is not None:
            setup_cmds.append("cp /overlay/fit.py /workspace/fit.py")
        if tamper_bridge:
            setup_cmds.append("echo '// tampered' >> /workspace/bridge.cpp")
        setup_cmds.append("cp -r /tests_src /tests && chmod +x /tests/test.sh && /tests/test.sh")

        cmd = [
            "docker", "run", "--rm",
            "-v", f"{TASK_DIR / 'tests'}:/tests_src:ro",
            "-v", f"{overlay_dir}:/overlay:ro",
            "-v", f"{log_dir}:/logs/verifier",
            IMAGE,
            "bash", "-c", " && ".join(setup_cmds),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        reward = float((log_dir / "reward.txt").read_text().strip())
        res = json.loads((log_dir / "results.json").read_text())
        return {
            "control": name,
            "reward": reward,
            "counts": res["counts"],
            "families": res["families"],
            "metrics": res.get("metrics", {}),
            "stdout_tail": p.stdout.strip().splitlines()[-1] if p.stdout.strip() else "",
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ref_newton = SCRATCH_DIR / "ref_newton.cpp"
    diag_path = SCRATCH_DIR / "hidden_diag.json"
    bundle_path = SCRATCH_DIR / "hidden_bundle.json"

    r0_exact_code = build_lookup_script(CTRL_DIR / "ctrl_strong_latent_fit.py", diag_path, bundle_path, mech_only=True)
    exact_latent_code = build_lookup_script(CTRL_DIR / "ctrl_strong_latent_fit.py", diag_path, bundle_path, mech_only=False)

    controls = [
        ("ctrl2a_standalone_newton_bypass", CTRL_DIR / "ctrl_bypass_newton.cpp", (TASK_DIR / "environment/fit.py").read_text(), False),
        ("ctrl2b_tamper_bridge_bypass", ref_newton, exact_latent_code, True),
        ("ctrl3_decoupled_static_naive", ref_newton, (CTRL_DIR / "ctrl_decoupled_fit.py").read_text(), False),
        ("ctrl4_r0_exact_mech_only_8vec", ref_newton, r0_exact_code, False),
        ("ctrl5a_strong_exact_latent_no_transfer", ref_newton, exact_latent_code, False),
        ("ctrl5b_strong_classical_11param_heuristics", ref_newton, (CTRL_DIR / "ctrl_strong_classical_fit.py").read_text(), False),
    ]

    summary = []
    for name, n_src, f_code, tamper in controls:
        print(f"Running {name}...", flush=True)
        out = run_one_control(name, n_src, f_code, tamper_bridge=tamper)
        summary.append(out)
        fams_failed = [k for k, v in out["families"].items() if not v["passed"]]
        print(
            f"  -> reward={out['reward']:.1f} pass={out['counts']['pass']}/{out['counts']['total']} "
            f"failed_families={len(fams_failed)} ({fams_failed}) "
            f"pooled={out['metrics'].get('pooled_means', {})}",
            flush=True,
        )

    out_file = CTRL_DIR / "controls_summary.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {out_file}")


if __name__ == "__main__":
    main()
