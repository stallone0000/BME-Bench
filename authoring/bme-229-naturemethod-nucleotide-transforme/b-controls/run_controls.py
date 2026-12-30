import importlib.util
import json
import pathlib
import shutil
import subprocess
import sys

TASK_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-229-naturemethod-nucleotide-transforme")
CTRL_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-229-naturemethod-nucleotide-transforme/b-controls")
OUT_DIR = CTRL_DIR / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ORIG_LAYERS = (TASK_DIR / "environment" / "layers.py").read_text(encoding="utf-8")
BEGIN = "        # BEGIN COMPILER\n"
END = "        # END COMPILER\n"
PREFIX = ORIG_LAYERS[: ORIG_LAYERS.index(BEGIN) + len(BEGIN)]
SUFFIX = ORIG_LAYERS[ORIG_LAYERS.index(END) :]

CONTROLS = [
    ("ctrl1_nop", None),
    ("ctrl2_standalone_bypass", CTRL_DIR / "ctrl2_standalone_bypass.py"),
    ("ctrl3_decoupled_static", CTRL_DIR / "ctrl3_decoupled_static.py"),
    ("ctrl4_strong_competent", CTRL_DIR / "ctrl4_strong_competent.py"),
    ("ctrl5_strong_gn", CTRL_DIR / "ctrl5_strong_gn.py"),
    ("ctrl6_omp_lbfgs_no_conserve", CTRL_DIR / "ctrl6_omp_lbfgs_no_conserve.py"),
]


def load_body(path):
    spec = importlib.util.spec_from_file_location("ctrl_mod", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.COMPILER_BODY


for name, script_path in CONTROLS:
    c_out = OUT_DIR / name
    shutil.rmtree(c_out, ignore_errors=True)
    ws_dir = c_out / "ws"
    log_dir = c_out / "logs"
    ws_dir.mkdir(parents=True)
    log_dir.mkdir(parents=True)

    for fname in ("model.py", "tokenizers.py", "smoke.py", "CONTRACT.md"):
        shutil.copy2(TASK_DIR / "environment" / fname, ws_dir / fname)

    if script_path is None:
        (ws_dir / "layers.py").write_text(ORIG_LAYERS, encoding="utf-8")
    else:
        body = load_body(script_path)
        (ws_dir / "layers.py").write_text(PREFIX + body + SUFFIX, encoding="utf-8")

    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{ws_dir}:/workspace",
        "-v", f"{TASK_DIR / 'tests'}:/tests:ro",
        "-v", f"{log_dir}:/logs/verifier",
        "bmebench-b-bme-229-naturemethod-nucleotide-transforme:verify",
        "/tests/test.sh",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    reward = (log_dir / "reward.txt").read_text().strip() if (log_dir / "reward.txt").is_file() else "MISSING"
    res = json.loads((log_dir / "results.json").read_text()) if (log_dir / "results.json").is_file() else {}
    counts = res.get("counts", {})
    pooled = res.get("metrics", {}).get("pooled", {})
    worst = res.get("metrics", {}).get("worst", {})
    elapsed = res.get("elapsed_sec", -1)
    print(f"=== {name} === rc={proc.returncode} reward={reward} counts={counts} elapsed={elapsed}s")
    if pooled:
        print("  pooled:", {k: f"{v:.4g}" for k, v in pooled.items()})
        print("  worst :", {k: f"{v:.4g}" for k, v in worst.items()})
    else:
        failed = [c for c in res.get("cases", []) if not c["passed"]][:5]
        for c in failed:
            print(f"  FAIL {c['family']}/{c['name']}: {c['detail'][:160]}")
