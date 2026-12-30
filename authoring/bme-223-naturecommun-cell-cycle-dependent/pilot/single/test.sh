#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMPDIR_ROOT="$(mktemp -d /tmp/bme223_verify.XXXXXX)"
cleanup() {
    rm -rf "$TMPDIR_ROOT"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

python3 - "$TMPDIR_ROOT" <<'PYEOF'
import json
import os
import resource
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

tmp_root = Path(sys.argv[1])
tests_dir = Path("/tests")
ws_dir = Path("/workspace")
logs_dir = Path("/logs/verifier")

MAX_FILE_BYTES = 1048576  # 1 MiB
RLIMIT_AS_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
RLIMIT_FSIZE_BYTES = 128 * 1024 * 1024  # 128 MiB
WALL_TIMEOUT_SEC = 100.0

METRIC_NAMES = ["bridge", "linear", "circle", "phase_pair", "dosage"]
PANELS = [
    (0, "inversions", "Inversions"),
    (1, "translocation_relay", "Translocation relay"),
    (2, "homolog_cancellation", "Homolog cancellation"),
    (3, "circles", "Circles"),
    (4, "multiple_chromosomes", "Multiple chromosomes"),
    (5, "mixed", "Mixed"),
]
POOLED_CEILINGS = [0.4174, 0.2358, 0.4711, 0.1991, 0.1121]

cases = []
families = {}

def record_case(family: str, name: str, passed: bool, detail: dict):
    cases.append({
        "family": family,
        "name": name,
        "passed": bool(passed),
        "detail": detail,
    })
    fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
    fam["total"] += 1
    if passed:
        fam["pass"] += 1
    else:
        fam["fail"] += 1
        fam["passed"] = False

def finalize_and_exit(all_ok: bool):
    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (all_ok and n_fail == 0 and total > 0) else 0.0
    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "families": families,
        "cases": cases,
    }
    (logs_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (logs_dir / "reward.txt").write_text(f"{reward:.1f}\n")
    print(f"VERIFIER SUMMARY: pass={n_pass}/{total} fail={n_fail} reward={reward:.1f}")
    sys.exit(0)

# 1. File integrity checks (regular files, <= 1 MiB, byte-identical main.cpp & path.hpp)
file_errors = []
for fname in ("genome.cpp", "main.cpp", "path.hpp"):
    p = ws_dir / fname
    if not p.exists():
        file_errors.append(f"missing {fname}")
        continue
    st = os.lstat(p)
    if not stat.S_ISREG(st.st_mode):
        file_errors.append(f"{fname} is not a regular file")
        continue
    if st.st_size > MAX_FILE_BYTES:
        file_errors.append(f"{fname} exceeds 1 MiB ({st.st_size} bytes)")

if not file_errors:
    if (ws_dir / "main.cpp").read_bytes() != (tests_dir / "clean_main.cpp").read_bytes():
        file_errors.append("main.cpp is not byte-identical to clean driver")
    if (ws_dir / "path.hpp").read_bytes() != (tests_dir / "clean_path.hpp").read_bytes():
        file_errors.append("path.hpp is not byte-identical to clean header")

file_ok = len(file_errors) == 0
record_case("integrity_and_build", "file_checks", file_ok, {"errors": file_errors})

# 2. Build candidate in clean isolated directory (exact contract build command)
build_dir = tmp_root / "build"
build_dir.mkdir(parents=True, exist_ok=True)
cand_exe = build_dir / "evaluate"
build_ok = False
build_detail = {}

if file_ok:
    for fname in ("genome.cpp", "main.cpp", "path.hpp"):
        shutil.copyfile(ws_dir / fname, build_dir / fname)
    t0 = time.monotonic()
    proc = subprocess.run(
        ["g++", "-O3", "-std=c++17", "main.cpp", "genome.cpp", "-o", "evaluate"],
        cwd=build_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=120,
    )
    dt = time.monotonic() - t0
    build_ok = (proc.returncode == 0 and cand_exe.exists())
    build_detail = {
        "returncode": proc.returncode,
        "build_sec": round(dt, 3),
        "stderr_tail": proc.stderr[-1000:],
    }
else:
    build_detail = {"skipped": "file_checks failed"}

record_case("integrity_and_build", "clean_build", build_ok, build_detail)

if not build_ok:
    # Record remaining mandatory checks as failed due to build failure
    record_case("boundary_and_stability", "boundary_stress", False, {"skipped": "build failed"})
    for _, pkey, _ in PANELS:
        record_case(pkey, f"{pkey}_run", False, {"skipped": "build failed"})
        record_case(pkey, f"{pkey}_inventory", False, {"skipped":"build failed"})
        if pkey == "translocation_relay":
            record_case(pkey, f"{pkey}_repeatability", False, {"skipped": "build failed"})
        for m in METRIC_NAMES:
            record_case(pkey, f"{pkey}_{m}", False, {"skipped": "build failed"})
    for m in METRIC_NAMES:
        record_case("pooled", f"pooled_{m}", False, {"skipped": "build failed"})
    finalize_and_exit(False)

# 3. Compile hidden grader outside candidate working directory
grader_dir = tmp_root / "grader_bin"
grader_dir.mkdir(parents=True, exist_ok=True)
grader_exe = grader_dir / "grader"
gproc = subprocess.run(
    ["g++", "-O3", "-std=c++17", f"-I{tests_dir}", str(tests_dir / "grader.cpp"), "-o", str(grader_exe)],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
    timeout=120,
)
if gproc.returncode != 0:
    print("INTERNAL GRADER BUILD ERROR:", gproc.stderr, file=sys.stderr)
    finalize_and_exit(False)

def set_child_limits():
    resource.setrlimit(resource.RLIMIT_AS, (RLIMIT_AS_BYTES, RLIMIT_AS_BYTES))
    resource.setrlimit(resource.RLIMIT_FSIZE, (RLIMIT_FSIZE_BYTES, RLIMIT_FSIZE_BYTES))

def run_candidate(in_path: Path, out_path: Path, run_subdir: Path):
    run_subdir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    try:
        with open(in_path, "rb") as fin, open(out_path, "wb") as fout:
            proc = subprocess.run(
                [str(cand_exe)],
                stdin=fin,
                stdout=fout,
                stderr=subprocess.PIPE,
                cwd=run_subdir,
                preexec_fn=set_child_limits,
                timeout=WALL_TIMEOUT_SEC,
            )
        dt = time.monotonic() - t0
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "timed_out": False,
            "wall_sec": round(dt, 3),
            "stderr_tail": proc.stderr.decode("utf-8", errors="replace")[-500:],
        }
    except subprocess.TimeoutExpired:
        dt = time.monotonic() - t0
        return {
            "ok": False,
            "returncode": -1,
            "timed_out": True,
            "wall_sec": round(dt, 3),
            "stderr_tail": "wall timeout exceeded",
        }
    except Exception as e:
        dt = time.monotonic() - t0
        return {
            "ok": False,
            "returncode": -1,
            "timed_out": False,
            "wall_sec": round(dt, 3),
            "stderr_tail": f"exception: {e}",
        }

def generate_panel_input(pid: int, out_path: Path):
    subprocess.run([str(grader_exe), "generate", str(pid), str(out_path)], check=True, timeout=60)

def score_panel_output(pid: int, cand_out: Path) -> dict:
    proc = subprocess.run(
        [str(grader_exe), "score", str(pid), str(cand_out)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
        timeout=60,
    )
    return json.loads(proc.stdout.strip())

# 4. Adversarial boundary & numerical stability stress check (panel 6: 10 edge calls)
b_in = tmp_root / "panel_6_in.txt"
b_out = tmp_root / "panel_6_out.txt"
generate_panel_input(6, b_in)
b_run = run_candidate(b_in, b_out, tmp_root / "run_boundary")
if b_run["ok"]:
    b_sc = score_panel_output(6, b_out)
    b_ok = bool(b_sc.get("ok", False)) and b_sc["residual"] <= 1e-6
    b_run["score_check"] = b_sc
else:
    b_ok = False
record_case("boundary_and_stability", "boundary_stress", b_ok, b_run)
b_in.unlink(missing_ok=True)
b_out.unlink(missing_ok=True)

# 5. Run all 6 scored panels (4,000 calls each) + fresh repeat on Translocation relay
panel_losses = {}
all_panels_valid = True

for pid, pkey, pname in PANELS:
    p_in = tmp_root / f"panel_{pid}_in.txt"
    p_out = tmp_root / f"panel_{pid}_out.txt"
    generate_panel_input(pid, p_in)
    run_info = run_candidate(p_in, p_out, tmp_root / f"run_{pid}_a")

    if run_info["ok"]:
        sc = score_panel_output(pid, p_out)
        run_ok = bool(sc.get("ok", False))
        run_info["format_ok"] = run_ok
        if not run_ok:
            run_info["format_error"] = sc.get("error", "unknown format error")
    else:
        sc = None
        run_ok = False

    record_case(pkey, f"{pkey}_run", run_ok, run_info)
    record_case(pkey, f"{pkey}_inventory", run_ok and sc["residual"] <= 1e-6, {"residual":sc["residual"]} if run_ok else {})

    # Fresh repeatability check on Translocation relay (pid == 1)
    if pid == 1:
        p_out2 = tmp_root / f"panel_{pid}_out_repeat.txt"
        run_info2 = run_candidate(p_in, p_out2, tmp_root / f"run_{pid}_b")
        if run_ok and run_info2["ok"]:
            same = (p_out.read_bytes() == p_out2.read_bytes())
            run_info2["byte_identical"] = same
            record_case(pkey, f"{pkey}_repeatability", same, run_info2)
        else:
            run_info2["byte_identical"] = False
            record_case(pkey, f"{pkey}_repeatability", False, run_info2)
        p_out2.unlink(missing_ok=True)

    if run_ok and sc is not None:
        losses = sc["losses"]
        ceils = sc["ceilings"]
        panel_losses[pid] = losses
        for k, mname in enumerate(METRIC_NAMES):
            passed = (losses[k] <= ceils[k])
            headroom = round(100.0 * (1.0 - losses[k] / ceils[k]), 2)
            record_case(pkey, f"{pkey}_{mname}", passed, {
                "loss": round(losses[k], 6),
                "ceiling": ceils[k],
                "headroom_pct": headroom,
            })
    else:
        all_panels_valid = False
        for mname in METRIC_NAMES:
            record_case(pkey, f"{pkey}_{mname}", False, {"skipped": "panel run/format failed"})

    p_in.unlink(missing_ok=True)
    p_out.unlink(missing_ok=True)

# 6. Pooled score across all 6 panels (equal weighting, zero slack)
if all_panels_valid and len(panel_losses) == 6:
    for k, mname in enumerate(METRIC_NAMES):
        pooled_val = sum(panel_losses[pid][k] for pid in range(6)) / 6.0
        ceil = POOLED_CEILINGS[k]
        passed = (pooled_val <= ceil)
        headroom = round(100.0 * (1.0 - pooled_val / ceil), 2)
        record_case("pooled", f"pooled_{mname}", passed, {
            "loss": round(pooled_val, 6),
            "ceiling": ceil,
            "headroom_pct": headroom,
        })
else:
    for mname in METRIC_NAMES:
        record_case("pooled", f"pooled_{mname}", False, {"skipped": "one or more panels failed"})

all_ok = all(c["passed"] for c in cases)
finalize_and_exit(all_ok)
PYEOF
