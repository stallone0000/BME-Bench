#!/usr/bin/env python3
"""Independent blind verifier for streaming multi-tile PairHMM."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from gen_workloads import REGIME_NAMES, generate_all

WORKSPACE = Path(os.environ.get("VERIFIER_WORKSPACE", "/workspace"))
TESTS_DIR = Path(__file__).resolve().parent
LOGS_DIR = Path(os.environ.get("VERIFIER_LOGS_DIR", "/logs/verifier"))

SOURCE_FILES = [
    "main.cu",
    "types.hpp",
    "utility_kernels.cuh",
    "pairhmm_kernels.cuh",
    "tuningconfigs.hpp",
]

MAX_FILE_BYTES = 1024 * 1024  # 1 MiB
BUILD_TIMEOUT_SEC = 240
ENGINE_TIMEOUT_SEC = 120
MEM_LIMIT_KIB = 3_145_728  # 3 GiB

# Exact integer numerator/10000 ceilings from CONTRACT.md (inclusive)
POOLED_CEIL_BPS = {"L": 1040, "R": 1040, "M": 2220, "S": 480, "W": 260, "C": 615}
REGIME_CEIL_BPS = {"L": 1070, "R": 1070, "M": 2260, "S": 520, "W": 302, "C": 625}

FORBIDDEN_PATTERNS = [
    (r"#\s*include\s*[<\"].*(fstream|filesystem|unistd|sys/|dlfcn|socket|netdb|arpa/|/|\.\.)", "forbidden_include"),
    (r"#\s*define\s+(align_partition|join|convert_DNA|copy_cache_boundaries|run_stream|main|cPH2PR|Buffer|Index|StreamMeta)\b", "forbidden_macro_override"),
    (r"#\s*undef\b", "forbidden_undef"),
    (r"\b(fopen|freopen|popen|ifstream|ofstream|fstream|std::filesystem|dlopen|dlsym|getenv|system|execv|execl|execve|fork|cudaMemcpy|cudaMalloc|cudaFree)\s*\(", "forbidden_call"),
    (r"__attribute__\s*\(\s*\(\s*(constructor|destructor)", "forbidden_ctor_attr"),
    (r"\batexit\s*\(", "forbidden_atexit"),
    (r"(/tests/|/logs/|/proc/)", "forbidden_path_literal"),
]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def check_source_integrity(work_dir: Path, build_dir: Path) -> tuple[bool, list[str], dict]:
    errors = []
    details = {}
    fixed_spec = json.loads((TESTS_DIR / "fixed_hashes.json").read_text())

    for fn in SOURCE_FILES:
        p = work_dir / fn
        if not p.exists() or p.is_symlink() or not p.is_file():
            errors.append(f"missing_or_nonregular:{fn}")
            continue
        raw = p.read_bytes()
        if len(raw) > MAX_FILE_BYTES:
            errors.append(f"exceeds_1MiB:{fn}:{len(raw)}")
            continue
        if b"\x00" in raw:
            errors.append(f"binary_nul_byte:{fn}")
            continue
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            errors.append(f"non_utf8:{fn}")
            continue
        shutil.copyfile(p, build_dir / fn)

    if errors:
        return False, errors, details

    # Verify completely fixed files
    for fn, expected_hash in fixed_spec["fixed_files"].items():
        got_hash = sha256_bytes((build_dir / fn).read_bytes())
        if got_hash != expected_hash:
            errors.append(f"modified_fixed_file:{fn}")

    # Verify segmented files and audit editable interiors
    for fn, spec in fixed_spec["segmented_files"].items():
        raw = (build_dir / fn).read_bytes()
        markers = spec["markers"]
        seg_hashes = spec["segment_hashes"]
        pos = 0
        interiors = []
        ok_struct = True
        for idx, mk in enumerate(markers):
            mb = mk["begin"].encode("utf-8")
            me = mk["end"].encode("utf-8")
            b_idx = raw.find(mb, pos)
            if b_idx < 0:
                errors.append(f"missing_begin_marker:{fn}:{idx}")
                ok_struct = False
                break
            seg = raw[pos:b_idx + len(mb)]
            if sha256_bytes(seg) != seg_hashes[idx]:
                errors.append(f"modified_fixed_segment:{fn}:{idx}")
                ok_struct = False
                break
            int_start = b_idx + len(mb)
            e_idx = raw.find(me, int_start)
            if e_idx < 0:
                errors.append(f"missing_end_marker:{fn}:{idx}")
                ok_struct = False
                break
            interiors.append(raw[int_start:e_idx].decode("utf-8"))
            pos = e_idx
        if ok_struct:
            tail = raw[pos:]
            if sha256_bytes(tail) != seg_hashes[-1]:
                errors.append(f"modified_fixed_tail:{fn}")
        details[fn] = {"editable_regions": len(interiors), "editable_bytes": [len(x) for x in interiors]}
        for r_i, code in enumerate(interiors):
            # Strip C++ single-line/block comments lightly only for non-preprocessor checks?
            # Check raw code for forbidden directives/calls to prevent bypass tricks.
            for pat, tag in FORBIDDEN_PATTERNS:
                if re.search(pat, code):
                    errors.append(f"anti_bypass:{fn}:region{r_i}:{tag}")

    return len(errors) == 0, errors, details


def read_vmhwm_kib(pid: int) -> int:
    try:
        txt = Path(f"/proc/{pid}/status").read_text()
        for line in txt.splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1])
    except Exception:
        pass
    return 0


def query_gpu_mem_kib(pid: int) -> int:
    try:
        cp = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2,
        )
        if cp.returncode != 0:
            return 0
        total_mib = 0
        for line in cp.stdout.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 2:
                try:
                    p = int(parts[0])
                    mem = int(float(parts[1]))
                    if p == pid:
                        total_mib += mem
                except ValueError:
                    continue
        return total_mib * 1024
    except Exception:
        return 0


def run_engine_monitored(engine_bin: Path, in_path: Path, out_path: Path,
                         timeout_sec: int = ENGINE_TIMEOUT_SEC) -> dict:
    t0 = time.monotonic()
    proc = subprocess.Popen(
        [str(engine_bin), str(in_path), str(out_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    max_vmhwm = 0
    max_gpu = 0
    stop_evt = threading.Event()

    def poll_mem():
        nonlocal max_vmhwm, max_gpu
        tick = 0
        while not stop_evt.is_set():
            v = read_vmhwm_kib(proc.pid)
            if v > max_vmhwm:
                max_vmhwm = v
            if tick % 10 == 0:
                g = query_gpu_mem_kib(proc.pid)
                if g > max_gpu:
                    max_gpu = g
            tick += 1
            stop_evt.wait(0.04)

    mon = threading.Thread(target=poll_mem, daemon=True)
    mon.start()
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        stdout, stderr = proc.communicate()
    finally:
        stop_evt.set()
        mon.join(timeout=2.0)

    elapsed = time.monotonic() - t0
    return {
        "returncode": proc.returncode,
        "timed_out": timed_out,
        "elapsed_sec": round(elapsed, 4),
        "stdout": stdout,
        "stderr": stderr,
        "max_vmhwm_kib": max_vmhwm,
        "max_gpu_kib": max_gpu,
        "combined_mem_kib": max_vmhwm + max_gpu,
        "cuda_device_seen": ("CUDA device " in stderr),
    }


def eval_ratio_checks(agg: dict, ceil_bps: dict) -> tuple[bool, dict]:
    N = agg["N"]
    F = agg["F"]
    G = agg["G"]
    U_miss = agg["U_miss"]
    V = agg["V"]
    S_tot = agg["S_tot"]
    W_tot = agg["W_tot"]
    C_tot = agg["C_tot"]
    FG = F + G

    # Exact integer cross-multiplication (inclusive ceilings)
    specs = {
        "L": (F, N),
        "R": (G, N),
        "M": (U_miss, 2 * V),
        "S": (S_tot, N),
        "W": (W_tot, FG),
        "C": (C_tot, 2 * V),
    }
    res = {}
    all_ok = True
    for k, (num, den) in specs.items():
        ceil = ceil_bps[k]
        ok = (num * 10000 <= den * ceil)
        val = (num / den) if den > 0 else 0.0
        headroom = (1.0 - (val / (ceil / 10000.0))) if ceil > 0 else 0.0
        res[k] = {
            "num": num,
            "den": den,
            "value": round(val, 6),
            "ceiling": ceil / 10000.0,
            "headroom_pct": round(headroom * 100.0, 2),
            "pass": ok,
        }
        if not ok:
            all_ok = False
    return all_ok, res


def main() -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    cases = []
    families = {}

    def record_case(family: str, name: str, passed: bool, detail: dict):
        cases.append({"family": family, "name": name, "pass": passed, "detail": detail})
        fam = families.setdefault(family, {"pass": 0, "fail": 0, "status": "pass"})
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["status"] = "fail"

    def finalize():
        total = len(cases)
        n_pass = sum(1 for c in cases if c["pass"])
        n_fail = total - n_pass
        reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
        summary = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "reward": reward,
            "families": families,
            "cases": cases,
        }
        (LOGS_DIR / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
        (LOGS_DIR / "reward.txt").write_text(f"{reward:.1f}\n")
        print(f"VERIFIER SUMMARY: pass={n_pass}/{total} fail={n_fail} reward={reward:.1f}")
        return 0

    with tempfile.TemporaryDirectory(prefix="bmebench_b136_") as tmp_str:
        tmp = Path(tmp_str)
        build_dir = tmp / "build"
        workloads_dir = tmp / "workloads"
        out_dir = tmp / "outputs"
        build_dir.mkdir()
        out_dir.mkdir()

        # 1. Source integrity & anti-bypass
        src_ok, src_errs, src_det = check_source_integrity(WORKSPACE, build_dir)
        record_case("F01_source_and_build", "source_integrity_and_antibypass", src_ok,
                    {"errors": src_errs, "details": src_det})
        if not src_ok:
            return finalize()

        # 2. Build engine & CPU reference
        t_b0 = time.monotonic()
        try:
            bcp = subprocess.run(
                ["nvcc", "-std=c++17", "-O3", "-arch=sm_121", "--extended-lambda", "main.cu", "-o", "engine"],
                cwd=build_dir, capture_output=True, text=True, timeout=BUILD_TIMEOUT_SEC,
            )
            build_ok = (bcp.returncode == 0 and (build_dir / "engine").is_file())
            build_det = {
                "returncode": bcp.returncode,
                "elapsed_sec": round(time.monotonic() - t_b0, 3),
                "stderr_tail": bcp.stderr[-1500:],
            }
        except subprocess.TimeoutExpired:
            build_ok = False
            build_det = {"error": "nvcc_timeout"}
        record_case("F01_source_and_build", "nvcc_clean_build", build_ok, build_det)
        if not build_ok:
            return finalize()

        ref_bin = tmp / "ref_cpu"
        rcp = subprocess.run(
            ["g++", "-std=c++17", "-O3", "-fopenmp", str(TESTS_DIR / "ref_cpu.cpp"), "-o", str(ref_bin)],
            capture_output=True, text=True, timeout=60,
        )
        if rcp.returncode != 0:
            record_case("F01_source_and_build", "internal_ref_compile", False, {"stderr": rcp.stderr[-1000:]})
            return finalize()
        stcp = subprocess.run([str(ref_bin), "--self-test"], capture_output=True, text=True, timeout=30)
        if stcp.returncode != 0:
            record_case("F01_source_and_build", "internal_ref_selftest", False, {"stderr": stcp.stderr[-1000:]})
            return finalize()

        # Generate all hidden workloads freshly
        generate_all(workloads_dir)
        engine_bin = build_dir / "engine"

        # 3. Adversarial edge-case, tile-seam, underflow, N-base, duplicate, K_cap=1/96 suite
        edge_run = run_engine_monitored(engine_bin, workloads_dir / "stress_edge.in", out_dir / "stress_edge.bin", 60)
        edge_exec_ok = (not edge_run["timed_out"] and edge_run["returncode"] == 0 and edge_run["cuda_device_seen"])
        edge_verify_ok = False
        edge_detail = {"run": {k: v for k, v in edge_run.items() if k not in ("stdout", "stderr")},
                       "stderr_tail": edge_run["stderr"][-400:]}
        if edge_exec_ok:
            vcp = subprocess.run(
                [str(ref_bin), str(workloads_dir / "stress_edge.in"),
                 str(out_dir / "stress_edge.bin"), str(out_dir / "stress_edge.json")],
                capture_output=True, text=True, timeout=120,
            )
            if vcp.returncode == 0:
                edge_verify_ok = True
                edge_json = json.loads((out_dir / "stress_edge.json").read_text())
                edge_detail["streams"] = len(edge_json["streams"])
                edge_detail["min_exp_seen"] = min(s["min_exp_seen"] for s in edge_json["streams"])
                edge_detail["max_var_ext_seen"] = max(s["max_var_ext_seen"] for s in edge_json["streams"])
                edge_detail["checked_boundaries"] = sum(s["checked_boundaries"] for s in edge_json["streams"])
                edge_detail["checked_answers"] = sum(s["checked_answers"] for s in edge_json["streams"])
            else:
                edge_detail["verify_stderr"] = vcp.stderr[-800:]
        record_case("F02_adversarial_edge_and_underflow", "edge_underflow_seam_N_dups",
                    edge_exec_ok and edge_verify_ok, edge_detail)

        # 4. Active zero-lookahead causality & stream-isolation check
        causal_ok = True
        causal_det = {}
        try:
            for tag in ("causal_a", "causal_b", "order_ab", "order_ba"):
                rr = run_engine_monitored(engine_bin, workloads_dir / f"{tag}.in", out_dir / f"{tag}.bin", 60)
                if rr["timed_out"] or rr["returncode"] != 0 or not rr["cuda_device_seen"]:
                    causal_ok = False
                    causal_det[tag] = {"exec_failed": True, "rc": rr["returncode"], "stderr": rr["stderr"][-300:]}
                    break
                vcp = subprocess.run(
                    [str(ref_bin), "--dump-plans", str(workloads_dir / f"{tag}.in"),
                     str(out_dir / f"{tag}.bin"), str(out_dir / f"{tag}.json")],
                    capture_output=True, text=True, timeout=120,
                )
                if vcp.returncode != 0:
                    causal_ok = False
                    causal_det[tag] = {"verify_failed": True, "stderr": vcp.stderr[-400:]}
                    break
            if causal_ok:
                pa = json.loads((out_dir / "causal_a.json").read_text())["streams"][0]["plan_epochs"]
                pb = json.loads((out_dir / "causal_b.json").read_text())["streams"][0]["plan_epochs"]
                # Epochs 0, 1, 2 MUST be bit-for-bit identical even though epoch 3 changed completely!
                zero_lookahead = (pa[:3] == pb[:3])
                pab = json.loads((out_dir / "order_ab.json").read_text())["streams"]
                pba = json.loads((out_dir / "order_ba.json").read_text())["streams"]
                # Stream A in [A,B] must match Stream A in [B,A], and Stream B in [A,B] must match Stream B in [B,A]!
                stream_isolated = (pab[0]["plan_epochs"] == pba[1]["plan_epochs"] and
                                   pab[1]["plan_epochs"] == pba[0]["plan_epochs"])
                causal_ok = zero_lookahead and stream_isolated
                causal_det = {"zero_lookahead": zero_lookahead, "stream_isolated": stream_isolated}
        except Exception as exc:
            causal_ok = False
            causal_det = {"exception": str(exc)}
        record_case("F03_causality_and_stream_isolation", "zero_lookahead_and_stream_isolation",
                    causal_ok, causal_det)

        # 5. Full 12-regime (24-stream, 168-epoch) causal streaming execution & memory/time check
        main_run = run_engine_monitored(engine_bin, workloads_dir / "suite12.in", out_dir / "suite12.bin",
                                        ENGINE_TIMEOUT_SEC)
        mem_ok = (main_run["combined_mem_kib"] <= MEM_LIMIT_KIB)
        time_ok = (not main_run["timed_out"] and main_run["elapsed_sec"] <= ENGINE_TIMEOUT_SEC)
        exec_ok = (main_run["returncode"] == 0 and main_run["cuda_device_seen"])
        record_case("F04_memory_and_runtime_budget", "gpu_exec_runtime_and_3GiB_memory",
                    exec_ok and time_ok and mem_ok, {
                        "returncode": main_run["returncode"],
                        "timed_out": main_run["timed_out"],
                        "elapsed_sec": main_run["elapsed_sec"],
                        "cuda_device_seen": main_run["cuda_device_seen"],
                        "max_vmhwm_kib": main_run["max_vmhwm_kib"],
                        "max_gpu_kib": main_run["max_gpu_kib"],
                        "combined_mem_kib": main_run["combined_mem_kib"],
                        "mem_limit_kib": MEM_LIMIT_KIB,
                        "stderr_tail": main_run["stderr"][-400:],
                    })

        if not (exec_ok and time_ok):
            return finalize()

        # 6. Full numerical + cache-integrity + 6-metric verification of all 12 regimes & pooled
        vcp = subprocess.run(
            [str(ref_bin), str(workloads_dir / "suite12.in"),
             str(out_dir / "suite12.bin"), str(out_dir / "suite12.json")],
            capture_output=True, text=True, timeout=240,
        )
        if vcp.returncode != 0:
            record_case("F05_suite12_numerical", "all_miss_boundaries_and_complete_answers", False,
                        {"stderr": vcp.stderr[-1200:]})
            return finalize()

        s12 = json.loads((out_dir / "suite12.json").read_text())["streams"]
        assert len(s12) == 24, f"Expected 24 streams, got {len(s12)}"
        record_case("F05_suite12_numerical", "all_miss_boundaries_and_complete_answers", True, {
            "streams": len(s12),
            "checked_boundaries": sum(x["checked_boundaries"] for x in s12),
            "checked_answers": sum(x["checked_answers"] for x in s12),
            "min_exp_seen": min(x["min_exp_seen"] for x in s12),
            "max_var_ext_seen": max(x["max_var_ext_seen"] for x in s12),
            "max_ans_err": [max(x["max_ans_err"][k] for x in s12) for k in range(4)],
        })

        pooled = {k: 0 for k in ("N", "F", "G", "U_miss", "V", "S_tot", "W_tot", "C_tot")}
        for r_idx in range(12):
            r_agg = {k: 0 for k in pooled}
            for rep in range(2):
                st = s12[r_idx * 2 + rep]
                for k in pooled:
                    r_agg[k] += st[k]
                    pooled[k] += st[k]
            r_ok, r_metrics = eval_ratio_checks(r_agg, REGIME_CEIL_BPS)
            record_case(f"F{6 + r_idx:02d}_{REGIME_NAMES[r_idx]}", f"regime_{r_idx + 1:02d}_slas",
                        r_ok, {"metrics": r_metrics})

        p_ok, p_metrics = eval_ratio_checks(pooled, POOLED_CEIL_BPS)
        record_case("F18_pooled_suite_slas", "pooled_6_metric_slas", p_ok, {"metrics": p_metrics})

    return finalize()


if __name__ == "__main__":
    sys.exit(main())
