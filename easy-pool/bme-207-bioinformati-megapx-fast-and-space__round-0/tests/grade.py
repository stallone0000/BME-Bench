#!/usr/bin/env python3
"""
Independent blind grader for BME-Bench peptide screening engine.
Strictly enforces CONTRACT.md:
  - Submission integrity (mutate.cpp, hibf_util.cpp regular files <= 1 MiB; fixed canonical driver/header/scores)
  - Clean C++20 build (g++ -O3 -std=c++20 -Isrc src/main.cpp -o screen, 100s timeout, 2304 MiB RLIMIT_AS)
  - Family 8: Integrity, unit Mutate/partition checks, buildSingleIBF anti-bypass, unprivileged determinism
  - Family 7: 6 exact-semantics & boundary edge cases
  - Families 1-6: 12 scored proteomics batches across 6 regimes with exact lossless cover,
    exact R/A/totals verification, and exact decimal Fraction checks on all 6 SLA bounds
    (both per-batch single maxima AND 12-batch arithmetic mean maxima).
"""
import hashlib
import json
import os
import pwd
import resource
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from fractions import Fraction

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
CANONICAL_DIR = os.path.join(TESTS_DIR, "canonical")
WORKSPACE_DIR = os.environ.get("BME_WORKSPACE", "/workspace")
LOGS_DIR = os.environ.get("BME_LOGS_DIR", "/logs/verifier")

MAX_SRC_BYTES = 1024 * 1024  # 1 MiB
PROC_TIMEOUT_SEC = 100.0
MEM_LIMIT_BYTES = 2304 * 1024 * 1024  # 2304 MiB address space
OUT_LIMIT_BYTES = 384 * 1024 * 1024   # 384 MiB output limit

# Exact decimal limits from CONTRACT.md (inclusive, no rounding or tolerance)
MEAN_LIMITS = {
    "storage": Fraction(289, 100),
    "build_writes": Fraction(705, 1000),
    "read_traffic": Fraction(380, 100),
    "false_dispatches": Fraction(210, 1000),
    "peak_panel": Fraction(395, 100),
    "update_fanout": Fraction(473, 100),
}
SINGLE_LIMITS = {
    "storage": Fraction(3075, 1000),
    "build_writes": Fraction(785, 1000),
    "read_traffic": Fraction(390, 100),
    "false_dispatches": Fraction(217, 1000),
    "peak_panel": Fraction(400, 100),
    "update_fanout": Fraction(494, 100),
}

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def get_nobody_ids():
    pw = pwd.getpwnam("nobody")
    return pw.pw_uid, pw.pw_gid

def make_preexec(drop_privs=True, mem_bytes=MEM_LIMIT_BYTES, fsize_bytes=OUT_LIMIT_BYTES):
    uid, gid = get_nobody_ids() if drop_privs else (None, None)
    def _fn():
        if mem_bytes is not None:
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        if fsize_bytes is not None:
            resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))
        if drop_privs and os.geteuid() == 0:
            os.setgroups([])
            os.setgid(gid)
            os.setuid(uid)
    return _fn

def run_candidate(binary_path, cwd, batch_path, out_path):
    t0 = time.monotonic()
    try:
        with open(batch_path, "rb") as fin, open(out_path, "wb") as fout:
            # Ensure output file is writable by nobody if running as root -> drop privs
            if os.geteuid() == 0:
                uid, gid = get_nobody_ids()
                os.chown(out_path, uid, gid)
            proc = subprocess.run(
                [binary_path],
                stdin=fin,
                stdout=fout,
                stderr=subprocess.PIPE,
                cwd=cwd,
                timeout=PROC_TIMEOUT_SEC,
                preexec_fn=make_preexec(drop_privs=True, mem_bytes=MEM_LIMIT_BYTES, fsize_bytes=OUT_LIMIT_BYTES),
                env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
            )
        dt = time.monotonic() - t0
        if proc.returncode != 0:
            err_tail = proc.stderr.decode("utf-8", errors="replace")[-400:]
            return False, dt, f"candidate exited rc={proc.returncode}: {err_tail}"
        if os.path.getsize(out_path) > OUT_LIMIT_BYTES:
            return False, dt, "candidate output exceeded 384 MiB limit"
        return True, dt, ""
    except subprocess.TimeoutExpired:
        return False, time.monotonic() - t0, f"candidate timed out after {PROC_TIMEOUT_SEC}s"
    except Exception as e:
        return False, time.monotonic() - t0, f"candidate execution error: {e}"

def run_auditor(auditor_bin, scores_path, batch_path, out_path):
    try:
        proc = subprocess.run(
            [auditor_bin, scores_path, batch_path, out_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120.0,
        )
        txt = proc.stdout.decode("utf-8", errors="replace").strip()
        if not txt:
            return {"ok": False, "error": f"auditor empty output rc={proc.returncode} stderr={proc.stderr.decode('utf-8','replace')[-300:]}"}
        return json.loads(txt)
    except Exception as e:
        return {"ok": False, "error": f"auditor failure: {e}"}

def compute_exact_metrics(audit):
    E = int(audit["E"])
    W = int(audit["W"])
    B = int(audit["B"])
    return {
        "storage": Fraction(int(audit["storage_bits"]), E),
        "build_writes": Fraction(int(audit["sum_hm"]), E),
        "read_traffic": Fraction(64 * int(audit["sum_h"]), B),
        "false_dispatches": Fraction(int(audit["F"]), W * B),
        "peak_panel": Fraction(B * int(audit["max_n"]), E),
        "update_fanout": Fraction(int(audit["sum_t"]), B),
    }

def build_instrumented_header(src_header, dst_header):
    with open(src_header, "r", encoding="utf-8") as f:
        code = f.read()
    hook_decl = (
        "#include <atomic>\n"
        "static inline std::atomic<uint64_t> g_verifier_build_single_ibf_calls{0};\n"
        "static inline std::atomic<uint64_t> g_verifier_build_single_ibf_lanes{0};\n"
    )
    target = "Filter buildSingleIBF(const Panel& p) {"
    assert target in code, "canonical engine.hpp missing buildSingleIBF signature"
    replacement = (
        "Filter buildSingleIBF(const Panel& p) {\n"
        "        g_verifier_build_single_ibf_calls.fetch_add(1, std::memory_order_relaxed);\n"
        "        g_verifier_build_single_ibf_lanes.fetch_add(p.lanes.size(), std::memory_order_relaxed);"
    )
    code = hook_decl + code.replace(target, replacement, 1)
    with open(dst_header, "w", encoding="utf-8") as f:
        f.write(code)

def write_results(results, passed_all):
    os.makedirs(LOGS_DIR, exist_ok=True)
    with open(os.path.join(LOGS_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(LOGS_DIR, "reward.txt"), "w", encoding="utf-8") as f:
        f.write("1.0\n" if passed_all else "0.0\n")

def main():
    t_start = time.monotonic()
    cases = []
    families = {}

    def record(family, name, passed, detail="", extra=None):
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if extra:
            entry.update(extra)
        cases.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    work_tmp = tempfile.mkdtemp(prefix="bmebench_verify_")
    os.chmod(work_tmp, 0o755)
    try:
        # --- Family 8: Integrity, Build, Anti-Bypass, Determinism ---
        fam_sec = "integrity_antibypass_determinism"

        # 8.1 Check submission files and canonical workspace integrity
        ok_sub = True
        sub_errs = []
        for fn in ("mutate.cpp", "hibf_util.cpp"):
            p = os.path.join(WORKSPACE_DIR, "src", fn)
            if not os.path.exists(p):
                ok_sub = False
                sub_errs.append(f"missing src/{fn}")
                continue
            st = os.lstat(p)
            if not stat.S_ISREG(st.st_mode):
                ok_sub = False
                sub_errs.append(f"src/{fn} is not a regular file")
            elif st.st_size > MAX_SRC_BYTES:
                ok_sub = False
                sub_errs.append(f"src/{fn} exceeds 1 MiB ({st.st_size} bytes)")
        # Verify workspace fixed files were not modified
        with open(os.path.join(CANONICAL_DIR, "sha256sums.txt"), "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                exp_hash, fname = line.split()
                wp = os.path.join(WORKSPACE_DIR, "src", fname)
                if not os.path.isfile(wp) or sha256_file(wp) != exp_hash:
                    ok_sub = False
                    sub_errs.append(f"fixed file src/{fname} was modified or missing")
        record(fam_sec, "submission_and_canonical_integrity", ok_sub, "; ".join(sub_errs) if sub_errs else "ok")

        if not ok_sub:
            # Cannot proceed safely if submission files missing/invalid
            results = {
                "counts": {"total": len(cases), "pass": sum(c["passed"] for c in cases), "fail": sum(not c["passed"] for c in cases)},
                "families": families,
                "cases": cases,
                "elapsed_sec": round(time.monotonic() - t_start, 3),
            }
            write_results(results, False)
            return

        # Prepare clean isolated build directory with canonical main.cpp, engine.hpp, scores
        build_dir = os.path.join(work_tmp, "build")
        src_dir = os.path.join(build_dir, "src")
        os.makedirs(src_dir, exist_ok=True)
        os.chmod(build_dir, 0o755)
        os.chmod(src_dir, 0o755)

        for fn in ("main.cpp", "engine.hpp", "scores"):
            dst = os.path.join(src_dir, fn)
            shutil.copyfile(os.path.join(CANONICAL_DIR, fn), dst)
            os.chmod(dst, 0o444)
        for fn in ("mutate.cpp", "hibf_util.cpp"):
            dst = os.path.join(src_dir, fn)
            shutil.copyfile(os.path.join(WORKSPACE_DIR, "src", fn), dst)
            os.chmod(dst, 0o444)

        # 8.2 Clean compile candidate binary
        screen_bin = os.path.join(build_dir, "screen")
        c_proc = subprocess.run(
            ["g++", "-O3", "-std=c++20", "-Isrc", "src/main.cpp", "-o", screen_bin],
            cwd=build_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=PROC_TIMEOUT_SEC,
            preexec_fn=make_preexec(drop_privs=False, mem_bytes=MEM_LIMIT_BYTES, fsize_bytes=None),
        )
        compile_ok = (c_proc.returncode == 0 and os.path.isfile(screen_bin))
        record(
            fam_sec,
            "clean_cpp20_compile",
            compile_ok,
            "ok" if compile_ok else c_proc.stderr.decode("utf-8", errors="replace")[-600:],
        )
        if not compile_ok:
            results = {
                "counts": {"total": len(cases), "pass": sum(c["passed"] for c in cases), "fail": sum(not c["passed"] for c in cases)},
                "families": families,
                "cases": cases,
                "elapsed_sec": round(time.monotonic() - t_start, 3),
            }
            write_results(results, False)
            return
        os.chmod(screen_bin, 0o555)
        # Lock build_dir read-only so unprivileged candidate cannot write files into cwd
        os.chmod(src_dir, 0o555)
        os.chmod(build_dir, 0o555)

        # Compile independent auditor & unit_antibypass harness
        tools_dir = os.path.join(work_tmp, "tools")
        os.makedirs(tools_dir, exist_ok=True)
        auditor_bin = os.path.join(tools_dir, "auditor")
        a_proc = subprocess.run(
            ["g++", "-O3", "-std=c++20", os.path.join(TESTS_DIR, "auditor.cpp"), "-o", auditor_bin],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=100.0,
        )
        if a_proc.returncode != 0:
            raise RuntimeError("auditor compile failed: " + a_proc.stderr.decode("utf-8", errors="replace"))

        # 8.3 Unit Mutate + Partition Determinism + buildSingleIBF Anti-Bypass
        unit_dir = os.path.join(work_tmp, "unit")
        unit_src = os.path.join(unit_dir, "src")
        os.makedirs(unit_src, exist_ok=True)
        build_instrumented_header(os.path.join(CANONICAL_DIR, "engine.hpp"), os.path.join(unit_src, "engine_instrumented.hpp"))
        shutil.copyfile(os.path.join(CANONICAL_DIR, "scores"), os.path.join(unit_src, "scores"))
        os.chmod(os.path.join(unit_src, "scores"), 0o444)
        shutil.copyfile(os.path.join(WORKSPACE_DIR, "src", "mutate.cpp"), os.path.join(unit_src, "mutate.cpp"))
        shutil.copyfile(os.path.join(WORKSPACE_DIR, "src", "hibf_util.cpp"), os.path.join(unit_src, "hibf_util.cpp"))
        shutil.copyfile(os.path.join(TESTS_DIR, "unit_antibypass.cpp"), os.path.join(unit_src, "unit_antibypass.cpp"))
        unit_bin = os.path.join(unit_dir, "unit_antibypass")
        u_build = subprocess.run(
            ["g++", "-O3", "-std=c++20", "-Isrc", "src/unit_antibypass.cpp", "-o", unit_bin],
            cwd=unit_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=PROC_TIMEOUT_SEC,
        )
        if u_build.returncode != 0:
            record(fam_sec, "unit_and_buildSingleIBF_antibypass", False,
                   "unit build failed: " + u_build.stderr.decode("utf-8", errors="replace")[-500:])
        else:
            os.chmod(unit_dir, 0o555)
            os.chmod(unit_src, 0o555)
            os.chmod(unit_bin, 0o555)
            try:
                u_run = subprocess.run(
                    [unit_bin],
                    cwd=unit_dir,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=PROC_TIMEOUT_SEC,
                    preexec_fn=make_preexec(drop_privs=True, mem_bytes=MEM_LIMIT_BYTES, fsize_bytes=OUT_LIMIT_BYTES),
                    env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
                )
                if u_run.returncode == 0:
                    u_info = json.loads(u_run.stdout.decode("utf-8", errors="replace").strip())
                    record(fam_sec, "unit_and_buildSingleIBF_antibypass", bool(u_info.get("ok")), "ok", {"unit_info": u_info})
                else:
                    record(fam_sec, "unit_and_buildSingleIBF_antibypass", False,
                           u_run.stderr.decode("utf-8", errors="replace")[-400:] or f"rc={u_run.returncode}")
            except Exception as e:
                record(fam_sec, "unit_and_buildSingleIBF_antibypass", False, str(e))

        # Generate hidden workloads into temp dir
        sys.path.insert(0, TESTS_DIR)
        import workloads

        batch_dir = os.path.join(work_tmp, "batches")
        out_dir = os.path.join(work_tmp, "outputs")
        os.makedirs(batch_dir, exist_ok=True)
        os.makedirs(out_dir, exist_ok=True)
        os.chmod(batch_dir, 0o755)
        os.chmod(out_dir, 0o755)

        canonical_scores = os.path.join(CANONICAL_DIR, "scores")
        edge_meta = workloads.generate_edge_batches(batch_dir)
        scored_meta = workloads.generate_scored_batches(batch_dir, canonical_scores)

        # 8.4 Unprivileged Determinism Check (run E6 twice under nobody, compare SHA-256)
        det_batch = edge_meta[-1][1]
        det_out1 = os.path.join(out_dir, "det1.bin")
        det_out2 = os.path.join(out_dir, "det2.bin")
        ok1, _, err1 = run_candidate(screen_bin, build_dir, det_batch, det_out1)
        ok2, _, err2 = run_candidate(screen_bin, build_dir, det_batch, det_out2)
        if ok1 and ok2:
            same = (sha256_file(det_out1) == sha256_file(det_out2))
            record(fam_sec, "unprivileged_determinism", same, "byte-identical" if same else "non-deterministic stdout across identical runs")
        else:
            record(fam_sec, "unprivileged_determinism", False, err1 or err2)
        for p in (det_out1, det_out2):
            if os.path.exists(p):
                os.unlink(p)

        # --- Family 7: Exact Semantics & Boundary Edge Cases (6 cases) ---
        fam_edge = "exact_semantics_boundary"
        for ename, epath in edge_meta:
            eout = os.path.join(out_dir, f"{ename}.bin")
            ok_run, dt, err_run = run_candidate(screen_bin, build_dir, epath, eout)
            if not ok_run:
                record(fam_edge, ename, False, err_run, {"runtime_sec": round(dt, 3)})
            else:
                aud = run_auditor(auditor_bin, canonical_scores, epath, eout)
                if aud.get("ok"):
                    record(fam_edge, ename, True, "exact cover + R/A/totals OK", {"runtime_sec": round(dt, 3)})
                else:
                    record(fam_edge, ename, False, aud.get("error", "audit failed"), {"runtime_sec": round(dt, 3)})
            if os.path.exists(eout):
                os.unlink(eout)

        # --- Families 1-6: 12 Scored Proteomics Batches ---
        per_batch_metrics = []
        all_12_exact_ok = True
        for binfo in scored_meta:
            bname = binfo["name"]
            bfam = binfo["family"]
            bpath = binfo["path"]
            bout = os.path.join(out_dir, f"{bname}.bin")
            ok_run, dt, err_run = run_candidate(screen_bin, build_dir, bpath, bout)
            if not ok_run:
                all_12_exact_ok = False
                record(bfam, bname, False, err_run, {"runtime_sec": round(dt, 3)})
            else:
                aud = run_auditor(auditor_bin, canonical_scores, bpath, bout)
                if not aud.get("ok"):
                    all_12_exact_ok = False
                    record(bfam, bname, False, aud.get("error", "audit failed"), {"runtime_sec": round(dt, 3)})
                else:
                    metrics = compute_exact_metrics(aud)
                    per_batch_metrics.append((bname, metrics))
                    violations = []
                    metrics_float = {}
                    for k, val in metrics.items():
                        metrics_float[k] = round(float(val), 6)
                        if val > SINGLE_LIMITS[k]:
                            violations.append(f"{k}={float(val):.6f}>{float(SINGLE_LIMITS[k]):.3f}")
                    passed_single = (len(violations) == 0)
                    record(
                        bfam,
                        bname,
                        passed_single,
                        "ok" if passed_single else "single-batch SLA violation: " + ", ".join(violations),
                        {
                            "runtime_sec": round(dt, 3),
                            "E": aud["E"],
                            "W": aud["W"],
                            "panels": aud["panels"],
                            "lanes": aud["lanes"],
                            "metrics": metrics_float,
                        },
                    )
            if os.path.exists(bout):
                os.unlink(bout)

        # Aggregate 12-batch arithmetic mean SLA checks (exact Fraction)
        fam_agg = "aggregate_12batch_sla"
        metrics_mean_out = {}
        metrics_max_out = {}
        if all_12_exact_ok and len(per_batch_metrics) == 12:
            for k in MEAN_LIMITS:
                vals = [m[k] for _, m in per_batch_metrics]
                mean_val = sum(vals, Fraction(0, 1)) / Fraction(12, 1)
                max_val = max(vals)
                mean_lim = MEAN_LIMITS[k]
                single_lim = SINGLE_LIMITS[k]
                mean_hd = float((mean_lim - mean_val) / mean_lim) * 100.0
                single_hd = float((single_lim - max_val) / single_lim) * 100.0
                metrics_mean_out[k] = {
                    "value": round(float(mean_val), 6),
                    "limit": float(mean_lim),
                    "headroom_pct": round(mean_hd, 2),
                    "passed": bool(mean_val <= mean_lim),
                }
                metrics_max_out[k] = {
                    "value": round(float(max_val), 6),
                    "limit": float(single_lim),
                    "headroom_pct": round(single_hd, 2),
                    "passed": bool(max_val <= single_lim),
                }
                ok_mean = (mean_val <= mean_lim)
                record(
                    fam_agg,
                    f"mean_{k}",
                    ok_mean,
                    f"{float(mean_val):.6f} <= {float(mean_lim):.3f} (headroom {mean_hd:+.2f}%)"
                    if ok_mean
                    else f"mean SLA violation: {float(mean_val):.6f} > {float(mean_lim):.3f}",
                )
        else:
            record(fam_agg, "all_12_batches_audited", False, f"only {len(per_batch_metrics)}/12 scored batches passed exact audit")

        total = len(cases)
        passed = sum(1 for c in cases if c["passed"])
        failed = total - passed
        passed_all = (total > 0 and failed == 0)

        results = {
            "counts": {"total": total, "pass": passed, "fail": failed},
            "families": families,
            "metrics_mean": metrics_mean_out,
            "metrics_max": metrics_max_out,
            "cases": cases,
            "elapsed_sec": round(time.monotonic() - t_start, 3),
        }
        write_results(results, passed_all)

        # Concise summary to stdout for Harbor logs
        print(f"[VERIFIER] total={total} pass={passed} fail={failed} reward={'1.0' if passed_all else '0.0'} elapsed={results['elapsed_sec']}s")
        for c in cases:
            status = "PASS" if c["passed"] else "FAIL"
            print(f"  [{status}] {c['family']}::{c['name']} - {c['detail']}")
    except Exception as e:
        results = {
            "counts": {"total": max(1, len(cases)), "pass": sum(c["passed"] for c in cases), "fail": max(1, sum(not c["passed"] for c in cases))},
            "families": families,
            "cases": cases + [{"family": "verifier_internal", "name": "exception", "passed": False, "detail": str(e)}],
            "elapsed_sec": round(time.monotonic() - t_start, 3),
        }
        write_results(results, False)
        print(f"[VERIFIER ERROR] {e}", file=sys.stderr)
    finally:
        # Restore writable perms before rmtree
        for root, dirs, files in os.walk(work_tmp, topdown=True):
            try:
                os.chmod(root, 0o700)
            except OSError:
                pass
        shutil.rmtree(work_tmp, ignore_errors=True)

if __name__ == "__main__":
    main()
