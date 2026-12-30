#!/usr/bin/env python3
"""Independent streaming audit with per-regime and pooled exact cost limits."""
import hashlib
import json
import os
import pwd
import resource
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import threading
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
def limits(*values):
    return dict(zip(
        ("storage", "build_writes", "read_traffic", "false_dispatches", "quarantine_peak"),
        map(Fraction, values),
        strict=True,
    ))

MEAN_LIMITS = limits("4.29", "1.12", "14.0", "0.248", "2.03")
SINGLE_LIMITS = limits("4.38", "1.15", "14.3", "0.253", "2.08")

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

def make_preexec(drop_privs=True, mem_bytes=MEM_LIMIT_BYTES, fsize_bytes=0):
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
            return {
                "ok": False,
                "error": f"auditor empty output rc={proc.returncode} stderr={proc.stderr.decode('utf-8','replace')[-300:]}",
            }
        return json.loads(txt)
    except Exception as e:
        return {"ok": False, "error": f"auditor failure: {e}"}

def run_stream(binary, cwd, steps, out_dir, auditor, scores):
    """Send one release at a time, read committed layout before releasing queries, and audit every epoch."""
    start = time.monotonic()
    history, fingerprints = [], []
    prior, debt = {}, 0
    written = 0
    with subprocess.Popen(
        [binary],
        cwd=cwd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        preexec_fn=make_preexec(drop_privs=True, mem_bytes=MEM_LIMIT_BYTES, fsize_bytes=0),
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
    ) as proc:
        timer = threading.Timer(PROC_TIMEOUT_SEC, proc.kill)
        timer.start()
        try:
            for e, (path, header, tail) in enumerate(steps):
                with open(path, "r", encoding="utf-8") as f:
                    B, Q, _ = map(int, f.readline().split())
                proc.stdin.write(header)
                proc.stdin.flush()
                buf = bytearray()

                def take(n):
                    nonlocal written
                    written += n
                    if written > OUT_LIMIT_BYTES:
                        raise ValueError("stream output limit exceeded")
                    chunk = proc.stdout.read(n)
                    if len(chunk) != n:
                        raise ValueError("truncated output or timeout")
                    buf.extend(chunk)
                    return chunk

                def count(upper):
                    x, = struct.unpack("<I", take(4))
                    if not 1 <= x <= upper:
                        raise ValueError(f"invalid field {x} outside 1..{upper}")
                    return x

                active = {}
                for _ in range(count(128)):
                    off = len(buf)
                    bits = count(2000000) * 64
                    count(5)
                    for _ in range(count(64)):
                        t = count(B)
                        take(4 * t)
                        bits += 64 + 16 * t
                        take(4 * count(3200000))
                    panel_img = bytes(buf[off:])
                    if panel_img in active:
                        raise ValueError("duplicate panel image within epoch")
                    active[panel_img] = bits
                commit = hashlib.sha256(buf).hexdigest()

                # Layout committed & flushed before observations are sent
                proc.stdin.write(tail)
                proc.stdin.flush()
                take(4 * (B * Q + B + Q))

                out = os.path.join(out_dir, "frame.bin")
                with open(out, "wb") as f:
                    f.write(buf)
                aud = run_auditor(auditor, scores, path, out)
                os.unlink(out)
                if not aud.get("ok"):
                    raise ValueError(aud.get("error", "audit failed"))
                if sum(active.values()) != aud["storage_bits"]:
                    raise ValueError("panel accounting mismatch")

                retired = sum(bits for panel, bits in prior.items() if panel not in active)
                aud["layout_digest"] = commit
                aud["retired"] = retired
                aud["quarantine"] = retired + debt
                prior, debt = active, retired
                fingerprints.append(hashlib.sha256(buf).hexdigest())
                history.append(aud)

            proc.stdin.close()
            if proc.stdout.read(1) or proc.wait() != 0:
                raise ValueError("trailing bytes, timeout or nonzero exit")
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    return history, fingerprints, round(time.monotonic() - start, 3)

def trace_cost(history):
    n = len(history)
    def avg(key, den):
        return sum(Fraction(x[key], x[den]) for x in history) / n
    return {
        "storage": avg("storage_bits", "E"),
        "build_writes": avg("sum_hm", "E"),
        "read_traffic": 64 * avg("sum_h", "B"),
        "false_dispatches": sum(Fraction(x["F"], x["W"] * x["B"]) for x in history) / n,
        "quarantine_peak": max(Fraction(x["quarantine"], x["E"]) for x in history),
    }

def build_instrumented_header(src_header, dst_header):
    with open(src_header, "r", encoding="utf-8") as f:
        code = f.read()
    hook_decl = (
        "#include <cstdint>\n"
        "#include <tuple>\n"
        "#include <vector>\n"
        "static inline std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> g_verifier_built_panels;\n"
        "static inline bool g_verifier_inject_collision = false;\n"
        "static inline uint32_t g_verifier_inject_key = 0;\n"
        "static inline void g_verifier_reset_hooks() {\n"
        "    g_verifier_built_panels.clear();\n"
        "    g_verifier_inject_collision = false;\n"
        "    g_verifier_inject_key = 0;\n"
        "}\n"
    )
    target = (
        "    Filter buildSingleIBF(const Panel& p) {\n"
        "        Filter ibf(p);\n"
        "        uint64_t userBinID = 0;\n"
        "        for (const auto& userBin : p.lanes){\n"
        "            for (const auto& hashValue : userBin.words){\n"
        "                ibf.emplace(hashValue, userBinID);\n"
        "            }\n"
        "            userBinID += 1;\n"
        "        }\n"
        "        return ibf;\n"
        "    }"
    )
    assert target in code, "canonical engine.hpp missing expected buildSingleIBF body"
    replacement = (
        "    Filter buildSingleIBF(const Panel& p) {\n"
        "        g_verifier_built_panels.emplace_back(p.rows, p.hashes, static_cast<uint32_t>(p.lanes.size()));\n"
        "        Filter ibf(p);\n"
        "        uint64_t userBinID = 0;\n"
        "        for (const auto& userBin : p.lanes){\n"
        "            for (const auto& hashValue : userBin.words){\n"
        "                ibf.emplace(hashValue, userBinID);\n"
        "            }\n"
        "            userBinID += 1;\n"
        "        }\n"
        "        if (g_verifier_inject_collision) {\n"
        "            uint64_t all_lanes = (p.lanes.size() == 64) ? ~0ULL : ((1ULL << p.lanes.size()) - 1ULL);\n"
        "            for (unsigned i = 0; i < p.hashes; ++i) {\n"
        "                ibf.data[ibf.row(g_verifier_inject_key, i)] |= all_lanes;\n"
        "            }\n"
        "        }\n"
        "        return ibf;\n"
        "    }"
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
        fam_sec = "integrity_antibypass_determinism"

        # 1. Submission & fixed-file integrity check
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
            results = {
                "counts": {"total": len(cases), "pass": sum(c["passed"] for c in cases), "fail": sum(not c["passed"] for c in cases)},
                "families": families,
                "cases": cases,
                "elapsed_sec": round(time.monotonic() - t_start, 3),
            }
            write_results(results, False)
            return

        # 2. Clean isolated build with canonical driver/engine/scores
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
        os.chmod(src_dir, 0o555)
        os.chmod(build_dir, 0o555)

        # 3. Compile independent auditor & direct unit/anti-bypass harness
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
                    preexec_fn=make_preexec(drop_privs=True, mem_bytes=MEM_LIMIT_BYTES, fsize_bytes=0),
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

        # 4. Generate hidden workloads (strictly private to verifier uid)
        sys.path.insert(0, TESTS_DIR)
        import workloads

        batch_dir = os.path.join(work_tmp, "batches")
        out_dir = os.path.join(work_tmp, "outputs")
        os.makedirs(batch_dir, exist_ok=True)
        os.makedirs(out_dir, exist_ok=True)
        os.chmod(batch_dir, 0o700)
        os.chmod(out_dir, 0o700)

        canonical_scores = os.path.join(CANONICAL_DIR, "scores")

        def evaluate(steps):
            return run_stream(screen_bin, build_dir, steps, out_dir, auditor_bin, canonical_scores)

        # 5. Edge & lifecycle streams + multi-epoch determinism & observation-independence checks
        for name, steps in workloads.edge_streams(batch_dir):
            try:
                original, digest, dt = evaluate(steps)
                record("exact_semantics_boundary", name, True, "exact", {"runtime_sec": dt})
                if name in ("E7_duplicate_expiry_and_reentry", "E8_cross64_consecutive_refresh"):
                    _, digest2, _ = evaluate(steps)
                    record(fam_sec, f"unprivileged_determinism_{name}", digest == digest2, "stream replay")
                    alternate = []
                    for idx_e, (path, header, _tail) in enumerate(steps):
                        with open(path, "r", encoding="utf-8") as f:
                            B, _Q, L = map(int, f.readline().split())
                            refs = [f.readline().strip() for _ in range(B)]
                        alt_path = os.path.join(batch_dir, f"alt_{name}_{idx_e}.in")
                        workloads.write_batch(alt_path, B, L, refs, [(75, "YYYYY"), (90, "AAAAA"), (80, "CCCCC")])
                        alternate.append((alt_path, header, b"3\n75 YYYYY\n90 AAAAA\n80 CCCCC\n"))
                    changed, _, _ = evaluate(alternate)
                    independent = all(
                        x["layout_digest"] == y["layout_digest"]
                        for x, y in zip(original, changed, strict=True)
                    )
                    record(fam_sec, f"reference_only_layouts_{name}", independent, "alternate observations")
            except Exception as exc:
                record("exact_semantics_boundary", name, False, str(exc))

        # 6. Six independent scored 5-epoch regimes
        per_trace = []
        offset = int(os.getenv("TRACE_OFFSET", "0"))
        for name, steps in workloads.generate_scored_batches(batch_dir, canonical_scores, offset):
            try:
                hist, digests, dt = evaluate(steps)
            except Exception as exc:
                record(name, "full_stream", False, str(exc))
                continue
            costs = trace_cost(hist)
            per_trace.append(costs)
            bad = [k for k, v in costs.items() if v > SINGLE_LIMITS[k]]
            record(
                name,
                "full_stream",
                not bad,
                ", ".join(bad) or "exact and within limits",
                {
                    "metrics": {k: float(x) for k, x in costs.items()},
                    "epochs": hist,
                    "digests": digests,
                    "runtime_sec": dt,
                },
            )

        metrics_mean_out = {}
        metrics_max_out = {}
        if len(per_trace) != 6:
            record("pooled", "streams_complete", False, f"audited {len(per_trace)}/6")
        else:
            for k in MEAN_LIMITS:
                values = [x[k] for x in per_trace]
                for table, limit, value in (
                    (metrics_max_out, SINGLE_LIMITS[k], max(values)),
                    (metrics_mean_out, MEAN_LIMITS[k], sum(values) / 6),
                ):
                    table[k] = dict(
                        value=float(value),
                        limit=float(limit),
                        headroom_pct=float(100 * (1 - value / limit)),
                        passed=value <= limit,
                    )
                record(
                    "pooled",
                    k,
                    metrics_mean_out[k]["passed"],
                    f"mean {float(sum(values)/6):.6f} / {float(MEAN_LIMITS[k])}, max {float(max(values)):.6f} / {float(SINGLE_LIMITS[k])}",
                )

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
        for root, dirs, files in os.walk(work_tmp, topdown=True):
            try:
                os.chmod(root, 0o700)
            except OSError:
                pass
        shutil.rmtree(work_tmp, ignore_errors=True)

if __name__ == "__main__":
    main()
