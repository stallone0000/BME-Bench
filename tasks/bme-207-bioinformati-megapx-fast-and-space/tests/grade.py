#!/usr/bin/env python3
"""Independent adversarial grader for live peptide screening (CONTRACT.md)."""
from fractions import Fraction
import hashlib
import json
import os
import resource
import shutil
import stat
import subprocess
import sys
import tempfile
import time

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.environ.get("BME_WORKSPACE", "/workspace")
LOG_DIR = os.environ.get("BME_VERIFIER_LOG_DIR", "/logs/verifier")

MAX_SRC_BYTES = 1048576
RLIMIT_AS_BYTES = 2304 * 1024 * 1024
WALL_TIMEOUT_SEC = 100

# Exact inclusive decimal ceilings from CONTRACT.md
LIMITS = {
    "active_storage":   {"mean": Fraction("4.56"),  "regime": Fraction("4.775")},
    "build_writes":     {"mean": Fraction("1.17"),  "regime": Fraction("1.218")},
    "read_traffic":     {"mean": Fraction("20.05"), "regime": Fraction("20.95")},
    "false_dispatches": {"mean": Fraction("0.295"), "regime": Fraction("0.306")},
    "quarantine_peak":  {"mean": Fraction("1.555"), "regime": Fraction("1.630")},
    "transfer":         {"mean": Fraction("0.540"), "regime": Fraction("0.565")},
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_preexec(drop_privs: bool, set_as: bool):
    def _preexec():
        if set_as:
            resource.setrlimit(resource.RLIMIT_AS, (RLIMIT_AS_BYTES, RLIMIT_AS_BYTES))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if drop_privs and os.geteuid() == 0:
            os.setgroups([])
            os.setgid(65534)
            os.setuid(65534)
    return _preexec


def run_cmd(cmd, cwd=None, timeout=WALL_TIMEOUT_SEC, drop_privs=False, set_as=False):
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            preexec_fn=make_preexec(drop_privs, set_as),
            text=True,
        )
        return proc.returncode, proc.stdout, proc.stderr, time.monotonic() - t0, False
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return -1, out, err, time.monotonic() - t0, True


def compute_regime_metrics(audit_json: dict):
    B = int(audit_json["B"])
    epochs = audit_json["epochs"]
    assert len(epochs) == 5, f"expected 5 epochs, got {len(epochs)}"

    act_vals = []
    wrt_vals = []
    rd_vals = []
    fd_vals = []
    q_vals = []
    tr_vals = []

    for e, ep in enumerate(epochs):
        E = int(ep["E"])
        W = int(ep["W"])
        act_vals.append(Fraction(int(ep["active_bits"]), E))
        wrt_vals.append(Fraction(int(ep["build_writes"]), E))
        rd_vals.append(Fraction(192 * int(ep["max_H"]), B))
        fd_vals.append(Fraction(int(ep["F"]), W * B))
        q_vals.append(Fraction(3 * int(ep["max_G"]), E))
        if e >= 1:
            tr_vals.append(Fraction(3 * int(ep["max_V"]), E))

    return {
        "active_storage":   sum(act_vals, Fraction(0)) / 5,
        "build_writes":     sum(wrt_vals, Fraction(0)) / 5,
        "read_traffic":     sum(rd_vals, Fraction(0)) / 5,
        "false_dispatches": sum(fd_vals, Fraction(0)) / 5,
        "quarantine_peak":  max(q_vals),
        "transfer":         sum(tr_vals, Fraction(0)) / 4,
    }


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    t_all = time.monotonic()

    cases = []
    families = {}
    summary_metrics = {}

    def record(family: str, name: str, passed: bool, detail: str = "ok", extra: dict = None):
        item = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if extra:
            item.update(extra)
        cases.append(item)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    def finalize_and_write():
        total = len(cases)
        passed = sum(1 for c in cases if c["passed"])
        failed = total - passed
        reward = 1.0 if (total > 0 and failed == 0) else 0.0
        payload = {
            "counts": {"total": total, "pass": passed, "fail": failed},
            "reward": reward,
            "elapsed_sec": round(time.monotonic() - t_all, 3),
            "families": families,
            "metrics": summary_metrics,
            "cases": cases,
        }
        with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as f:
            f.write(f"{reward:.1f}\n")
        return reward

    work_root = tempfile.mkdtemp(prefix="bme207-verify-")
    os.chmod(work_root, 0o755)
    try:
        # ------------------------------------------------------------------
        # Family 1: integrity_and_build
        # ------------------------------------------------------------------
        canon_dir = os.path.join(TESTS_DIR, "canonical")
        expected_hashes = {}
        with open(os.path.join(canon_dir, "sha256sums.txt"), "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2:
                    expected_hashes[parts[1]] = parts[0]

        # 1a. Check fixed workspace files are untouched
        fixed_ok = True
        fixed_err = []
        for fname, exp_sha in expected_hashes.items():
            fpath = os.path.join(WORKSPACE_DIR, "src", fname)
            if not os.path.isfile(fpath) or os.path.islink(fpath):
                fixed_ok = False
                fixed_err.append(f"missing or symlink: src/{fname}")
            elif sha256_file(fpath) != exp_sha:
                fixed_ok = False
                fixed_err.append(f"modified fixed file: src/{fname}")
        record("integrity_and_build", "fixed_files_integrity", fixed_ok,
               "ok" if fixed_ok else "; ".join(fixed_err))

        # 1b. Check submitted files are regular files <= 1 MiB
        sub_ok = True
        sub_err = []
        for fname in ("mutate.cpp", "hibf_util.cpp"):
            fpath = os.path.join(WORKSPACE_DIR, "src", fname)
            try:
                st = os.lstat(fpath)
                if not stat.S_ISREG(st.st_mode):
                    sub_ok = False
                    sub_err.append(f"src/{fname} is not a regular file")
                elif st.st_size > MAX_SRC_BYTES:
                    sub_ok = False
                    sub_err.append(f"src/{fname} size {st.st_size} > {MAX_SRC_BYTES}")
            except OSError as exc:
                sub_ok = False
                sub_err.append(f"cannot stat src/{fname}: {exc}")
        record("integrity_and_build", "submission_files_valid", sub_ok,
               "ok" if sub_ok else "; ".join(sub_err))

        if not (fixed_ok and sub_ok):
            finalize_and_write()
            return

        # 1c. Clean isolated build of candidate binary (canonical main/engine/scores + submitted mutate/hibf_util)
        build_dir = os.path.join(work_root, "build")
        build_src = os.path.join(build_dir, "src")
        os.makedirs(build_src, exist_ok=True)
        for fname in ("engine.hpp", "main.cpp", "scores"):
            shutil.copyfile(os.path.join(canon_dir, fname), os.path.join(build_src, fname))
        for fname in ("mutate.cpp", "hibf_util.cpp"):
            shutil.copyfile(os.path.join(WORKSPACE_DIR, "src", fname), os.path.join(build_src, fname))

        rc, out, err, dt, timed_out = run_cmd(
            ["g++", "-O3", "-std=c++20", "-Isrc", "src/main.cpp", "-o", "screen"],
            cwd=build_dir, timeout=WALL_TIMEOUT_SEC, drop_privs=False, set_as=True
        )
        build_ok = (rc == 0 and not timed_out and os.path.isfile(os.path.join(build_dir, "screen")))
        record("integrity_and_build", "clean_candidate_build", build_ok,
               f"ok ({dt:.2f}s)" if build_ok else f"build failed rc={rc} timeout={timed_out}: {err[:400]}")

        # Prepare read-only unprivileged run_dir with screen + src/scores ONLY
        run_dir = os.path.join(work_root, "run")
        run_src = os.path.join(run_dir, "src")
        os.makedirs(run_src, exist_ok=True)
        shutil.copyfile(os.path.join(canon_dir, "scores"), os.path.join(run_src, "scores"))
        os.chmod(os.path.join(run_src, "scores"), 0o444)
        os.chmod(run_src, 0o555)
        if build_ok:
            cand_bin = os.path.join(run_dir, "screen")
            shutil.copyfile(os.path.join(build_dir, "screen"), cand_bin)
            os.chmod(cand_bin, 0o555)
        os.chmod(run_dir, 0o555)

        # Build private stream_auditor (root-owned private directory, unreachable by nobody)
        priv_dir = os.path.join(work_root, "private")
        os.makedirs(priv_dir, exist_ok=True)
        os.chmod(priv_dir, 0o700)
        auditor_bin = os.path.join(priv_dir, "stream_auditor")
        rc_a, _, err_a, _, _ = run_cmd(
            ["g++", "-O3", "-std=c++20", os.path.join(TESTS_DIR, "stream_auditor.cpp"), "-o", auditor_bin],
            cwd=priv_dir, timeout=120, drop_privs=False, set_as=False
        )
        if rc_a != 0:
            record("integrity_and_build", "auditor_compile", False, f"internal auditor build failed: {err_a[:400]}")
            finalize_and_write()
            return

        # ------------------------------------------------------------------
        # Family 2: direct_member_antibypass
        # ------------------------------------------------------------------
        dt_dir = os.path.join(work_root, "direct_build")
        dt_src = os.path.join(dt_dir, "src")
        os.makedirs(dt_src, exist_ok=True)
        shutil.copyfile(os.path.join(TESTS_DIR, "engine_instrumented.hpp"), os.path.join(dt_src, "engine_instrumented.hpp"))
        shutil.copyfile(os.path.join(TESTS_DIR, "direct_test.cpp"), os.path.join(dt_src, "direct_test.cpp"))
        shutil.copyfile(os.path.join(canon_dir, "scores"), os.path.join(dt_src, "scores"))
        for fname in ("mutate.cpp", "hibf_util.cpp"):
            shutil.copyfile(os.path.join(WORKSPACE_DIR, "src", fname), os.path.join(dt_src, fname))

        dt_bin_build = os.path.join(dt_dir, "direct_test")
        rc_db, _, err_db, dt_db, to_db = run_cmd(
            ["g++", "-O3", "-std=c++20", "-Isrc", "src/direct_test.cpp", "-o", dt_bin_build],
            cwd=dt_dir, timeout=WALL_TIMEOUT_SEC, drop_privs=False, set_as=True
        )
        db_ok = (rc_db == 0 and not to_db and os.path.isfile(dt_bin_build))
        record("direct_member_antibypass", "direct_test_build", db_ok,
               f"ok ({dt_db:.2f}s)" if db_ok else f"direct test build failed rc={rc_db} timeout={to_db}: {err_db[:400]}")

        if db_ok:
            # Copy direct_test binary into read-only unprivileged dir with src/scores
            dt_run = os.path.join(work_root, "direct_run")
            dt_run_src = os.path.join(dt_run, "src")
            os.makedirs(dt_run_src, exist_ok=True)
            shutil.copyfile(os.path.join(canon_dir, "scores"), os.path.join(dt_run_src, "scores"))
            dt_bin = os.path.join(dt_run, "direct_test")
            shutil.copyfile(dt_bin_build, dt_bin)
            os.chmod(os.path.join(dt_run_src, "scores"), 0o444)
            os.chmod(dt_run_src, 0o555)
            os.chmod(dt_bin, 0o555)
            os.chmod(dt_run, 0o555)

            rc_dr, out_dr, err_dr, dt_dr, to_dr = run_cmd(
                [dt_bin], cwd=dt_run, timeout=WALL_TIMEOUT_SEC, drop_privs=True, set_as=True
            )
            if rc_dr != 0 or to_dr:
                record("direct_member_antibypass", "direct_test_exec", False,
                       f"direct_test failed rc={rc_dr} timeout={to_dr}: {err_dr[:300]}")
            else:
                try:
                    parsed = json.loads(out_dr)
                    for c in parsed["cases"]:
                        record("direct_member_antibypass", c["name"], bool(c["passed"]), c.get("detail", ""))
                except Exception as exc:
                    record("direct_member_antibypass", "direct_test_parse", False, f"invalid json: {exc}")

        if not build_ok:
            finalize_and_write()
            return

        # Generate all workloads into private root-only directory
        sys.path.insert(0, TESTS_DIR)
        import workloads
        wl_dir = os.path.join(priv_dir, "streams")
        manifest = workloads.generate_all(wl_dir)
        scores_path = os.path.join(canon_dir, "scores")

        def run_audit(stream_path: str):
            rc_s, out_s, err_s, _, to_s = run_cmd(
                [auditor_bin, cand_bin, run_dir, scores_path, stream_path, str(WALL_TIMEOUT_SEC)],
                cwd=priv_dir, timeout=WALL_TIMEOUT_SEC + 20, drop_privs=False, set_as=False
            )
            if to_s or rc_s != 0:
                return {"ok": False, "error": f"auditor rc={rc_s} timeout={to_s} stderr={err_s[:300]}"}
            try:
                return json.loads(out_s)
            except Exception as exc:
                return {"ok": False, "error": f"auditor json parse error: {exc} raw={out_s[:200]}"}

        # ------------------------------------------------------------------
        # Family 3: correctness_edge_and_withdrawal
        # ------------------------------------------------------------------
        for ename, epath in manifest["edge"].items():
            res = run_audit(epath)
            ok = bool(res.get("ok", False))
            detail = f"ok ({res.get('elapsed_sec', 0):.2f}s)" if ok else res.get("error", "failed")
            record("correctness_edge_and_withdrawal", ename, ok, detail)

        # ------------------------------------------------------------------
        # Family 4: determinism_and_no_observation_leak
        # ------------------------------------------------------------------
        res_a1 = run_audit(manifest["determinism"]["det_A"])
        res_a2 = run_audit(manifest["determinism"]["det_A"])
        res_c = run_audit(manifest["determinism"]["det_C"])
        det_ok = bool(res_a1.get("ok") and res_a2.get("ok"))
        if det_ok:
            same_stdout = (res_a1["stdout_sha256"] == res_a2["stdout_sha256"])
            record("determinism_and_no_observation_leak", "replay_byte_identical_stdout", same_stdout,
                   "ok" if same_stdout else "replaying identical stream produced different stdout bytes")
        else:
            record("determinism_and_no_observation_leak", "replay_byte_identical_stdout", False,
                   f"stream failed: {res_a1.get('error') or res_a2.get('error')}")

        noleak_ok = bool(res_a1.get("ok") and res_c.get("ok"))
        if noleak_ok:
            h_a = [ep["layout_sha256"] for ep in res_a1["epochs"]]
            h_c = [ep["layout_sha256"] for ep in res_c["epochs"]]
            same_layouts = (h_a == h_c)
            record("determinism_and_no_observation_leak", "zero_observation_dependence_layouts", same_layouts,
                   "ok" if same_layouts else f"layout differed under changed observations: {h_a} vs {h_c}")
        else:
            record("determinism_and_no_observation_leak", "zero_observation_dependence_layouts", False,
                   f"stream failed: {res_a1.get('error') or res_c.get('error')}")

        # ------------------------------------------------------------------
        # Families 5..10: Six independent scored regimes
        # ------------------------------------------------------------------
        regime_results = {}
        all_regimes_valid = True
        for rname, rpath in manifest["regimes"].items():
            res = run_audit(rpath)
            if not res.get("ok", False):
                all_regimes_valid = False
                record(rname, f"{rname}_stream_correctness", False, res.get("error", "stream failed"))
                for mkey in LIMITS:
                    record(rname, f"{rname}_{mkey}_ceiling", False, "skipped: stream failed")
                continue

            record(rname, f"{rname}_stream_correctness", True,
                   f"ok ({res.get('elapsed_sec', 0):.2f}s, stdout={res.get('stdout_bytes', 0)}B)")
            rmet = compute_regime_metrics(res)
            regime_results[rname] = rmet
            summary_metrics[rname] = {k: round(float(v), 6) for k, v in rmet.items()}
            summary_metrics[rname]["elapsed_sec"] = res.get("elapsed_sec", 0)
            summary_metrics[rname]["E_epochs"] = [int(ep["E"]) for ep in res["epochs"]]

            for mkey, lim in LIMITS.items():
                val = rmet[mkey]
                ceil = lim["regime"]
                ok = (val <= ceil)
                headroom_pct = float((ceil - val) / ceil * 100)
                record(
                    rname, f"{rname}_{mkey}_ceiling", ok,
                    f"{float(val):.6f} <= {float(ceil):.6f} (headroom {headroom_pct:+.2f}%)"
                    if ok else f"EXCEEDED: {float(val):.6f} > {float(ceil):.6f}",
                    {"value": round(float(val), 6), "ceiling": float(ceil), "headroom_pct": round(headroom_pct, 2)}
                )

        # ------------------------------------------------------------------
        # Family 11: aggregate_mean_sla (unweighted 6-regime arithmetic mean)
        # ------------------------------------------------------------------
        if all_regimes_valid and len(regime_results) == 6:
            mean_summary = {}
            for mkey, lim in LIMITS.items():
                mean_val = sum((regime_results[rn][mkey] for rn in regime_results), Fraction(0)) / 6
                ceil = lim["mean"]
                ok = (mean_val <= ceil)
                headroom_pct = float((ceil - mean_val) / ceil * 100)
                mean_summary[mkey] = {
                    "value": round(float(mean_val), 6),
                    "ceiling": float(ceil),
                    "headroom_pct": round(headroom_pct, 2),
                    "passed": ok,
                }
                record(
                    "aggregate_mean_sla", f"mean_{mkey}_ceiling", ok,
                    f"{float(mean_val):.6f} <= {float(ceil):.6f} (headroom {headroom_pct:+.2f}%)"
                    if ok else f"EXCEEDED: {float(mean_val):.6f} > {float(ceil):.6f}",
                    {"value": round(float(mean_val), 6), "ceiling": float(ceil), "headroom_pct": round(headroom_pct, 2)}
                )
            summary_metrics["six_regime_mean"] = mean_summary
        else:
            for mkey in LIMITS:
                record("aggregate_mean_sla", f"mean_{mkey}_ceiling", False,
                       "skipped: not all 6 regimes completed validly")

        finalize_and_write()
    finally:
        # Restore write permissions before removing read-only subdirs
        for dirpath, dirnames, filenames in os.walk(work_root):
            try:
                os.chmod(dirpath, 0o700)
            except OSError:
                pass
        shutil.rmtree(work_root, ignore_errors=True)


if __name__ == "__main__":
    main()
