#!/usr/bin/env python3
"""Blind independent hidden verifier for barcoded fragment and inheritance resolution."""

import concurrent.futures
import hashlib
import json
import math
import os
import pathlib
import resource
import shutil
import subprocess
import sys
import tempfile
import time

WORKSPACE_SRC = pathlib.Path("/workspace/src")
TESTS_DIR = pathlib.Path("/tests")
LOG_DIR = pathlib.Path("/logs/verifier")

FIXED_FILES_SHA256 = {
    "alignment_utils.hpp": "b3bb56b202dfe2c9c43293b7886f2a2483a81a52826a97e40674d7c684d0faea",
    "constants.hpp": "956af4901e373a71ff57d67bcf06860556b202a0b6c221a439a607593f7e5470",
    "driver.cpp": "6d4dba91087721b0a5a8c6b2a3ccd5cfd115d00d62626c7432f9d3baa6140d54",
    "kernel.hpp": "8f5aaa704493677305fa1e5e8fbc95ff91ea3a70d54cf8b8fc88a49356f4fdd7",
    "sequence_utils.hpp": "aed547222f5e7fe60654c6338945cfc06f0bf2215f0597ab608f86136ba11432",
    "sketch.cpp": "204f648e84589e5595d7340cf4c0d85e1734d81bb20c885de1aa97743badbaa6",
    "sketch.hpp": "b3de3d45d8c50f5f7ba8e0d115584dc9a085f1a7a2c97d8b38f40623f6627ea3",
    "sketch_cache.cpp": "5ab457dd0038384a90c6e9f73543c58ea7d9d7042da58a2fa364cef6108fa05e",
    "sketch_cache.hpp": "b2a94b80d4fcc080633abe9bd4e83f6d8e0135f6a44423d74478373451736f04",
    "sketch_value.hpp": "75885fbfb312f0df5404e13148b4974412c5499c54cfcf7d8dd526bc45234e39",
}

EDITABLE_SPECS = {
    "sequence_utils.cpp": {
        "starter_sha256": "100760b9e0bdc0fc169ae13322a60237cea18834a91808a98da1e7e3599b1cb3",
        "prefix_len": 2140,
        "prefix_sha256": "a9959936faa88ca0152d2eed56a12b306c637a8ca1433f48d2530d1dc8647864",
    },
    "alignment_utils.cpp": {
        "starter_sha256": "f076ae44085b6157fcea38762d42a0e155ccd131344a7a37c73730c3debc1d27",
        "prefix_len": 2992,
        "prefix_sha256": "e56ce22322d7ebc7ee07bdb6fd3b1007a1546193fc587ee864927e686149cc34",
    },
}

ORIGINAL_CPPS_LEX = [
    "alignment_utils.cpp",
    "driver.cpp",
    "sequence_utils.cpp",
    "sketch.cpp",
    "sketch_cache.cpp",
]

MAX_SOURCE_BYTES = 1024 * 1024
COMPILE_TIMEOUT_SEC = 120.0
INVOKE_TIMEOUT_SEC = 150.0
MEM_LIMIT_BYTES = 2700 * 1024 * 1024
FSIZE_LIMIT_BYTES = 192 * 1024 * 1024
TOTAL_ELAPSED_LIMIT_SEC = 580.0
FAMILIES_PER_REGIME = 3600

METRIC_NAMES = ["location", "path", "minor_path", "mixed", "transmission", "dosage"]

# Exact inclusive upper limits from CONTRACT.md (zero extra tolerance).
LIMITS = {
    "regime_0": [0.1127, 0.1818, 0.2860, 0.2117, 0.3218, 0.5039],
    "regime_1": [0.1009, 0.1614, 0.2320, 0.1962, 0.3574, 0.5974],
    "regime_2": [0.1338, 0.2237, 0.3620, 0.2522, 0.4140, 0.6924],
    "regime_3": [0.1491, 0.2432, 0.3979, 0.2678, 0.4209, 0.7023],
    "regime_4": [0.1537, 0.2589, 0.3580, 0.2816, 0.4833, 0.8251],
    "regime_5": [0.1455, 0.2430, 0.4378, 0.2756, 0.4324, 0.7342],
    "pooled":   [0.1326, 0.2187, 0.3333, 0.2508, 0.4143, 0.6941],
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def set_candidate_limits():
    resource.setrlimit(resource.RLIMIT_AS, (MEM_LIMIT_BYTES, MEM_LIMIT_BYTES))
    resource.setrlimit(resource.RLIMIT_FSIZE, (FSIZE_LIMIT_BYTES, FSIZE_LIMIT_BYTES))


def run_candidate(binary: pathlib.Path, in_path: pathlib.Path, out_path: pathlib.Path):
    t0 = time.monotonic()
    with open(in_path, "rb") as fin, open(out_path, "wb") as fout:
        try:
            proc = subprocess.run(
                [str(binary)],
                stdin=fin,
                stdout=fout,
                stderr=subprocess.PIPE,
                timeout=INVOKE_TIMEOUT_SEC,
                preexec_fn=set_candidate_limits,
            )
            dt = time.monotonic() - t0
            if proc.returncode != 0:
                err_tail = proc.stderr.decode("utf-8", errors="replace")[-400:]
                return False, dt, f"exit code {proc.returncode}: {err_tail}"
            return True, dt, ""
        except subprocess.TimeoutExpired:
            return False, time.monotonic() - t0, f"timeout after {INVOKE_TIMEOUT_SEC}s"
        except Exception as exc:
            return False, time.monotonic() - t0, str(exc)


def parse_matrix_file(path: pathlib.Path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            vals = [float(x) for x in s.split()]
            if not all(math.isfinite(x) for x in vals):
                raise ValueError("non-finite value in probe output")
            rows.append(vals)
    return rows


def max_abs_diff(a, b):
    if len(a) != len(b):
        return float("inf")
    mx = 0.0
    for ra, rb in zip(a, b):
        if len(ra) != len(rb):
            return float("inf")
        for xa, xb in zip(ra, rb):
            d = abs(xa - xb)
            if d > mx:
                mx = d
    return mx


def main():
    t_start = time.monotonic()
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    cases = []
    families = {}
    metrics_report = {}
    headroom_report = {}
    timings = {}

    def record(family: str, name: str, passed: bool, detail: str = ""):
        cases.append({
            "family": family,
            "name": name,
            "pass": bool(passed),
            "detail": detail,
        })
        fam = families.setdefault(family, {"pass": 0, "fail": 0, "total": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    def finalize():
        total = len(cases)
        n_pass = sum(1 for c in cases if c["pass"])
        n_fail = total - n_pass
        elapsed = time.monotonic() - t_start
        timings["total_elapsed_sec"] = round(elapsed, 3)

        # Internal elapsed-time check
        if total > 0 and n_fail == 0 and elapsed > TOTAL_ELAPSED_LIMIT_SEC:
            record(
                "resource_budget",
                "total_elapsed_time",
                False,
                f"elapsed {elapsed:.2f}s > {TOTAL_ELAPSED_LIMIT_SEC:.1f}s",
            )
            total = len(cases)
            n_pass = sum(1 for c in cases if c["pass"])
            n_fail = total - n_pass
        elif total > 0 and all(c["family"] != "resource_budget" for c in cases):
            record(
                "resource_budget",
                "total_elapsed_time",
                elapsed <= TOTAL_ELAPSED_LIMIT_SEC,
                f"elapsed {elapsed:.2f}s <= {TOTAL_ELAPSED_LIMIT_SEC:.1f}s",
            )
            total = len(cases)
            n_pass = sum(1 for c in cases if c["pass"])
            n_fail = total - n_pass

        reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
        payload = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "reward": reward,
            "families": families,
            "metrics": metrics_report,
            "headroom_pct": headroom_report,
            "timings": timings,
            "cases": cases,
        }
        (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
        print(f"VERIFIER_SUMMARY pass={n_pass}/{total} fail={n_fail} reward={reward:.1f} elapsed={elapsed:.2f}s")
        sys.exit(0)

    tmp_root = pathlib.Path(tempfile.mkdtemp(prefix="bme210_verify_"))
    try:
        # ------------------------------------------------------------------
        # Family 1: Source integrity, prefix preservation & fresh compilation
        # ------------------------------------------------------------------
        stage_src = tmp_root / "stage" / "src"
        stage_src.mkdir(parents=True, exist_ok=True)
        src_ok = True

        for fn, expected_hash in FIXED_FILES_SHA256.items():
            p = WORKSPACE_SRC / fn
            if not p.exists() or p.is_symlink() or not p.is_file():
                record("source_and_build", f"fixed_{fn}", False, "missing or not a regular file")
                src_ok = False
                continue
            data = p.read_bytes()
            if len(data) > MAX_SOURCE_BYTES:
                record("source_and_build", f"fixed_{fn}", False, f"size {len(data)} > 1 MiB")
                src_ok = False
                continue
            got = sha256_bytes(data)
            ok = (got == expected_hash)
            record("source_and_build", f"fixed_{fn}", ok, "ok" if ok else f"sha256 mismatch: {got}")
            if not ok:
                src_ok = False
            else:
                (stage_src / fn).write_bytes(data)

        for fn, spec in EDITABLE_SPECS.items():
            p = WORKSPACE_SRC / fn
            if not p.exists() or p.is_symlink() or not p.is_file():
                record("source_and_build", f"editable_{fn}", False, "missing or not a regular file")
                src_ok = False
                continue
            data = p.read_bytes()
            if len(data) > MAX_SOURCE_BYTES:
                record("source_and_build", f"editable_{fn}", False, f"size {len(data)} > 1 MiB")
                src_ok = False
                continue
            full_hash = sha256_bytes(data)
            changed = (full_hash != spec["starter_sha256"])
            plen = spec["prefix_len"]
            prefix_ok = (
                len(data) > plen
                and sha256_bytes(data[:plen]) == spec["prefix_sha256"]
                and data[plen:plen + 1] in (b"\n", b"\r")
            )
            ok = changed and prefix_ok
            detail = "ok"
            if not changed:
                detail = "file unchanged from starter"
            elif not prefix_ok:
                detail = "fixed prefix through #include \"kernel.hpp\" modified"
            record("source_and_build", f"editable_{fn}", ok, detail)
            if not ok:
                src_ok = False
            else:
                (stage_src / fn).write_bytes(data)

        if not src_ok:
            finalize()

        # Compile candidate binary cleanly from staged original .cpp files in lexical order
        cand_bin = tmp_root / "mapper"
        t_c0 = time.monotonic()
        cpp_paths = [str(stage_src / fn) for fn in ORIGINAL_CPPS_LEX]
        try:
            cproc = subprocess.run(
                ["g++", "-O3", "-DNDEBUG", "-std=c++17", *cpp_paths, "-o", str(cand_bin)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=COMPILE_TIMEOUT_SEC,
            )
            c_dt = time.monotonic() - t_c0
            timings["compile_candidate_sec"] = round(c_dt, 3)
            if cproc.returncode != 0:
                err_msg = cproc.stderr.decode("utf-8", errors="replace")[-600:]
                record("source_and_build", "compile_candidate", False, f"g++ failed: {err_msg}")
                finalize()
            record("source_and_build", "compile_candidate", True, f"compiled in {c_dt:.2f}s")
        except subprocess.TimeoutExpired:
            record("source_and_build", "compile_candidate", False, f"compile timeout > {COMPILE_TIMEOUT_SEC}s")
            finalize()

        # Compile verifier_core helper
        vcore_bin = tmp_root / "verifier_core"
        t_v0 = time.monotonic()
        vproc = subprocess.run(
            ["g++", "-O3", "-DNDEBUG", "-std=c++17", str(TESTS_DIR / "verifier_core.cpp"), "-o", str(vcore_bin)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60.0,
        )
        timings["compile_verifier_sec"] = round(time.monotonic() - t_v0, 3)
        if vproc.returncode != 0:
            record("source_and_build", "compile_verifier", False, vproc.stderr.decode("utf-8", errors="replace")[-400:])
            finalize()

        # ------------------------------------------------------------------
        # Family 2: Determinism & family isolation probes
        # ------------------------------------------------------------------
        probe_dir = tmp_root / "probes"
        probe_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(vcore_bin), "gen-probes", str(probe_dir)], check=True)
        skip_before, target_rows, _ = map(int, (probe_dir / "det_meta.txt").read_text().split())

        ok1, dt1, e1 = run_candidate(cand_bin, probe_dir / "det_target.in", probe_dir / "det_o1.out")
        ok2, dt2, e2 = run_candidate(cand_bin, probe_dir / "det_target.in", probe_dir / "det_o2.out")
        ok3, dt3, e3 = run_candidate(cand_bin, probe_dir / "det_sandwiched.in", probe_dir / "det_o3.out")
        ok4, dt4, e4 = run_candidate(cand_bin, probe_dir / "det_paired.in", probe_dir / "det_o4.out")
        timings["probes_det_sec"] = round(dt1 + dt2 + dt3 + dt4, 3)

        if not (ok1 and ok2 and ok3 and ok4):
            record("determinism_and_isolation", "probe_execution", False, f"o1:{e1} o2:{e2} o3:{e3} o4:{e4}")
        else:
            try:
                m1 = parse_matrix_file(probe_dir / "det_o1.out")
                m2 = parse_matrix_file(probe_dir / "det_o2.out")
                m3 = parse_matrix_file(probe_dir / "det_o3.out")
                m4 = parse_matrix_file(probe_dir / "det_o4.out")
                d_rep = max_abs_diff(m1, m2)
                d_sand = max_abs_diff(m1, m3[skip_before : skip_before + target_rows])
                d_pair = max_abs_diff(m1, m4[:target_rows])
                record("determinism_and_isolation", "repeat_determinism", d_rep <= 1e-12, f"max_diff={d_rep:.3e}")
                record("determinism_and_isolation", "sandwiched_isolation", d_sand <= 1e-12, f"max_diff={d_sand:.3e}")
                record("determinism_and_isolation", "prefix_isolation", d_pair <= 1e-12, f"max_diff={d_pair:.3e}")
            except Exception as exc:
                record("determinism_and_isolation", "parse_outputs", False, str(exc))

        # ------------------------------------------------------------------
        # Family 3: Unscored adversarial stress & locked-link invariants
        # ------------------------------------------------------------------
        ok_st, dt_st, err_st = run_candidate(cand_bin, probe_dir / "stress.in", probe_dir / "stress.out")
        timings["probe_stress_sec"] = round(dt_st, 3)
        if not ok_st:
            record("adversarial_stress_and_invariants", "stress_execution", False, err_st)
        else:
            val_out = subprocess.check_output(
                [str(vcore_bin), "validate", str(probe_dir / "stress.bin"), str(probe_dir / "stress.out")],
                text=True,
            )
            vres = json.loads(val_out)
            if vres.get("ok"):
                record(
                    "adversarial_stress_and_invariants",
                    "stress_validity_and_locks",
                    True,
                    f"rows={vres['checked_rows']} locks={vres['checked_locks']} "
                    f"max_sum_err={vres['max_sum_err']:.2e} max_lock_err={vres['max_lock_err']:.2e}",
                )
            else:
                record("adversarial_stress_and_invariants", "stress_validity_and_locks", False, vres.get("error", "failed"))

        # ------------------------------------------------------------------
        # Families 4..9: Six hidden adversarial regimes (3600 families each, 2 concurrent)
        # ------------------------------------------------------------------
        reg_dir = tmp_root / "regimes"
        reg_dir.mkdir(parents=True, exist_ok=True)

        def eval_regime(r: int):
            in_p = reg_dir / f"r{r}.in"
            truth_p = reg_dir / f"r{r}.bin"
            out_p = reg_dir / f"r{r}.out"
            t_g0 = time.monotonic()
            subprocess.run(
                [str(vcore_bin), "gen-regime", str(r), str(FAMILIES_PER_REGIME), str(in_p), str(truth_p)],
                check=True,
            )
            dt_gen = time.monotonic() - t_g0
            ok_run, dt_run, err_run = run_candidate(cand_bin, in_p, out_p)
            # Free large input file immediately once candidate finishes
            in_p.unlink(missing_ok=True)
            if not ok_run:
                out_p.unlink(missing_ok=True)
                truth_p.unlink(missing_ok=True)
                return r, {"ok": False, "error": err_run, "dt_gen": dt_gen, "dt_run": dt_run, "dt_score": 0.0}
            t_s0 = time.monotonic()
            sc_raw = subprocess.check_output([str(vcore_bin), "score", str(truth_p), str(out_p)], text=True)
            dt_sc = time.monotonic() - t_s0
            out_p.unlink(missing_ok=True)
            truth_p.unlink(missing_ok=True)
            res = json.loads(sc_raw)
            res["dt_gen"] = dt_gen
            res["dt_run"] = dt_run
            res["dt_score"] = dt_sc
            return r, res

        reg_results = {}
        # Schedule heavier regimes first for balanced 2-core wall-clock runtime
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(eval_regime, r) for r in [3, 4, 2, 5, 1, 0]]
            for fut in concurrent.futures.as_completed(futs):
                r, res = fut.result()
                reg_results[r] = res

        pooled_acc = {
            "loc_sum": 0.0, "path_sum": 0.0, "minor_sum": 0.0, "mixed_sum": 0.0,
            "trans_sum": 0.0, "dos_sum": 0.0,
            "n_frag": 0, "n_minor": 0, "n_mixed": 0, "n_trans": 0, "n_dos": 0,
        }
        all_regimes_valid = True

        for r in range(6):
            scope = f"regime_{r}"
            res = reg_results[r]
            timings[f"{scope}_gen_sec"] = round(res["dt_gen"], 3)
            timings[f"{scope}_run_sec"] = round(res["dt_run"], 3)
            timings[f"{scope}_score_sec"] = round(res["dt_score"], 3)

            if not res.get("ok"):
                all_regimes_valid = False
                record(scope, "execution_and_invariants", False, res.get("error", "failed"))
                for mname in METRIC_NAMES:
                    record(scope, mname, False, "skipped due to invalid output/execution")
                continue

            record(
                scope,
                "execution_and_invariants",
                True,
                f"rows={res['checked_rows']} locks={res['checked_locks']} "
                f"max_sum_err={res['max_sum_err']:.2e} max_lock_err={res['max_lock_err']:.2e} "
                f"run={res['dt_run']:.2f}s",
            )

            for k in pooled_acc:
                pooled_acc[k] += res[k]

            vals = [
                res["loc_sum"] / res["n_frag"],
                res["path_sum"] / res["n_frag"],
                res["minor_sum"] / res["n_minor"],
                res["mixed_sum"] / res["n_mixed"],
                res["trans_sum"] / res["n_trans"],
                res["dos_sum"] / res["n_dos"],
            ]
            lims = LIMITS[scope]
            metrics_report[scope] = {}
            headroom_report[scope] = {}
            for mname, val, lim in zip(METRIC_NAMES, vals, lims):
                ok_m = (val <= lim)
                hr = (1.0 - val / lim) * 100.0
                metrics_report[scope][mname] = round(val, 6)
                headroom_report[scope][mname] = round(hr, 2)
                record(scope, mname, ok_m, f"{val:.6f} <= {lim:.4f} (headroom {hr:+.2f}%)")

        # Pooled metrics across all 6 regimes
        if all_regimes_valid and pooled_acc["n_frag"] > 0:
            pvals = [
                pooled_acc["loc_sum"] / pooled_acc["n_frag"],
                pooled_acc["path_sum"] / pooled_acc["n_frag"],
                pooled_acc["minor_sum"] / pooled_acc["n_minor"],
                pooled_acc["mixed_sum"] / pooled_acc["n_mixed"],
                pooled_acc["trans_sum"] / pooled_acc["n_trans"],
                pooled_acc["dos_sum"] / pooled_acc["n_dos"],
            ]
            plims = LIMITS["pooled"]
            metrics_report["pooled"] = {}
            headroom_report["pooled"] = {}
            for mname, val, lim in zip(METRIC_NAMES, pvals, plims):
                ok_m = (val <= lim)
                hr = (1.0 - val / lim) * 100.0
                metrics_report["pooled"][mname] = round(val, 6)
                headroom_report["pooled"][mname] = round(hr, 2)
                record("pooled", mname, ok_m, f"{val:.6f} <= {lim:.4f} (headroom {hr:+.2f}%)")
        else:
            for mname in METRIC_NAMES:
                record("pooled", mname, False, "one or more regimes failed execution/invariants")

    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    finalize()


if __name__ == "__main__":
    main()
