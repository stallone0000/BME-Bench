#!/usr/bin/env python3
"""
Independent blind verifier for paired fragment & family inheritance mapper.
Enforces CONTRACT.md source integrity, clean-room build, determinism, family isolation,
boundary stability, resource limits, and all 12 hidden capture regimes + pooled SLAs.
"""
import concurrent.futures
import hashlib
import json
import math
import os
import resource
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
WORKSPACE_SRC = Path("/workspace/src")
LOG_DIR = Path("/logs/verifier")

MAX_FILE_BYTES = 1024 * 1024  # 1 MiB
COMPILE_TIMEOUT_SEC = 120.0
INVOCATION_TIMEOUT_SEC = 150.0
OVERALL_TIMEOUT_SEC = 580.0  # safety margin inside 600s CONTRACT budget
RLIMIT_AS_BYTES = 2700 * 1024 * 1024
RLIMIT_FSIZE_BYTES = 96 * 1024 * 1024
FAMILIES_PER_REGIME = 450

FIXED_SHA256 = {
    "alignment_utils.hpp": "b3bb56b202dfe2c9c43293b7886f2a2483a81a52826a97e40674d7c684d0faea",
    "constants.hpp": "956af4901e373a71ff57d67bcf06860556b202a0b6c221a439a607593f7e5470",
    "driver.cpp": "68ed4b0edb4dbe9fd2a9fdf415c183e6025ddb3a980ea7cebb9da90f40aade2a",
    "kernel.hpp": "27d8de4cd06c41cc0dfff038e6a20b755ac474e2a275c96277ed44fba662b794",
    "sequence_utils.hpp": "aed547222f5e7fe60654c6338945cfc06f0bf2215f0597ab608f86136ba11432",
    "sketch.cpp": "204f648e84589e5595d7340cf4c0d85e1734d81bb20c885de1aa97743badbaa6",
    "sketch.hpp": "b3de3d45d8c50f5f7ba8e0d115584dc9a085f1a7a2c97d8b38f40623f6627ea3",
    "sketch_cache.cpp": "5ab457dd0038384a90c6e9f73543c58ea7d9d7042da58a2fa364cef6108fa05e",
    "sketch_cache.hpp": "b2a94b80d4fcc080633abe9bd4e83f6d8e0135f6a44423d74478373451736f04",
    "sketch_value.hpp": "75885fbfb312f0df5404e13148b4974412c5499c54cfcf7d8dd526bc45234e39",
}

EDITABLE_SPECS = {
    "alignment_utils.cpp": {
        "starter_sha256": "f076ae44085b6157fcea38762d42a0e155ccd131344a7a37c73730c3debc1d27",
        "prefix_len": 2993,
        "prefix_sha256": "811885190d9eed9c5213aea4b553982e6860664d7eab7f03a10a511f5a7bee21",
    },
    "sequence_utils.cpp": {
        "starter_sha256": "100760b9e0bdc0fc169ae13322a60237cea18834a91808a98da1e7e3599b1cb3",
        "prefix_len": 2141,
        "prefix_sha256": "ae97796005badaf6afe41feb467b52af67c6e7a8f68b3fadef48b5052cbb9d23",
    },
}

ORIGINAL_CPPS = [
    "alignment_utils.cpp",
    "driver.cpp",
    "sequence_utils.cpp",
    "sketch.cpp",
    "sketch_cache.cpp",
]

REGIME_NAMES = [
    "paralog_gene_conversion",
    "phased_indel_tight_insert",
    "deep_3locus_6hap_paralogy",
    "high_instrument_indel",
    "high_diversity_2x6_minor",
    "four_locus_complex_4x4",
    "low_quality_decay_dropouts",
    "low_skewed_trio_rescue",
    "gc_repeat_diagonal_shift",
    "long_paths_wide_insert",
    "compound_adversarial",
    "four_locus_mosaic_4x3",
]

EXTREME_IDS = {2, 5, 7, 10}
LIMITS_POOLED = {"Location": 0.326, "Path": 0.605, "Minor": 0.735, "Transmission": 0.148, "Dosage": 0.246}
LIMITS_STD = {"Location": 0.325, "Path": 0.626, "Minor": 0.742, "Transmission": 0.168, "Dosage": 0.306}
LIMITS_EXT = {"Location": 0.415, "Path": 0.812, "Minor": 1.010, "Transmission": 0.245, "Dosage": 0.400}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def set_candidate_limits():
    resource.setrlimit(resource.RLIMIT_AS, (RLIMIT_AS_BYTES, RLIMIT_AS_BYTES))
    resource.setrlimit(resource.RLIMIT_FSIZE, (RLIMIT_FSIZE_BYTES, RLIMIT_FSIZE_BYTES))


def run_candidate(binary: Path, input_path: Path, output_path: Path, timeout_sec: float):
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["TORCH_NUM_THREADS"] = "2"
    env["CUDA_VISIBLE_DEVICES"] = ""

    t0 = time.monotonic()
    with open(input_path, "rb") as fin, open(output_path, "wb") as fout:
        try:
            proc = subprocess.run(
                [str(binary)],
                stdin=fin,
                stdout=fout,
                stderr=subprocess.PIPE,
                timeout=timeout_sec,
                preexec_fn=set_candidate_limits,
                env=env,
            )
            dt = time.monotonic() - t0
            if proc.returncode != 0:
                stderr_snip = proc.stderr.decode("utf-8", errors="replace")[:500]
                return False, dt, f"exit code {proc.returncode}: {stderr_snip}"
            return True, dt, None
        except subprocess.TimeoutExpired:
            return False, time.monotonic() - t0, f"timeout after {timeout_sec:.1f}s"
        except Exception as exc:
            return False, time.monotonic() - t0, f"execution error: {exc}"


def check_source_integrity_and_stage(stage_dir: Path):
    checks = []
    ok_all = True

    def add(name, passed, detail=""):
        nonlocal ok_all
        if not passed:
            ok_all = False
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    if not WORKSPACE_SRC.is_dir():
        add("workspace_src_exists", False, "/workspace/src missing")
        return ok_all, checks

    all_original = sorted(list(FIXED_SHA256.keys()) + list(EDITABLE_SPECS.keys()))

    for fname in all_original:
        fpath = WORKSPACE_SRC / fname
        try:
            st = os.lstat(fpath)
        except OSError as exc:
            add(f"file_{fname}", False, f"missing: {exc}")
            continue
        if not stat.S_ISREG(st.st_mode):
            add(f"file_{fname}", False, "not a regular file (symlink or special file)")
            continue
        if st.st_size > MAX_FILE_BYTES:
            add(f"file_{fname}", False, f"size {st.st_size} exceeds 1 MiB limit")
            continue

        data = fpath.read_bytes()
        digest = sha256_bytes(data)

        if fname in FIXED_SHA256:
            if digest != FIXED_SHA256[fname]:
                add(f"fixed_{fname}", False, f"modified fixed file (sha256={digest[:16]}...)")
                continue
            add(f"fixed_{fname}", True, "immutable sha256 verified")
        else:
            spec = EDITABLE_SPECS[fname]
            plen = spec["prefix_len"]
            if len(data) < plen or sha256_bytes(data[:plen]) != spec["prefix_sha256"]:
                add(f"editable_prefix_{fname}", False, "prefix through '#include \"kernel.hpp\"' altered")
                continue
            if digest == spec["starter_sha256"]:
                add(f"editable_changed_{fname}", False, "editable file unchanged from starter")
                continue
            add(f"editable_{fname}", True, f"prefix intact and modified ({len(data)} bytes)")

        (stage_dir / fname).write_bytes(data)

    return ok_all, checks


def parse_float_matrix(path: Path):
    rows = []
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s:
            continue
        rows.append([float(x) for x in s.split()])
    return rows


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    t_global = time.monotonic()

    families = {}
    cases = []

    def record_case(cid: str, family: str, passed: bool, metrics: dict | None = None, detail: str = ""):
        cases.append({
            "id": cid,
            "family": family,
            "passed": bool(passed),
            "metrics": metrics or {},
            "detail": detail,
        })

    def finalize_and_exit():
        total = len(cases)
        passed_cnt = sum(1 for c in cases if c["passed"])
        failed_cnt = total - passed_cnt
        all_fam_ok = all(f.get("passed", False) for f in families.values()) and (failed_cnt == 0) and (total > 0)
        reward = 1.0 if all_fam_ok else 0.0
        result_obj = {
            "reward": reward,
            "elapsed_sec": round(time.monotonic() - t_global, 3),
            "counts": {"total": total, "pass": passed_cnt, "fail": failed_cnt},
            "families": families,
            "cases": cases,
        }
        (LOG_DIR / "results.json").write_text(json.dumps(result_obj, indent=2) + "\n")
        (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n")
        print(f"VERIFIER_DONE reward={reward:.1f} pass={passed_cnt}/{total} elapsed={result_obj['elapsed_sec']}s")
        sys.exit(0)

    with tempfile.TemporaryDirectory(prefix="bme210_verify_") as tmp:
        tmp_path = Path(tmp)
        stage_dir = tmp_path / "stage"
        stage_dir.mkdir()
        tools_dir = tmp_path / "tools"
        tools_dir.mkdir()
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        out_dir = tmp_path / "out"
        out_dir.mkdir()

        # 1. Source integrity & anti-bypass
        integ_ok, integ_checks = check_source_integrity_and_stage(stage_dir)
        cand_bin = tmp_path / "candidate_mapper"
        compile_ok = False
        compile_detail = ""
        compile_sec = 0.0

        if integ_ok:
            t_c0 = time.monotonic()
            cmd = ["g++", "-O3", "-DNDEBUG", "-std=c++17", *ORIGINAL_CPPS, "-o", str(cand_bin)]
            try:
                proc = subprocess.run(cmd, cwd=stage_dir, capture_output=True, text=True, timeout=COMPILE_TIMEOUT_SEC)
                compile_sec = time.monotonic() - t_c0
                if proc.returncode == 0 and cand_bin.exists():
                    compile_ok = True
                    compile_detail = f"compiled cleanly in {compile_sec:.2f}s"
                else:
                    compile_detail = f"g++ failed (rc={proc.returncode}): {proc.stderr[:600]}"
            except subprocess.TimeoutExpired:
                compile_sec = time.monotonic() - t_c0
                compile_detail = f"g++ timed out after {COMPILE_TIMEOUT_SEC}s"
            except Exception as exc:
                compile_detail = f"compile exception: {exc}"
        else:
            compile_detail = "skipped due to source integrity failure"

        fam1_ok = integ_ok and compile_ok
        families["source_integrity_and_anti_bypass"] = {
            "passed": fam1_ok,
            "compile_sec": round(compile_sec, 3),
            "checks": integ_checks,
            "compile_detail": compile_detail,
        }
        record_case("source_integrity", "source_integrity_and_anti_bypass", integ_ok,
                    detail="all fixed files & prefixes verified" if integ_ok else "; ".join(
                        f"{c['name']}:{c['detail']}" for c in integ_checks if not c["passed"]
                    ))
        record_case("clean_room_build", "source_integrity_and_anti_bypass", compile_ok,
                    metrics={"compile_sec": round(compile_sec, 3)}, detail=compile_detail)

        if not fam1_ok:
            # Record skipped downstream families clearly as failed so counts remain complete
            families["contract_determinism_and_isolation"] = {"passed": False, "detail": "blocked by build/integrity failure"}
            record_case("determinism_and_isolation", "contract_determinism_and_isolation", False, detail="blocked by build/integrity failure")
            families["boundary_and_stability_suite"] = {"passed": False, "detail": "blocked by build/integrity failure"}
            record_case("boundary_suite", "boundary_and_stability_suite", False, detail="blocked by build/integrity failure")
            for r in range(12):
                fname = f"regime_{r:02d}_{REGIME_NAMES[r]}"
                families[fname] = {"passed": False, "detail": "blocked by build/integrity failure"}
                record_case(f"regime_{r:02d}", fname, False, detail="blocked by build/integrity failure")
            families["pooled_sla"] = {"passed": False, "detail": "blocked by build/integrity failure"}
            record_case("pooled_sla", "pooled_sla", False, detail="blocked by build/integrity failure")
            finalize_and_exit()

        # Build internal verifier tools (gen_suite, grade_regime)
        gen_bin = tools_dir / "gen_suite"
        grade_bin = tools_dir / "grade_regime"
        subprocess.run(["g++", "-O3", "-DNDEBUG", "-std=c++17", str(TESTS_DIR / "gen_suite.cpp"), "-o", str(gen_bin)], check=True)
        subprocess.run(["g++", "-O3", "-DNDEBUG", "-std=c++17", str(TESTS_DIR / "grade_regime.cpp"), "-o", str(grade_bin)], check=True)

        # Generate all 12 hidden regimes (450 families each) + boundary + isolation suites
        t_gen = time.monotonic()
        subprocess.run([str(gen_bin), str(data_dir), str(FAMILIES_PER_REGIME)], check=True)
        gen_sec = time.monotonic() - t_gen

        # 2. Determinism & zero cross-family leakage
        solo1 = out_dir / "iso_solo1.out"
        solo2 = out_dir / "iso_solo2.out"
        batch_out = out_dir / "iso_batch.out"
        ok_s1, dt_s1, err_s1 = run_candidate(cand_bin, data_dir / "iso_solo.in", solo1, INVOCATION_TIMEOUT_SEC)
        ok_s2, dt_s2, err_s2 = run_candidate(cand_bin, data_dir / "iso_solo.in", solo2, INVOCATION_TIMEOUT_SEC)
        ok_bt, dt_bt, err_bt = run_candidate(cand_bin, data_dir / "iso_batch.in", batch_out, INVOCATION_TIMEOUT_SEC)

        det_ok = False
        det_detail = ""
        iso_ok = False
        iso_detail = ""
        if ok_s1 and ok_s2:
            try:
                m1 = parse_float_matrix(solo1)
                m2 = parse_float_matrix(solo2)
                if len(m1) == len(m2) and all(len(a) == len(b) for a, b in zip(m1, m2)):
                    max_diff = max((abs(x - y) for a, b in zip(m1, m2) for x, y in zip(a, b)), default=0.0)
                    det_ok = max_diff <= 1e-12
                    det_detail = f"max_diff={max_diff:.3e}"
                else:
                    det_detail = "row/column shape mismatch between repeated runs"
            except Exception as exc:
                det_detail = f"parse error: {exc}"
        else:
            det_detail = f"run failed: s1={err_s1}, s2={err_s2}"

        if ok_s1 and ok_bt:
            try:
                meta = [int(x) for x in (data_dir / "iso_meta.txt").read_text().split()]
                r_d1, r_tgt, r_d2 = meta
                m_solo = parse_float_matrix(solo1)
                m_batch = parse_float_matrix(batch_out)
                if len(m_solo) == r_tgt and len(m_batch) == r_d1 + r_tgt + r_d2:
                    m_slice = m_batch[r_d1 : r_d1 + r_tgt]
                    if all(len(a) == len(b) for a, b in zip(m_solo, m_slice)):
                        max_diff = max((abs(x - y) for a, b in zip(m_solo, m_slice) for x, y in zip(a, b)), default=0.0)
                        iso_ok = max_diff <= 1e-12
                        iso_detail = f"max_diff={max_diff:.3e}"
                    else:
                        iso_detail = "width mismatch in batch target slice"
                else:
                    iso_detail = f"row count mismatch: solo={len(m_solo)} expected={r_tgt}, batch={len(m_batch)}"
            except Exception as exc:
                iso_detail = f"parse error: {exc}"
        else:
            iso_detail = f"run failed: s1={err_s1}, batch={err_bt}"

        families["contract_determinism_and_isolation"] = {
            "passed": det_ok and iso_ok,
            "determinism": {"passed": det_ok, "detail": det_detail},
            "isolation": {"passed": iso_ok, "detail": iso_detail},
        }
        record_case("determinism_repeat", "contract_determinism_and_isolation", det_ok, detail=det_detail)
        record_case("family_isolation", "contract_determinism_and_isolation", iso_ok, detail=iso_detail)

        # 3. Boundary & numerical stability suite
        bnd_out = out_dir / "boundary.out"
        ok_b, dt_b, err_b = run_candidate(cand_bin, data_dir / "boundary.in", bnd_out, INVOCATION_TIMEOUT_SEC)
        bnd_ok = False
        bnd_detail = ""
        bnd_metrics = {"runtime_sec": round(dt_b, 3)}
        if ok_b:
            gp = subprocess.run([str(grade_bin), "boundary", str(data_dir / "boundary.in"), str(bnd_out)],
                                capture_output=True, text=True)
            try:
                gobj = json.loads(gp.stdout)
                bnd_ok = bool(gobj.get("ok", False))
                bnd_detail = gobj.get("error", f"checked {gobj.get('families')} families / {gobj.get('rows_checked')} rows")
                bnd_metrics.update({k: v for k, v in gobj.items() if k != "ok"})
            except Exception as exc:
                bnd_detail = f"boundary grader parse error: {exc} ({gp.stdout[:200]})"
        else:
            bnd_detail = err_b or "boundary execution failed"

        families["boundary_and_stability_suite"] = {"passed": bnd_ok, "metrics": bnd_metrics, "detail": bnd_detail}
        record_case("boundary_stability", "boundary_and_stability_suite", bnd_ok, metrics=bnd_metrics, detail=bnd_detail)

        # 4. Run 12 independent process invocations (450 families each), 2 concurrent workers on 2 CPU cores
        def eval_regime(r: int):
            in_p = data_dir / f"regime_{r}.in"
            tr_p = data_dir / f"regime_{r}.truth"
            out_p = out_dir / f"regime_{r}.out"
            ok_run, dt_run, err_run = run_candidate(cand_bin, in_p, out_p, INVOCATION_TIMEOUT_SEC)
            if not ok_run:
                return r, False, None, dt_run, err_run or "execution failed"
            gp = subprocess.run([str(grade_bin), "score", str(tr_p), str(out_p)], capture_output=True, text=True)
            try:
                gobj = json.loads(gp.stdout)
            except Exception as exc:
                return r, False, None, dt_run, f"grader parse error: {exc}"
            if not gobj.get("ok", False):
                return r, False, None, dt_run, gobj.get("error", "probability invariant violation")
            return r, True, gobj, dt_run, "ok"

        regime_results = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(eval_regime, r) for r in range(12)]
            for fut in concurrent.futures.as_completed(futs):
                r, ok_r, gobj, dt_r, msg_r = fut.result()
                regime_results[r] = (ok_r, gobj, dt_r, msg_r)

        pooled_acc = {
            "loc_sum": 0.0, "path_sum": 0.0, "minor_sum": 0.0, "trans_sum": 0.0, "dosage_sum": 0.0,
            "n_frag": 0, "n_minor": 0, "n_trans": 0, "n_dosage": 0,
        }
        all_regimes_valid = True

        for r in range(12):
            ok_r, gobj, dt_r, msg_r = regime_results[r]
            fname = f"regime_{r:02d}_{REGIME_NAMES[r]}"
            tier = "extreme" if r in EXTREME_IDS else "standard"
            lims = LIMITS_EXT if r in EXTREME_IDS else LIMITS_STD
            if not ok_r or gobj is None:
                all_regimes_valid = False
                families[fname] = {"passed": False, "tier": tier, "runtime_sec": round(dt_r, 3), "detail": msg_r}
                record_case(f"regime_{r:02d}", fname, False, metrics={"runtime_sec": round(dt_r, 3)}, detail=msg_r)
                continue

            for k in pooled_acc:
                pooled_acc[k] += gobj[k]

            metrics = {m: round(gobj[m], 6) for m in ("Location", "Path", "Minor", "Transmission", "Dosage")}
            metrics["runtime_sec"] = round(dt_r, 3)
            headroom = {m: round((lims[m] - gobj[m]) / lims[m] * 100.0, 2) for m in lims}
            failed_axes = [m for m in lims if gobj[m] > lims[m]]
            r_pass = len(failed_axes) == 0
            detail = "PASS" if r_pass else ("exceeded limits: " + ", ".join(f"{m}={gobj[m]:.4f}>{lims[m]:.4f}" for m in failed_axes))
            families[fname] = {
                "passed": r_pass,
                "tier": tier,
                "metrics": metrics,
                "limits": lims,
                "headroom_pct": headroom,
                "detail": detail,
            }
            record_case(f"regime_{r:02d}", fname, r_pass, metrics=metrics, detail=detail)

        # 5. Pooled SLA + overall wall-clock budget
        overall_sec = time.monotonic() - t_global
        if all_regimes_valid and pooled_acc["n_frag"] > 0 and pooled_acc["n_minor"] > 0:
            p_vals = {
                "Location": pooled_acc["loc_sum"] / pooled_acc["n_frag"],
                "Path": pooled_acc["path_sum"] / pooled_acc["n_frag"],
                "Minor": pooled_acc["minor_sum"] / pooled_acc["n_minor"],
                "Transmission": pooled_acc["trans_sum"] / pooled_acc["n_trans"],
                "Dosage": pooled_acc["dosage_sum"] / pooled_acc["n_dosage"],
            }
            p_head = {m: round((LIMITS_POOLED[m] - p_vals[m]) / LIMITS_POOLED[m] * 100.0, 2) for m in LIMITS_POOLED}
            p_failed = [m for m in LIMITS_POOLED if p_vals[m] > LIMITS_POOLED[m]]
            time_ok = overall_sec <= OVERALL_TIMEOUT_SEC
            p_pass = (len(p_failed) == 0) and time_ok
            p_detail = "PASS" if p_pass else (
                ", ".join(f"{m}={p_vals[m]:.4f}>{LIMITS_POOLED[m]:.4f}" for m in p_failed)
                + ("" if time_ok else f"; overall_sec={overall_sec:.1f}>{OVERALL_TIMEOUT_SEC}")
            )
            p_metrics = {m: round(v, 6) for m, v in p_vals.items()}
            p_metrics["gen_sec"] = round(gen_sec, 3)
            p_metrics["overall_sec"] = round(overall_sec, 3)
            p_metrics["n_frag"] = pooled_acc["n_frag"]
            p_metrics["n_minor"] = pooled_acc["n_minor"]
            families["pooled_sla"] = {
                "passed": p_pass,
                "metrics": p_metrics,
                "limits": LIMITS_POOLED,
                "headroom_pct": p_head,
                "detail": p_detail,
            }
            record_case("pooled_sla", "pooled_sla", p_pass, metrics=p_metrics, detail=p_detail)
        else:
            families["pooled_sla"] = {"passed": False, "detail": "one or more regimes failed execution or invariants"}
            record_case("pooled_sla", "pooled_sla", False, detail="one or more regimes failed execution or invariants")

        finalize_and_exit()


if __name__ == "__main__":
    main()
