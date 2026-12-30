#!/usr/bin/env python3
"""Blind independent verifier for serial single-cell capture & inheritance mapper."""

import concurrent.futures
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

WORKSPACE_SRC = Path("/workspace/src")
LOG_DIR = Path("/logs/verifier")
HELPER_SRC = Path("/tests/verifier_helper.cpp")

MAX_SRC_BYTES = 1024 * 1024  # 1 MiB
MAX_OUT_BYTES = 192 * 1024 * 1024  # 192 MiB
CANDIDATE_COMPILE_TIMEOUT = 120.0
HELPER_COMPILE_TIMEOUT = 60.0
MAPPER_TIMEOUT = 150.0
INTERNAL_ELAPSED_LIMIT = 580.0
N_FAMILIES_PER_REGIME = 6000

FIXED_FILES = {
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

EDITABLE_FILES = {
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

CPP_COMPILE_ORDER = [
    "alignment_utils.cpp",
    "driver.cpp",
    "sequence_utils.cpp",
    "sketch.cpp",
    "sketch_cache.cpp",
]

METRIC_NAMES = ["location", "path", "exhaustion", "junction", "transmission", "dosage"]

LIMITS = {
    0: [0.1016, 0.1671, 0.2867, 0.1469, 0.2114, 0.2923],
    1: [0.0939, 0.1593, 0.3042, 0.1360, 0.2232, 0.3433],
    2: [0.1218, 0.2091, 0.4237, 0.1873, 0.2502, 0.3662],
    3: [0.1495, 0.2565, 0.5018, 0.2333, 0.2653, 0.4060],
    4: [0.1218, 0.2030, 0.3937, 0.1847, 0.2291, 0.2970],
    5: [0.1383, 0.2449, 0.4597, 0.2162, 0.2663, 0.4422],
    "pooled": [0.1235, 0.2105, 0.3950, 0.1899, 0.2423, 0.3570],
}

REGIME_NAMES = {
    0: "paralog_capture_skew",
    1: "multihap_insert_span",
    2: "high_indel_3locus",
    3: "homology_carryover_cascade",
    4: "four_locus_deep_depletion",
    5: "five_hap_joint_stress",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_mapper(mapper_bin: Path, in_path: Path, out_path: Path, cwd: Path):
    """Run candidate mapper with 150s timeout, 2700 MiB AS limit, 192 MiB FSIZE limit."""
    t0 = time.monotonic()
    cmd = [
        "bash",
        "-c",
        'ulimit -v 2764800 -f 393216 && exec "$1" < "$2" > "$3"',
        "_",
        str(mapper_bin),
        str(in_path),
        str(out_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=MAPPER_TIMEOUT,
            text=True,
        )
        elapsed = time.monotonic() - t0
        if proc.returncode != 0:
            return False, elapsed, f"exit code {proc.returncode}: {proc.stderr.strip()[:300]}"
        if not out_path.exists():
            return False, elapsed, "missing output file"
        out_size = out_path.stat().st_size
        if out_size > MAX_OUT_BYTES:
            return False, elapsed, f"output size {out_size} exceeds 192 MiB"
        return True, elapsed, "ok"
    except subprocess.TimeoutExpired:
        elapsed = time.monotonic() - t0
        return False, elapsed, f"timeout after {elapsed:.2f}s (limit {MAPPER_TIMEOUT}s)"
    except Exception as exc:
        elapsed = time.monotonic() - t0
        return False, elapsed, f"execution error: {exc}"


def check_and_stage_sources(stage_dir: Path, cases: list) -> bool:
    ok_all = True
    stage_dir.mkdir(parents=True, exist_ok=True)

    # Check fixed files
    fixed_errors = []
    for fname, expected_hash in FIXED_FILES.items():
        p = WORKSPACE_SRC / fname
        try:
            st = os.lstat(p)
        except OSError:
            fixed_errors.append(f"{fname}: missing")
            continue
        if not stat.S_ISREG(st.st_mode):
            fixed_errors.append(f"{fname}: not a regular file")
            continue
        if st.st_size > MAX_SRC_BYTES:
            fixed_errors.append(f"{fname}: size {st.st_size} > 1 MiB")
            continue
        data = p.read_bytes()
        if sha256_bytes(data) != expected_hash:
            fixed_errors.append(f"{fname}: modified (sha256 mismatch)")
            continue
        (stage_dir / fname).write_bytes(data)

    passed_fixed = len(fixed_errors) == 0
    cases.append({
        "family": "integration_and_integrity",
        "name": "fixed_sources_unmodified",
        "passed": passed_fixed,
        "detail": "ok" if passed_fixed else "; ".join(fixed_errors),
    })
    ok_all = ok_all and passed_fixed

    # Check editable files
    edit_errors = []
    for fname, spec in EDITABLE_FILES.items():
        p = WORKSPACE_SRC / fname
        try:
            st = os.lstat(p)
        except OSError:
            edit_errors.append(f"{fname}: missing")
            continue
        if not stat.S_ISREG(st.st_mode):
            edit_errors.append(f"{fname}: not a regular file")
            continue
        if st.st_size > MAX_SRC_BYTES:
            edit_errors.append(f"{fname}: size {st.st_size} > 1 MiB")
            continue
        data = p.read_bytes()
        h = sha256_bytes(data)
        if h == spec["starter_sha256"]:
            edit_errors.append(f"{fname}: unchanged from starter")
            continue
        plen = spec["prefix_len"]
        if len(data) < plen or sha256_bytes(data[:plen]) != spec["prefix_sha256"]:
            edit_errors.append(f"{fname}: fixed prefix through '#include \"kernel.hpp\"' altered")
            continue
        (stage_dir / fname).write_bytes(data)

    passed_edit = len(edit_errors) == 0
    cases.append({
        "family": "integration_and_integrity",
        "name": "editable_prefixes_and_changes",
        "passed": passed_edit,
        "detail": "ok" if passed_edit else "; ".join(edit_errors),
    })
    ok_all = ok_all and passed_edit
    return ok_all


def compile_binary(cmd: list, cwd: Path, timeout_s: float):
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
            text=True,
        )
        dt = time.monotonic() - t0
        if proc.returncode != 0:
            return False, dt, f"compile rc={proc.returncode}: {proc.stderr.strip()[:400]}"
        return True, dt, f"compiled in {dt:.2f}s"
    except subprocess.TimeoutExpired:
        dt = time.monotonic() - t0
        return False, dt, f"compile timeout after {dt:.2f}s"


def main():
    t_start = time.monotonic()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/bme_verify")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cases = []
    regime_metrics = {}
    pooled_acc = {
        "loc_sum": 0.0, "loc_n": 0,
        "path_sum": 0.0, "path_n": 0,
        "exh_sum": 0.0, "exh_n": 0,
        "junc_sum": 0.0, "junc_n": 0,
        "trans_sum": 0.0, "trans_n": 0,
        "dos_sum": 0.0, "dos_n": 0,
    }

    stage_dir = tmp_dir / "build_src"
    mapper_bin = tmp_dir / "mapper"
    helper_bin = tmp_dir / "verifier_helper"

    # 1. Source integrity & staging
    integrity_ok = check_and_stage_sources(stage_dir, cases)

    # 2. Compile verifier helper
    helper_ok, helper_dt, helper_msg = compile_binary(
        ["g++", "-O3", "-DNDEBUG", "-std=c++17", str(HELPER_SRC), "-o", str(helper_bin)],
        tmp_dir,
        HELPER_COMPILE_TIMEOUT,
    )
    cases.append({
        "family": "integration_and_integrity",
        "name": "verifier_helper_build",
        "passed": helper_ok,
        "detail": helper_msg,
    })

    # 3. Compile candidate mapper from staged original sources
    build_ok = False
    if integrity_ok:
        build_ok, build_dt, build_msg = compile_binary(
            ["g++", "-O3", "-DNDEBUG", "-std=c++17"] + CPP_COMPILE_ORDER + ["-o", str(mapper_bin)],
            stage_dir,
            CANDIDATE_COMPILE_TIMEOUT,
        )
        cases.append({
            "family": "integration_and_integrity",
            "name": "candidate_clean_build",
            "passed": build_ok,
            "detail": build_msg,
        })
    else:
        cases.append({
            "family": "integration_and_integrity",
            "name": "candidate_clean_build",
            "passed": False,
            "detail": "skipped due to source integrity failure",
        })

    can_run = integrity_ok and helper_ok and build_ok

    # 4. Anti-bypass functional sensitivity probe
    if can_run:
        ab_in = tmp_dir / "ab.in"
        ab_truth = tmp_dir / "ab.truth"
        ab_out = tmp_dir / "ab.out"
        subprocess.run([str(helper_bin), "gen-antibypass", str(ab_in), str(ab_truth)], check=True)
        ok_run, dt_ab, msg_ab = run_mapper(mapper_bin, ab_in, ab_out, tmp_dir)
        if ok_run:
            chk = subprocess.run(
                [str(helper_bin), "check-antibypass", str(ab_truth), str(ab_out)],
                capture_output=True, text=True, check=True,
            )
            res = json.loads(chk.stdout)
            cases.append({
                "family": "integration_and_integrity",
                "name": "anti_bypass_sequence_sensitivity",
                "passed": bool(res["passed"]),
                "detail": f"min_true_col_prob={res['min_true_col_prob']:.6f} ({dt_ab:.2f}s)",
            })
        else:
            cases.append({
                "family": "integration_and_integrity",
                "name": "anti_bypass_sequence_sensitivity",
                "passed": False,
                "detail": msg_ab,
            })
        for f in (ab_in, ab_truth, ab_out):
            f.unlink(missing_ok=True)
    else:
        cases.append({
            "family": "integration_and_integrity",
            "name": "anti_bypass_sequence_sensitivity",
            "passed": False,
            "detail": "skipped",
        })

    # 5. Determinism & family isolation probe (<= 1e-12)
    if can_run:
        iso_dir = tmp_dir / "iso"
        iso_dir.mkdir(exist_ok=True)
        subprocess.run([str(helper_bin), "gen-iso", str(iso_dir)], check=True)
        iso_run_ok = True
        iso_err = ""
        for tag in ("a", "b", "c", "d"):
            ok_r, dt_r, msg_r = run_mapper(mapper_bin, iso_dir / f"iso_{tag}.in", iso_dir / f"iso_{tag}.out", tmp_dir)
            if not ok_r:
                iso_run_ok = False
                iso_err = f"iso_{tag}: {msg_r}"
                break
        if iso_run_ok:
            chk = subprocess.run(
                [str(helper_bin), "check-iso", str(iso_dir)],
                capture_output=True, text=True, check=True,
            )
            res = json.loads(chk.stdout)
            cases.append({
                "family": "determinism_and_isolation",
                "name": "iso_outputs_valid",
                "passed": bool(res["valid"]),
                "detail": "valid" if res["valid"] else "probability/link/inventory violation on isolation inputs",
            })
            for key, label in [
                ("repeat_max_diff", "repeat_determinism_1e-12"),
                ("sandwiched_max_diff", "sandwiched_isolation_1e-12"),
                ("preceded_max_diff", "preceded_isolation_1e-12"),
            ]:
                val = float(res[key])
                cases.append({
                    "family": "determinism_and_isolation",
                    "name": label,
                    "passed": val <= 1e-12,
                    "detail": f"max_abs_diff={val:.3e}",
                })
        else:
            for label in ("iso_outputs_valid", "repeat_determinism_1e-12", "sandwiched_isolation_1e-12", "preceded_isolation_1e-12"):
                cases.append({
                    "family": "determinism_and_isolation",
                    "name": label,
                    "passed": False,
                    "detail": iso_err,
                })
        shutil.rmtree(iso_dir, ignore_errors=True)
    else:
        for label in ("iso_outputs_valid", "repeat_determinism_1e-12", "sandwiched_isolation_1e-12", "preceded_isolation_1e-12"):
            cases.append({
                "family": "determinism_and_isolation",
                "name": label,
                "passed": False,
                "detail": "skipped",
            })

    # 6. Unscored adversarial stress & boundary probe suite
    if can_run:
        st_in = tmp_dir / "stress.in"
        st_truth = tmp_dir / "stress.truth"
        st_out = tmp_dir / "stress.out"
        subprocess.run([str(helper_bin), "gen-stress", str(st_in), str(st_truth)], check=True)
        ok_r, dt_s, msg_s = run_mapper(mapper_bin, st_in, st_out, tmp_dir)
        if ok_r:
            chk = subprocess.run(
                [str(helper_bin), "check-stress", str(st_truth), str(st_out)],
                capture_output=True, text=True, check=True,
            )
            res = json.loads(chk.stdout)
            cases.append({
                "family": "unscored_stress_and_boundary",
                "name": "stress_format_and_probabilities",
                "passed": bool(res["format_ok"]) and res["prob_violations"] == 0,
                "detail": f"format_ok={res['format_ok']} prob_viol={res['prob_violations']} max_sum_err={res['max_sum_err']:.3e} ({dt_s:.2f}s) {res['error_msg']}",
            })
            cases.append({
                "family": "unscored_stress_and_boundary",
                "name": "stress_locked_links",
                "passed": bool(res["format_ok"]) and res["link_violations"] == 0,
                "detail": f"link_viol={res['link_violations']} max_link_err={res['max_link_err']:.3e}",
            })
        else:
            for label in ("stress_format_and_probabilities", "stress_locked_links"):
                cases.append({
                    "family": "unscored_stress_and_boundary",
                    "name": label,
                    "passed": False,
                    "detail": msg_s,
                })
        for f in (st_in, st_truth, st_out):
            f.unlink(missing_ok=True)
    else:
        for label in ("stress_format_and_probabilities", "stress_locked_links"):
            cases.append({
                "family": "unscored_stress_and_boundary",
                "name": label,
                "passed": False,
                "detail": "skipped",
            })

    # 7. Six independent hidden scored regimes (6000 families each, up to 2 concurrent invocations)
    def run_one_regime(rid: int):
        in_p = tmp_dir / f"reg_{rid}.in"
        tr_p = tmp_dir / f"reg_{rid}.truth"
        out_p = tmp_dir / f"reg_{rid}.out"
        try:
            tg0 = time.monotonic()
            subprocess.run(
                [str(helper_bin), "gen-regime", str(rid), str(N_FAMILIES_PER_REGIME), str(in_p), str(tr_p)],
                check=True,
            )
            gen_dt = time.monotonic() - tg0
            ok_r, run_dt, msg_r = run_mapper(mapper_bin, in_p, out_p, tmp_dir)
            if not ok_r:
                return rid, False, gen_dt, run_dt, msg_r, None
            ts0 = time.monotonic()
            chk = subprocess.run(
                [str(helper_bin), "score-regime", str(tr_p), str(out_p)],
                capture_output=True, text=True, check=True,
            )
            score_dt = time.monotonic() - ts0
            res = json.loads(chk.stdout)
            return rid, True, gen_dt, run_dt + score_dt, "ok", res
        finally:
            for f in (in_p, tr_p, out_p):
                f.unlink(missing_ok=True)

    regime_results = {}
    if can_run:
        # Longest-first 2-core schedule for minimal total wall time
        schedule = [4, 2, 3, 5, 1, 0]
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(run_one_regime, rid) for rid in schedule]
            for fut in concurrent.futures.as_completed(futs):
                rid, ok_r, gen_dt, run_dt, msg_r, res = fut.result()
                regime_results[rid] = (ok_r, gen_dt, run_dt, msg_r, res)

    all_regimes_scored = True
    for rid in range(6):
        fam_key = f"regime_{rid}_{REGIME_NAMES[rid]}"
        if not can_run or rid not in regime_results:
            all_regimes_scored = False
            cases.append({"family": fam_key, "name": "execution_and_invariants", "passed": False, "detail": "skipped"})
            for mname in METRIC_NAMES:
                cases.append({"family": fam_key, "name": f"sla_{mname}", "passed": False, "detail": "skipped"})
            continue

        ok_r, gen_dt, run_dt, msg_r, res = regime_results[rid]
        if not ok_r or res is None:
            all_regimes_scored = False
            cases.append({"family": fam_key, "name": "execution_and_invariants", "passed": False, "detail": msg_r})
            for mname in METRIC_NAMES:
                cases.append({"family": fam_key, "name": f"sla_{mname}", "passed": False, "detail": "execution failed"})
            continue

        inv_ok = (
            bool(res["format_ok"])
            and res["prob_violations"] == 0
            and res["link_violations"] == 0
            and res["inv_violations"] == 0
            and res["exh_n"] > 0
            and res["junc_n"] > 0
        )
        cases.append({
            "family": fam_key,
            "name": "execution_and_invariants",
            "passed": inv_ok,
            "detail": (
                f"gen={gen_dt:.2f}s run+score={run_dt:.2f}s format_ok={res['format_ok']} "
                f"prob_v={res['prob_violations']} link_v={res['link_violations']} inv_v={res['inv_violations']} "
                f"max_inv={res['max_inv_err']:.3e} max_link={res['max_link_err']:.3e} {res['error_msg']}"
            ),
        })

        if not res["format_ok"] or res["loc_n"] == 0 or res["exh_n"] == 0 or res["junc_n"] == 0:
            all_regimes_scored = False
            for mname in METRIC_NAMES:
                cases.append({"family": fam_key, "name": f"sla_{mname}", "passed": False, "detail": "invalid output"})
            continue

        vals = [
            res["loc_sum"] / res["loc_n"],
            res["path_sum"] / res["path_n"],
            res["exh_sum"] / res["exh_n"],
            res["junc_sum"] / res["junc_n"],
            res["trans_sum"] / res["trans_n"],
            res["dos_sum"] / res["dos_n"],
        ]
        lims = LIMITS[rid]
        regime_metrics[f"regime_{rid}"] = {
            METRIC_NAMES[i]: {
                "value": vals[i],
                "limit": lims[i],
                "headroom_pct": (1.0 - vals[i] / lims[i]) * 100.0,
                "passed": vals[i] <= lims[i],
            }
            for i in range(6)
        }
        regime_metrics[f"regime_{rid}"]["runtime_sec"] = round(run_dt, 3)

        for i, mname in enumerate(METRIC_NAMES):
            passed = vals[i] <= lims[i]
            hr = (1.0 - vals[i] / lims[i]) * 100.0
            cases.append({
                "family": fam_key,
                "name": f"sla_{mname}",
                "passed": passed,
                "detail": f"val={vals[i]:.6f} limit={lims[i]:.4f} headroom={hr:+.2f}%",
            })

        for k in pooled_acc:
            pooled_acc[k] += res[k]

    # 8. Pooled SLA & global elapsed time check
    if can_run and all_regimes_scored and pooled_acc["loc_n"] > 0 and pooled_acc["exh_n"] > 0 and pooled_acc["junc_n"] > 0:
        pvals = [
            pooled_acc["loc_sum"] / pooled_acc["loc_n"],
            pooled_acc["path_sum"] / pooled_acc["path_n"],
            pooled_acc["exh_sum"] / pooled_acc["exh_n"],
            pooled_acc["junc_sum"] / pooled_acc["junc_n"],
            pooled_acc["trans_sum"] / pooled_acc["trans_n"],
            pooled_acc["dos_sum"] / pooled_acc["dos_n"],
        ]
        plims = LIMITS["pooled"]
        regime_metrics["pooled"] = {
            METRIC_NAMES[i]: {
                "value": pvals[i],
                "limit": plims[i],
                "headroom_pct": (1.0 - pvals[i] / plims[i]) * 100.0,
                "passed": pvals[i] <= plims[i],
            }
            for i in range(6)
        }
        for i, mname in enumerate(METRIC_NAMES):
            passed = pvals[i] <= plims[i]
            hr = (1.0 - pvals[i] / plims[i]) * 100.0
            cases.append({
                "family": "pooled_sla",
                "name": f"pooled_{mname}",
                "passed": passed,
                "detail": f"val={pvals[i]:.6f} limit={plims[i]:.4f} headroom={hr:+.2f}%",
            })
    else:
        for mname in METRIC_NAMES:
            cases.append({
                "family": "pooled_sla",
                "name": f"pooled_{mname}",
                "passed": False,
                "detail": "incomplete scored regimes",
            })

    total_elapsed = time.monotonic() - t_start
    cases.append({
        "family": "pooled_sla",
        "name": "internal_elapsed_time_580s",
        "passed": total_elapsed <= INTERNAL_ELAPSED_LIMIT,
        "detail": f"elapsed={total_elapsed:.2f}s limit={INTERNAL_ELAPSED_LIMIT:.1f}s",
    })

    # Aggregate results
    families = {}
    for c in cases:
        f = c["family"]
        if f not in families:
            families[f] = {"total": 0, "pass": 0, "fail": 0}
        families[f]["total"] += 1
        if c["passed"]:
            families[f]["pass"] += 1
        else:
            families[f]["fail"] += 1

    total_cnt = len(cases)
    pass_cnt = sum(1 for c in cases if c["passed"])
    fail_cnt = total_cnt - pass_cnt
    reward = 1.0 if (total_cnt > 0 and fail_cnt == 0) else 0.0

    results = {
        "counts": {"total": total_cnt, "pass": pass_cnt, "fail": fail_cnt},
        "elapsed_sec": round(total_elapsed, 3),
        "reward": reward,
        "families": families,
        "metrics": regime_metrics,
        "cases": cases,
    }

    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n")
    print(f"Verifier complete: pass={pass_cnt}/{total_cnt} fail={fail_cnt} elapsed={total_elapsed:.2f}s reward={reward:.1f}")


if __name__ == "__main__":
    main()
