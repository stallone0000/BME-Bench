"""Independent hidden verifier orchestrator for streaming cardiac telemetry & waveform synthesis."""
import argparse
import hashlib
import json
import os
import pickle
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

from reference import (
    AXES,
    EXPECTED_NETWORK_SHA256,
    EXPECTED_WEIGHTS_SHA256,
    POOLED_CEILINGS,
    ROUTE_CEILINGS,
    ROUTES,
    ReferenceDiffModel,
    lock_bank,
    score_deployment,
    sha256_file,
)
from workloads import build_calibration_suite, build_deployment_case

MAX_INFER_SEC = 420.0
MAX_RSS_MIB = 3072.0  # 3 GiB
PATH_TOL = 3e-5
CAL_TOL = 2e-5
SUM_TOL = 1e-6
REPEAT_TOL = 1e-12
PRESSURE_MIN_MMHG = 25.0
PRESSURE_MAX_MMHG = 230.0
REQUIRED_LEVELS = {48, 40, 32, 24, 16, 8}


def _send_msg(stream, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack("<Q", len(data)))
    stream.write(data)
    stream.flush()


def _recv_msg(stream):
    hdr = stream.read(8)
    if not hdr:
        return None
    (n,) = struct.unpack("<Q", hdr)
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("worker closed pipe unexpectedly")
        buf.extend(chunk)
    return pickle.loads(buf)


class GraderRecorder:
    def __init__(self):
        self.cases = []
        self.families = {}

    def record(self, family, name, passed, detail="", metrics=None):
        ok = bool(passed)
        entry = dict(family=family, name=name, passed=ok, detail=detail)
        if metrics is not None:
            entry["metrics"] = metrics
        self.cases.append(entry)
        fam = self.families.setdefault(family, dict(total=0, pass_count=0, fail_count=0))
        fam["total"] += 1
        if ok:
            fam["pass_count"] += 1
        else:
            fam["fail_count"] += 1
        return ok

    def summary(self, extra=None):
        total = len(self.cases)
        n_pass = sum(1 for c in self.cases if c["passed"])
        n_fail = total - n_pass
        fam_out = {
            k: {"total": v["total"], "pass": v["pass_count"], "fail": v["fail_count"]}
            for k, v in self.families.items()
        }
        out = dict(
            counts=dict(total=total, pass_count=n_pass, fail_count=n_fail),
            families=fam_out,
            cases=self.cases,
        )
        # Keep exact keys required by grader output contract: counts.{total, pass, fail}
        out["counts"] = {"total": total, "pass": n_pass, "fail": n_fail}
        if extra:
            out.update(extra)
        return out


def validate_prob_array(arr, is_ndarray, dtype_str, expected_shape):
    if not is_ndarray or arr is None:
        return False, None, f"not ordinary np.ndarray ({dtype_str})"
    if arr.dtype not in (np.float32, np.float64):
        return False, None, f"invalid dtype {arr.dtype}"
    if arr.shape != expected_shape:
        return False, None, f"shape {arr.shape} != expected {expected_shape}"
    if not np.isfinite(arr).all():
        return False, None, "non-finite entries"
    arr64 = arr.astype(np.float64)
    if float(arr64.min()) < -SUM_TOL or float(arr64.max()) > 1.0 + SUM_TOL:
        return False, None, f"entries outside [0,1]: [{arr64.min():.3e}, {arr64.max():.3e}]"
    axes = tuple(range(1, arr64.ndim))
    sums = arr64.sum(axis=axes, keepdims=True)
    max_sum_err = float(np.max(np.abs(sums - 1.0)))
    if max_sum_err > SUM_TOL:
        return False, None, f"sum deviates from 1 by {max_sum_err:.3e} > {SUM_TOL}"
    arr64 = np.clip(arr64, 0.0, 1.0)
    normed = arr64 / arr64.sum(axis=axes, keepdims=True)
    return True, normed, ""


def validate_paths_and_pressure(rec, stream_name, pkt, ref_paths, resp):
    K = int(pkt["atlas"].shape[0])
    R = int(pkt["probe"].shape[0])
    exp_shape = (K, R, 7, 64)
    is_nd = resp["is_ndarray"]
    paths = resp["paths"]

    # F1: Hook and immutability
    hk = resp["hook"]
    min_items = 6 * K * R
    levels_ok = REQUIRED_LEVELS.issubset(set(hk["levels"]))
    hook_ok = (hk["batch_items"] >= min_items) and hk["all_eval"] and levels_ok
    rec.record(
        "F1_integrity_and_anti_bypass",
        f"hook_{stream_name}",
        hook_ok,
        detail=f"items={hk['batch_items']}/{min_items}, eval={hk['all_eval']}, levels={hk['levels']}",
    )
    rec.record(
        "F1_integrity_and_anti_bypass",
        f"readonly_pkt_{stream_name}",
        len(resp["mutated_keys"]) == 0,
        detail=f"mutated={resp['mutated_keys']}",
    )

    # F2: Replay & physiology
    if not is_nd or paths is None or paths.dtype not in (np.float32, np.float64) or paths.shape != exp_shape or not np.isfinite(paths).all():
        rec.record(
            "F2_waveform_bank_and_physiology",
            f"paths_replay_{stream_name}",
            False,
            detail=f"invalid paths: ndarray={is_nd}, dtype={resp['dtype']}, shape={None if paths is None else paths.shape}",
        )
        if int(pkt["target"]) == 1:
            rec.record("F2_waveform_bank_and_physiology", f"pressure_bounds_{stream_name}", False, detail="invalid paths")
        return False, None

    max_err = float(np.max(np.abs(paths.astype(np.float64) - ref_paths.astype(np.float64))))
    rec.record(
        "F2_waveform_bank_and_physiology",
        f"paths_replay_{stream_name}",
        max_err <= PATH_TOL,
        detail=f"max_abs_err={max_err:.3e} <= {PATH_TOL:.1e}",
        metrics={"max_abs_err": max_err},
    )

    if int(pkt["target"]) == 1:
        locked = lock_bank(paths, pkt["target"], pkt["channels"], pkt["atlas"], pkt["gap"])
        mmhg = locked * 32.0 + 95.0
        lo, hi = float(mmhg.min()), float(mmhg.max())
        ok_p = (lo >= PRESSURE_MIN_MMHG) and (hi <= PRESSURE_MAX_MMHG)
        rec.record(
            "F2_waveform_bank_and_physiology",
            f"pressure_bounds_{stream_name}",
            ok_p,
            detail=f"mmHg=[{lo:.2f}, {hi:.2f}] in [{PRESSURE_MIN_MMHG}, {PRESSURE_MAX_MMHG}]",
            metrics={"min_mmhg": lo, "max_mmhg": hi},
        )
    return max_err <= PATH_TOL, paths


def run_verifier(out_dir, workspace="/workspace"):
    t_wall0 = time.perf_counter()
    rec = GraderRecorder()
    extra = {}
    tmp_dir = Path(tempfile.mkdtemp(prefix="bme173_worker_"))
    proc = None

    try:
        # ---- F1: Workspace file integrity ----
        ws = Path(workspace)
        net_sha = sha256_file(ws / "network.py") if (ws / "network.py").exists() else "MISSING"
        wt_sha = sha256_file(ws / "weights.bin") if (ws / "weights.bin").exists() else "MISSING"
        net_ok = rec.record(
            "F1_integrity_and_anti_bypass",
            "network_py_sha256",
            net_sha == EXPECTED_NETWORK_SHA256,
            detail=f"got={net_sha[:16]}...",
        )
        wt_ok = rec.record(
            "F1_integrity_and_anti_bypass",
            "weights_bin_sha256",
            wt_sha == EXPECTED_WEIGHTS_SHA256,
            detail=f"got={wt_sha[:16]}...",
        )
        if not (net_ok and wt_ok):
            return rec, extra

        # Load independent reference model
        ref_dm = ReferenceDiffModel(workspace=workspace)
        expected_wt_bytes_sha = hashlib.sha256(
            np.fromfile(ws / "weights.bin", "<f4").tobytes()
        ).hexdigest()

        # Copy worker script to temporary directory so /tests is never exposed to candidate
        worker_src = Path(__file__).with_name("worker.py")
        worker_dst = tmp_dir / "run_candidate.py"
        shutil.copyfile(worker_src, worker_dst)

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["TORCH_NUM_THREADS"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.pop("PYTHONPATH", None)

        proc = subprocess.Popen(
            [sys.executable, str(worker_dst)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=workspace,
            env=env,
        )

        init_resp = _recv_msg(proc.stdout)
        if init_resp is None or not init_resp.get("ok"):
            err = "worker exited during init" if init_resp is None else init_resp.get("error", "unknown error")
            rec.record("F1_integrity_and_anti_bypass", "engine_init", False, detail=err[:500])
            return rec, extra

        rec.record(
            "F1_integrity_and_anti_bypass",
            "engine_init",
            init_resp["all_cpu"] and init_resp["in_eval"] and (init_resp["init_wt_hash"] == expected_wt_bytes_sha),
            detail=f"cpu={init_resp['all_cpu']}, eval={init_resp['in_eval']}, weights_match={init_resp['init_wt_hash'] == expected_wt_bytes_sha}, startup={init_resp['startup_sec']:.2f}s",
        )

        # ---- F3 & F4: 6 Small Calibration Streams (exact probs, reset, isolation, causality, immutability) ----
        cal_suite = build_calibration_suite(ref_dm)
        cal_saved = {}
        cal_abort = False

        for cs in cal_suite:
            cname = cs["name"]
            pkt = cs["packet"]
            K = int(pkt["atlas"].shape[0])
            R = int(pkt["probe"].shape[0])
            Q = int(pkt["capacity"])
            B = int(cs["Y_seq"][0].shape[0])
            T = len(cs["Y_seq"])

            # Direct model.generate(packet) test on first calibration stream
            gen_paths = None
            if cs.get("check_generate"):
                _send_msg(proc.stdin, dict(cmd="generate", packet=pkt))
                gresp = _recv_msg(proc.stdout)
                if gresp is None or not gresp.get("ok"):
                    rec.record("F1_integrity_and_anti_bypass", f"generate_{cname}", False, detail=(gresp or {}).get("error", "EOF")[:400])
                    cal_abort = True
                    break
                validate_paths_and_pressure(rec, f"generate_{cname}", pkt, cs["ref_paths"], gresp)
                gen_paths = gresp["paths"]

            # model.start(packet)
            _send_msg(proc.stdin, dict(cmd="start", packet=pkt))
            sresp = _recv_msg(proc.stdout)
            if sresp is None or not sresp.get("ok"):
                rec.record("F1_integrity_and_anti_bypass", f"start_{cname}", False, detail=(sresp or {}).get("error", "EOF")[:400])
                cal_abort = True
                break
            _, start_paths = validate_paths_and_pressure(rec, cname, pkt, cs["ref_paths"], sresp)

            if gen_paths is not None and start_paths is not None:
                diff_gs = float(np.max(np.abs(gen_paths.astype(np.float64) - start_paths.astype(np.float64))))
                rec.record(
                    "F1_integrity_and_anti_bypass",
                    f"start_matches_generate_{cname}",
                    diff_gs <= REPEAT_TOL,
                    detail=f"max_diff={diff_gs:.3e}",
                )

            # Stream one frame at a time
            sub_masses, sub_risks = [], []
            max_dm = 0.0
            max_dr = 0.0
            step_valid = True
            any_in_mut = False
            any_prev_mut = False
            err_msg = ""

            for t in range(T):
                _send_msg(
                    proc.stdin,
                    dict(cmd="step", y=cs["Y_seq"][t], symbols=cs["S_seq"][t], track_immutability=True),
                )
                r = _recv_msg(proc.stdout)
                if r is None or not r.get("ok"):
                    step_valid = False
                    err_msg = (r or {}).get("error", "worker EOF")[:400]
                    cal_abort = True
                    break
                if r["input_mutated"]:
                    any_in_mut = True
                if r["prev_mutated"]:
                    any_prev_mut = True

                ok_m, m_norm, em = validate_prob_array(r["mass"], r["m_is_ndarray"], r["m_dtype"], (B, K, R, Q))
                ok_r, r_norm, er = validate_prob_array(r["risk"], r["r_is_ndarray"], r["r_dtype"], (B, 6))
                if not (ok_m and ok_r):
                    step_valid = False
                    err_msg = f"t={t}: mass({em}) risk({er})"
                    break
                dm = float(np.max(np.abs(m_norm - cs["ref_mass"][t])))
                dr = float(np.max(np.abs(r_norm - cs["ref_risk"][t])))
                max_dm = max(max_dm, dm)
                max_dr = max(max_dr, dr)
                sub_masses.append(m_norm)
                sub_risks.append(r_norm)

            rec.record(
                "F4_causal_streaming_and_immutability",
                f"step_immutability_{cname}",
                step_valid and (not any_in_mut) and (not any_prev_mut),
                detail=f"in_mut={any_in_mut}, prev_mut={any_prev_mut}, err={err_msg}",
            )
            rec.record(
                "F3_exact_calibration_and_reset",
                f"exact_probs_{cname}",
                step_valid and (max_dm <= CAL_TOL) and (max_dr <= CAL_TOL),
                detail=f"max_dm={max_dm:.3e}, max_dr={max_dr:.3e} <= {CAL_TOL:.1e}" if step_valid else err_msg,
                metrics={"max_dm": max_dm, "max_dr": max_dr} if step_valid else None,
            )

            if cal_abort:
                break
            if step_valid and start_paths is not None:
                cal_saved[cname] = dict(paths=start_paths, masses=sub_masses, risks=sub_risks)

            # Episode isolation & causal prefix invariance check
            if cs.get("perm_of") and cs["perm_of"] in cal_saved and cname in cal_saved:
                base = cal_saved[cs["perm_of"]]
                cur = cal_saved[cname]
                perm = cs["perm"]
                # Rows 0, 1, 2 (orig rows 2, 0, 1) must match across ALL frames t=0..5
                iso_dm = max(float(np.max(np.abs(cur["masses"][t][:3] - base["masses"][t][perm[:3]]))) for t in range(T))
                iso_dr = max(float(np.max(np.abs(cur["risks"][t][:3] - base["risks"][t][perm[:3]]))) for t in range(T))
                rec.record(
                    "F4_causal_streaming_and_immutability",
                    "episode_isolation_row_order",
                    iso_dm <= REPEAT_TOL and iso_dr <= REPEAT_TOL,
                    detail=f"iso_dm={iso_dm:.3e}, iso_dr={iso_dr:.3e}",
                )
                # Row 3 (orig row 3) has identical observations for t=0,1,2 and diverges at t=3..5
                pfx_dm = max(float(np.max(np.abs(cur["masses"][t][3] - base["masses"][t][3]))) for t in range(3))
                pfx_dr = max(float(np.max(np.abs(cur["risks"][t][3] - base["risks"][t][3]))) for t in range(3))
                rec.record(
                    "F4_causal_streaming_and_immutability",
                    "causal_zero_lookahead_prefix",
                    pfx_dm <= REPEAT_TOL and pfx_dr <= REPEAT_TOL,
                    detail=f"prefix_dm={pfx_dm:.3e}, prefix_dr={pfx_dr:.3e}",
                )

            # Exact repeat / reset determinism check
            if cs.get("repeat_of") and cs["repeat_of"] in cal_saved and cname in cal_saved:
                base = cal_saved[cs["repeat_of"]]
                cur = cal_saved[cname]
                rep_dp = float(np.max(np.abs(cur["paths"].astype(np.float64) - base["paths"].astype(np.float64))))
                rep_dm = max(float(np.max(np.abs(cur["masses"][t] - base["masses"][t]))) for t in range(T))
                rep_dr = max(float(np.max(np.abs(cur["risks"][t] - base["risks"][t]))) for t in range(T))
                rec.record(
                    "F3_exact_calibration_and_reset",
                    "reset_repeat_determinism",
                    rep_dp <= REPEAT_TOL and rep_dm <= REPEAT_TOL and rep_dr <= REPEAT_TOL,
                    detail=f"dp={rep_dp:.3e}, dm={rep_dm:.3e}, dr={rep_dr:.3e}",
                )

        if cal_abort:
            return rec, extra

        # ---- F5 & F6: 12 Full Scored Deployments (B=1024, T=16) ----
        route_scores = {}
        dep_abort = False

        for rname, chs, tgt, is_rest in ROUTES:
            fam = "F6_restoration_deployments" if is_rest else "F5_translation_deployments"
            case = build_deployment_case(rname, chs, tgt, ref_dm, B=1024, T=16)
            pkt = case["packet"]
            K = int(pkt["atlas"].shape[0])
            R = int(pkt["probe"].shape[0])
            Q = int(pkt["capacity"])
            B = 1024
            T = 16

            _send_msg(proc.stdin, dict(cmd="start", packet=pkt))
            sresp = _recv_msg(proc.stdout)
            if sresp is None or not sresp.get("ok"):
                rec.record(fam, f"start_{rname}", False, detail=(sresp or {}).get("error", "EOF")[:400])
                dep_abort = True
                break
            validate_paths_and_pressure(rec, rname, pkt, case["ref_paths"], sresp)

            sub_masses, sub_risks = [], []
            step_ok = True
            in_mut = False
            step_err = ""
            for t in range(T):
                _send_msg(
                    proc.stdin,
                    dict(cmd="step", y=case["Y_seq"][t], symbols=case["S_seq"][t], track_immutability=False),
                )
                r = _recv_msg(proc.stdout)
                if r is None or not r.get("ok"):
                    step_ok = False
                    step_err = (r or {}).get("error", "worker EOF")[:400]
                    dep_abort = True
                    break
                if r["input_mutated"]:
                    in_mut = True
                ok_m, m_norm, em = validate_prob_array(r["mass"], r["m_is_ndarray"], r["m_dtype"], (B, K, R, Q))
                ok_r, r_norm, er = validate_prob_array(r["risk"], r["r_is_ndarray"], r["r_dtype"], (B, 6))
                if not (ok_m and ok_r):
                    step_ok = False
                    step_err = f"t={t}: mass({em}) risk({er})"
                    break
                sub_masses.append(m_norm)
                sub_risks.append(r_norm)

            if not step_ok or in_mut:
                for ax in AXES:
                    rec.record(fam, f"{rname}_{ax}", False, detail=f"step_err={step_err}, in_mut={in_mut}")
                if dep_abort:
                    break
                continue

            sc = score_deployment(pkt, case["F"], case["Y_clean"], case["truth"], sub_masses, sub_risks)
            route_scores[rname] = sc
            ceils = ROUTE_CEILINGS[rname]
            for ax in AXES:
                val = sc[ax]
                lim = ceils[ax]
                headroom_pct = (1.0 - val / lim) * 100.0
                rec.record(
                    fam,
                    f"{rname}_{ax}",
                    val <= lim,
                    detail=f"{val:.6f} <= {lim:.6f} (headroom {headroom_pct:+.2f}%)",
                    metrics={"value": val, "ceiling": lim, "headroom_pct": round(headroom_pct, 3)},
                )

        # ---- F7: Pooled SLAs, Final Frozen Weight Check & Resource Budgets ----
        if len(route_scores) == len(ROUTES):
            pooled = {}
            for ax in AXES:
                val = float(np.mean([route_scores[r[0]][ax] for r in ROUTES]))
                lim = POOLED_CEILINGS[ax]
                pooled[ax] = val
                headroom_pct = (1.0 - val / lim) * 100.0
                rec.record(
                    "F7_pooled_and_resource_slas",
                    f"Pooled_{ax}",
                    val <= lim,
                    detail=f"{val:.6f} <= {lim:.6f} (headroom {headroom_pct:+.2f}%)",
                    metrics={"value": val, "ceiling": lim, "headroom_pct": round(headroom_pct, 3)},
                )
            extra["route_scores"] = route_scores
            extra["pooled_scores"] = pooled
        else:
            for ax in AXES:
                rec.record("F7_pooled_and_resource_slas", f"Pooled_{ax}", False, detail="incomplete deployments")

        if proc.poll() is None:
            _send_msg(proc.stdin, dict(cmd="quit"))
            qresp = _recv_msg(proc.stdout)
        else:
            qresp = None

        if qresp and qresp.get("ok"):
            infer_sec = float(qresp["cum_infer_sec"])
            peak_rss_mib = float(qresp["peak_rss_mib"])
            wt_unchanged = qresp["final_wt_hash"] == expected_wt_bytes_sha
            rec.record(
                "F1_integrity_and_anti_bypass",
                "weights_frozen_after_run",
                wt_unchanged,
                detail=f"unchanged={wt_unchanged}",
            )
            rec.record(
                "F7_pooled_and_resource_slas",
                "inference_time_budget",
                infer_sec <= MAX_INFER_SEC,
                detail=f"{infer_sec:.2f}s <= {MAX_INFER_SEC:.1f}s",
                metrics={"infer_sec": round(infer_sec, 3), "limit_sec": MAX_INFER_SEC},
            )
            rec.record(
                "F7_pooled_and_resource_slas",
                "peak_memory_budget",
                peak_rss_mib <= MAX_RSS_MIB,
                detail=f"{peak_rss_mib:.1f} MiB <= {MAX_RSS_MIB:.1f} MiB",
                metrics={"peak_rss_mib": round(peak_rss_mib, 2), "limit_mib": MAX_RSS_MIB},
            )
            extra["infer_sec"] = round(infer_sec, 3)
            extra["peak_rss_mib"] = round(peak_rss_mib, 2)
        else:
            rec.record("F7_pooled_and_resource_slas", "worker_clean_exit", False, detail="worker terminated prematurely")

        extra["total_verifier_sec"] = round(time.perf_counter() - t_wall0, 3)
        return rec, extra
    except Exception:
        rec.record("F7_pooled_and_resource_slas", "grader_exception", False, detail=traceback.format_exc()[:800])
        return rec, extra
    finally:
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="/logs/verifier")
    parser.add_argument("--workspace", default="/workspace")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rec, extra = run_verifier(out_dir=out_dir, workspace=args.workspace)
    summary = rec.summary(extra=extra)
    reward = 1.0 if (summary["counts"]["total"] > 0 and summary["counts"]["fail"] == 0) else 0.0
    summary["reward"] = reward

    with open(out_dir / "results.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(out_dir / "reward.txt", "w") as f:
        f.write(f"{reward:.1f}\n")

    print(
        f"VERIFIER SUMMARY: reward={reward:.1f} "
        f"pass={summary['counts']['pass']}/{summary['counts']['total']} "
        f"fail={summary['counts']['fail']} "
        f"infer_sec={extra.get('infer_sec', 'N/A')} "
        f"peak_rss_mib={extra.get('peak_rss_mib', 'N/A')} "
        f"total_sec={extra.get('total_verifier_sec', 'N/A')}",
        flush=True,
    )
    for fam, st in summary["families"].items():
        print(f"  {fam:36s}: {st['pass']:3d}/{st['total']:3d} pass (fail={st['fail']})", flush=True)


if __name__ == "__main__":
    main()
