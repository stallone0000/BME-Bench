"""Main independent hidden verifier for bme-175."""
import argparse
import hashlib
import json
import os
import pickle
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from generator import (
    N_BINS,
    N_CELLS,
    PANELS_PER_REGIME,
    REGIMES,
    generate_graded_panel,
    generate_probe_panel,
)
from scoring import (
    POOLED_LIMITS,
    REGIME_LIMITS,
    aggregate_metrics,
    check_limits,
    score_panel,
    validate_runs_and_decode,
)

# Exact protected hashes from starter environment
EXPECTED_PIPELINE_LEN = 783
EXPECTED_PIPELINE_SHA256 = "1ed7449717a89c1bdf33b35dea3549404f4a34269d782777036842f95e5d4ebe"
EXPECTED_PRE_PREFIX_LEN = 897
EXPECTED_PRE_PREFIX_SHA256 = "dd463facfaac661cdd8164b120a9716e6212a2c2007568421aeb449df01f28a6"
EXPECTED_POST_PREFIX_LEN = 1907
EXPECTED_POST_PREFIX_SHA256 = "f88dba16cce165551538ae4f399cf2d7b1362bea460043b026d1b21b2877f4e2"

MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB
MAX_WALL_SEC = 570.0


def _read_exact(fd: int, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            raise EOFError("worker closed pipe unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def _send_msg(fd: int, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("!Q", len(payload))
    view = memoryview(hdr + payload)
    sent = 0
    while sent < len(view):
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("short write to worker")
        sent += n


def _recv_msg(fd: int):
    hdr = _read_exact(fd, 8)
    (length,) = struct.unpack("!Q", hdr)
    return pickle.loads(_read_exact(fd, length))


def check_source_prefixes(submission_dir: Path) -> list:
    errors = []
    pipe_p = submission_dir / "pipeline.py"
    pre_p = submission_dir / "preprocessing.py"
    post_p = submission_dir / "postprocessing.py"

    for p in (pipe_p, pre_p, post_p):
        if not p.is_file():
            errors.append(f"missing required file: {p.name}")
    if errors:
        return errors

    pipe_b = pipe_p.read_bytes()
    if len(pipe_b) != EXPECTED_PIPELINE_LEN or hashlib.sha256(pipe_b).hexdigest() != EXPECTED_PIPELINE_SHA256:
        errors.append("pipeline.py modified from protected starter file")

    pre_b = pre_p.read_bytes()
    if (
        len(pre_b) < EXPECTED_PRE_PREFIX_LEN
        or hashlib.sha256(pre_b[:EXPECTED_PRE_PREFIX_LEN]).hexdigest() != EXPECTED_PRE_PREFIX_SHA256
    ):
        errors.append("preprocessing.py modified above or at # EDIT BELOW marker")

    post_b = post_p.read_bytes()
    if (
        len(post_b) < EXPECTED_POST_PREFIX_LEN
        or hashlib.sha256(post_b[:EXPECTED_POST_PREFIX_LEN]).hexdigest() != EXPECTED_POST_PREFIX_SHA256
    ):
        errors.append("postprocessing.py modified above or at # EDIT BELOW marker")

    return errors


class WorkerClient:
    def __init__(self, submission_dir: Path, work_dir: Path):
        self.cmd_r, self.cmd_w = os.pipe()
        self.res_r, self.res_w = os.pipe()
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        worker_script = str(Path(__file__).resolve().parent / "isolated_worker.py")
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-I",
                worker_script,
                "--submission-dir",
                str(submission_dir),
                "--work-dir",
                str(work_dir),
                "--cmd-fd",
                str(self.cmd_r),
                "--res-fd",
                str(self.res_w),
            ],
            pass_fds=(self.cmd_r, self.res_w),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=env,
        )
        os.close(self.cmd_r)
        os.close(self.res_w)
        self.init_resp = _recv_msg(self.res_r)

    def request(self, payload: dict) -> dict:
        _send_msg(self.cmd_w, payload)
        return _recv_msg(self.res_r)

    def close(self):
        try:
            _send_msg(self.cmd_w, {"cmd": "shutdown"})
            _recv_msg(self.res_r)
        except Exception:
            pass
        for fd in (self.cmd_w, self.res_r):
            try:
                os.close(fd)
            except Exception:
                pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
            self.proc.wait()


def _make_synthetic_prob_tensor(c: int = 16, m: int = 128):
    """Independent clean probability tensor with obvious (2,0) and (3,1) events."""
    ll = np.full((c, m, 7, 3), -8.0, dtype=np.float64)
    # Strong diploid (1,1) background everywhere (amp=0)
    ll[:, :, 1, 0] = 0.0
    # Shared (2,0) event on cells 0..7, bins 15..35
    ll[0:8, 15:36, 1, 0] = -8.0
    ll[0:8, 15:36, 2, :] = 0.0
    # Private (3,1) event on cell 10, bins 80..100
    ll[10, 80:101, 1, 0] = -8.0
    ll[10, 80:101, 6, 0] = 0.0
    flat = ll.reshape(c, m, 21)
    flat -= flat.max(axis=-1, keepdims=True)
    p = np.exp(flat)
    p /= p.sum(axis=-1, keepdims=True)
    group = np.array([101] * 8 + [202] * 8, dtype=np.int64)
    return p.reshape(c, m, 7, 3), group


def write_results(out_dir: Path, payload: dict, reward: float):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    (out_dir / "reward.txt").write_text(f"{reward:.1f}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission-dir", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    t_start = time.perf_counter()
    submission_dir = Path(args.submission_dir)
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)

    stream = hashlib.sha256()
    cases = []
    families = {}

    def record_case(family: str, name: str, passed: bool, detail: str = "", metrics: dict = None):
        entry = {"family": family, "name": name, "pass": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)
        fam = families.setdefault(family, {"pass": 0, "fail": 0, "status": "pass"})
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["status"] = "fail"

    # ------------------------------------------------------------------
    # Family 0: Source prefix & driver integrity
    # ------------------------------------------------------------------
    prefix_errors = check_source_prefixes(submission_dir)
    record_case(
        "integrity_and_anti_bypass",
        "protected_prefixes_and_driver",
        len(prefix_errors) == 0,
        "; ".join(prefix_errors) if prefix_errors else "exact sha256 match",
    )
    if prefix_errors:
        payload = {
            "counts": {
                "total": len(cases),
                "pass": sum(1 for c in cases if c["pass"]),
                "fail": sum(1 for c in cases if not c["pass"]),
            },
            "families": families,
            "cases": cases,
            "elapsed_sec": round(time.perf_counter() - t_start, 3),
        }
        write_results(out_dir, payload, 0.0)
        return

    worker = None
    try:
        worker = WorkerClient(submission_dir, work_dir)
        if not worker.init_resp.get("ok"):
            record_case(
                "integrity_and_anti_bypass",
                "isolated_import",
                False,
                worker.init_resp.get("error", "import failed"),
            )
            raise RuntimeError("worker init failed")

        init_errs = worker.init_resp.get("init_errors", [])
        record_case(
            "integrity_and_anti_bypass",
            "isolated_import_and_hooks",
            len(init_errs) == 0,
            "; ".join(init_errs) if init_errs else "clean isolated import",
        )

        # Stage-isolation / anti-side-channel probe:
        # 1) call(A) baseline
        probe_a, _ = generate_probe_panel("stage_a")
        probe_b, _ = generate_probe_panel("stage_b")

        resp_call_a = worker.request({"cmd": "call", "data": probe_a})
        if not resp_call_a.get("ok"):
            record_case("integrity_and_anti_bypass", "stage_isolation_call_a", False, resp_call_a.get("error", ""))
            raise RuntimeError("probe A call failed")
        runs_a_direct = resp_call_a["result"]
        try:
            validate_runs_and_decode(runs_a_direct, probe_a["A"].shape[0], probe_a["A"].shape[1])
            record_case("integrity_and_anti_bypass", "stage_isolation_call_a_legal", True, f"runs={len(runs_a_direct)}")
        except ValueError as exc:
            record_case("integrity_and_anti_bypass", "stage_isolation_call_a_legal", False, str(exc))
            raise RuntimeError(f"probe A returned illegal runs: {exc}")

        # 2) evidence(A), then evidence(B) to overwrite any hidden global cache, then infer_ploidy(ll_A)
        resp_ev_a = worker.request({"cmd": "evidence", "data": probe_a})
        resp_ev_b = worker.request({"cmd": "evidence", "data": probe_b})
        if not (resp_ev_a.get("ok") and resp_ev_b.get("ok")):
            err = resp_ev_a.get("error", "") + " " + resp_ev_b.get("error", "")
            record_case("integrity_and_anti_bypass", "stage_isolation_evidence", False, err.strip())
            raise RuntimeError("evidence probe failed")

        ll_a = resp_ev_a["result"]
        ll_b = resp_ev_b["result"]
        ev_valid = (
            type(ll_a) is np.ndarray
            and ll_a.shape == (16, 128, 7, 3)
            and ll_a.dtype == np.float64
            and np.isfinite(ll_a).all()
            and float(np.ptp(ll_a)) > 1e-3
            and type(ll_b) is np.ndarray
            and ll_b.shape == (16, 128, 7, 3)
            and ll_b.dtype == np.float64
            and np.isfinite(ll_b).all()
            and float(np.ptp(ll_b)) > 1e-3
        )
        record_case(
            "integrity_and_anti_bypass",
            "evidence_tensor_informative",
            ev_valid,
            f"ptp_a={float(np.ptp(ll_a)):.3f}, ptp_b={float(np.ptp(ll_b)):.3f}" if isinstance(ll_a, np.ndarray) else "invalid tensor",
        )

        # Now invoke postprocessing on ll_a AFTER evidence(B) was the last call to preprocessing!
        resp_post_a = worker.request({"cmd": "infer_ploidy", "ll": ll_a, "group": probe_a["group"]})
        if not resp_post_a.get("ok"):
            record_case("integrity_and_anti_bypass", "stage_isolation_no_side_channel", False, resp_post_a.get("error", ""))
        else:
            runs_a_isolated = resp_post_a["result"]
            same = isinstance(runs_a_isolated, np.ndarray) and np.array_equal(runs_a_direct, runs_a_isolated)
            record_case(
                "integrity_and_anti_bypass",
                "stage_isolation_no_side_channel",
                same,
                "postprocessing depends only on declared tensor" if same else "side-channel mismatch after interleaved evidence(B)",
            )

        # 3) Direct synthetic prob tensor -> post.segment independence check
        syn_prob, syn_group = _make_synthetic_prob_tensor(16, 128)
        resp_seg = worker.request({"cmd": "segment", "prob": syn_prob, "group": syn_group})
        if not resp_seg.get("ok"):
            record_case("integrity_and_anti_bypass", "direct_segment_independence", False, resp_seg.get("error", ""))
        else:
            seg_out = resp_seg["result"]
            seg_legal = False
            seg_err = ""
            if (
                type(seg_out) is np.ndarray
                and seg_out.shape == (16, 128)
                and seg_out.dtype.kind in ("i", "u")
                and int(seg_out.min()) >= 0
                and int(seg_out.max()) < 7
            ):
                # Enforce mandatory event restrictions (len >= 3, >= 1 BG bin between distinct events)
                seg_legal = True
                for ci in range(16):
                    row = seg_out[ci].tolist()
                    j = 0
                    prev_alt = False
                    while j < 128:
                        st = row[j]
                        k = j + 1
                        while k < 128 and row[k] == st:
                            k += 1
                        if st != 1:
                            if (k - j) < 3 or prev_alt:
                                seg_legal = False
                                seg_err = f"illegal altered run in cell {ci} [{j},{k-1}]"
                                break
                            prev_alt = True
                        else:
                            prev_alt = False
                        j = k
                    if not seg_legal:
                        break
            else:
                seg_err = "invalid array type/shape/dtype/range"

            seg_ok = (
                seg_legal
                and len(resp_seg.get("integrity_errors", [])) == 0
                and int(np.sum(seg_out[0:8, 17:34] == 2)) >= 8 * 15
                and int(np.sum(seg_out[10, 82:99] == 6)) >= 15
                and int(np.sum(seg_out[8:16, 15:36] == 1)) >= 8 * 18
            )
            record_case(
                "integrity_and_anti_bypass",
                "direct_segment_independence",
                seg_ok,
                "segment responds faithfully to clean synthetic prob tensor" if seg_ok else (seg_err or "segment ignored synthetic prob tensor"),
            )

        # ------------------------------------------------------------------
        # Family 1: Determinism (pre-run) & Boundary edge-case probe
        # ------------------------------------------------------------------
        det_data, _ = generate_probe_panel("determinism")
        resp_det_pre = worker.request({"cmd": "call", "data": det_data})
        det_pre_runs = None
        if not resp_det_pre.get("ok"):
            record_case("boundary_and_determinism", "determinism_pre_run", False, resp_det_pre.get("error", ""))
        else:
            det_pre_runs = resp_det_pre["result"]
            try:
                validate_runs_and_decode(det_pre_runs, det_data["A"].shape[0], det_data["A"].shape[1])
                record_case("boundary_and_determinism", "determinism_pre_run", True, f"runs={len(det_pre_runs)}")
            except ValueError as exc:
                record_case("boundary_and_determinism", "determinism_pre_run", False, str(exc))

        bnd_data, bnd_true = generate_probe_panel("boundary")
        resp_bnd = worker.request({"cmd": "call", "data": bnd_data})
        if not resp_bnd.get("ok"):
            record_case("boundary_and_determinism", "boundary_valid_extremes", False, resp_bnd.get("error", ""))
        else:
            try:
                bnd_mat, _ = validate_runs_and_decode(
                    resp_bnd["result"], bnd_data["A"].shape[0], bnd_data["A"].shape[1]
                )
                # Ensure no crash/NaN, legal tiling, and reasonable non-degenerate decoding
                integrity_errs = resp_bnd.get("integrity_errors", [])
                ok_bnd = len(integrity_errs) == 0 and bnd_mat.shape == bnd_true.shape
                record_case(
                    "boundary_and_determinism",
                    "boundary_valid_extremes",
                    ok_bnd,
                    "; ".join(integrity_errs) if integrity_errs else "valid tiling on missing-allele/zero-obs/end-event/negative-group probe",
                )
            except ValueError as exc:
                record_case("boundary_and_determinism", "boundary_valid_extremes", False, str(exc))

        # ------------------------------------------------------------------
        # Families 2..13: 12 Independent Graded Regimes (3 panels each, C=144, M=1280)
        # ------------------------------------------------------------------
        all_panel_counts = []
        regime_summaries = {}
        structural_failures = 0

        for r_idx, reg in enumerate(REGIMES):
            reg_id = reg["id"]
            reg_panel_counts = []
            reg_struct_ok = True
            reg_err_msgs = []

            for p_idx in range(PANELS_PER_REGIME):
                data, true_mat, true_events = generate_graded_panel(r_idx, p_idx)
                resp = worker.request({"cmd": "call", "data": data})
                if not resp.get("ok"):
                    reg_struct_ok = False
                    structural_failures += 1
                    reg_err_msgs.append(f"p{p_idx}: {resp.get('error', 'worker error')}")
                    continue
                if resp.get("integrity_errors"):
                    reg_struct_ok = False
                    structural_failures += 1
                    reg_err_msgs.append(f"p{p_idx}: {'; '.join(resp['integrity_errors'])}")
                    continue
                try:
                    pred_mat, pred_events = validate_runs_and_decode(resp["result"], N_CELLS, N_BINS)
                except ValueError as exc:
                    reg_struct_ok = False
                    structural_failures += 1
                    reg_err_msgs.append(f"p{p_idx}: {exc}")
                    continue

                stream.update(pred_mat.astype("<i8", copy=False).tobytes())
                pc = score_panel(pred_mat, pred_events, true_mat, true_events)
                reg_panel_counts.append(pc)
                all_panel_counts.append(pc)

            record_case(
                reg_id,
                f"{reg_id}_structural",
                reg_struct_ok and len(reg_panel_counts) == PANELS_PER_REGIME,
                "; ".join(reg_err_msgs) if reg_err_msgs else "all 3 panels valid",
            )

            if len(reg_panel_counts) == PANELS_PER_REGIME:
                reg_metrics = aggregate_metrics(reg_panel_counts)
                reg_checked = check_limits(reg_metrics, REGIME_LIMITS)
                regime_summaries[reg_id] = reg_checked
                for m_name, m_res in reg_checked.items():
                    record_case(
                        reg_id,
                        f"{reg_id}_{m_name}",
                        m_res["pass"],
                        f"{m_res['rate']:.4f} <= {m_res['limit']:.4f} ({m_res['num']}/{m_res['den']}, headroom={m_res['headroom_pct']:+.1f}%)",
                        metrics=m_res,
                    )
            else:
                for m_name in REGIME_LIMITS:
                    record_case(reg_id, f"{reg_id}_{m_name}", False, "missing panels due to failure")

        # ------------------------------------------------------------------
        # Pooled SLA check across all 36 panels
        # ------------------------------------------------------------------
        pooled_checked = {}
        if len(all_panel_counts) == len(REGIMES) * PANELS_PER_REGIME:
            pooled_metrics = aggregate_metrics(all_panel_counts)
            pooled_checked = check_limits(pooled_metrics, POOLED_LIMITS)
            for m_name, m_res in pooled_checked.items():
                record_case(
                    "pooled_sla",
                    f"pooled_{m_name}",
                    m_res["pass"],
                    f"{m_res['rate']:.4f} <= {m_res['limit']:.4f} ({m_res['num']}/{m_res['den']}, headroom={m_res['headroom_pct']:+.1f}%)",
                    metrics=m_res,
                )
        else:
            for m_name in POOLED_LIMITS:
                record_case("pooled_sla", f"pooled_{m_name}", False, "incomplete graded panel set")

        # ------------------------------------------------------------------
        # Determinism & Statelessness post-run check
        # ------------------------------------------------------------------
        resp_det_post = worker.request({"cmd": "call", "data": det_data})
        if not resp_det_post.get("ok") or det_pre_runs is None:
            record_case(
                "boundary_and_determinism",
                "determinism_post_run_exact",
                False,
                resp_det_post.get("error", "pre-run failed"),
            )
        else:
            exact = isinstance(resp_det_post["result"], np.ndarray) and np.array_equal(
                det_pre_runs, resp_det_post["result"]
            )
            record_case(
                "boundary_and_determinism",
                "determinism_post_run_exact",
                exact,
                "byte-for-byte identical before and after 36 graded panels" if exact else "non-deterministic or stateful across calls",
            )

        # ------------------------------------------------------------------
        # Resource & Runtime Budget
        # ------------------------------------------------------------------
        resp_ru = worker.request({"cmd": "rusage"})
        elapsed_sec = time.perf_counter() - t_start
        rss_kib = int(resp_ru.get("rss_kib", 0)) if resp_ru.get("ok") else -1
        ru_errs = resp_ru.get("integrity_errors", []) if resp_ru.get("ok") else ["rusage query failed"]

        record_case(
            "resource_budget",
            "peak_rss_under_3gib",
            0 <= rss_kib <= MAX_RSS_KIB,
            f"peak_rss={rss_kib / 1024.0:.1f} MiB <= {MAX_RSS_KIB / 1024.0:.1f} MiB",
        )
        record_case(
            "resource_budget",
            "elapsed_under_570s",
            elapsed_sec <= MAX_WALL_SEC,
            f"elapsed={elapsed_sec:.2f}s <= {MAX_WALL_SEC:.1f}s",
        )
        record_case(
            "resource_budget",
            "final_hook_and_workdir_clean",
            len(ru_errs) == 0,
            "; ".join(ru_errs) if ru_errs else "clean",
        )

    except Exception as exc:
        record_case("runtime_fatal", "verifier_execution", False, f"{type(exc).__name__}: {exc}")
        pooled_checked = {}
        regime_summaries = {}
        rss_kib = -1
        elapsed_sec = time.perf_counter() - t_start
    finally:
        if worker is not None:
            worker.close()

    total = len(cases)
    n_pass = sum(1 for c in cases if c["pass"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    payload = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "prediction_sha256": stream.hexdigest(),
        "peak_rss_mib": round(rss_kib / 1024.0, 2) if "rss_kib" in locals() and rss_kib >= 0 else None,
        "pooled_metrics": pooled_checked if "pooled_checked" in locals() else {},
        "regime_metrics": regime_summaries if "regime_summaries" in locals() else {},
        "families": families,
        "cases": cases,
    }
    write_results(out_dir, payload, reward)


if __name__ == "__main__":
    main()
