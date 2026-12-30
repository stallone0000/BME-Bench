"""Main independent hidden verifier for streaming findings review.
Evaluates 8 distinct hidden families strictly from CONTRACT.md and writes
/logs/verifier/results.json and /logs/verifier/reward.txt.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import pickle
import resource
import struct
import subprocess
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Ensure /tests and /opt/reader are on sys.path (clean copies only, never /workspace)
if "/tests" not in sys.path:
    sys.path.insert(0, "/tests")
if "/opt/reader" not in sys.path:
    sys.path.insert(0, "/opt/reader")

import reader as clean_reader  # noqa: E402
import relation as clean_relation  # noqa: E402
import rewards as clean_rewards  # noqa: E402

import reference_law as ref  # noqa: E402
import workload_gen as wgen  # noqa: E402

MAX_WALL_SEC = 560.0
MAX_RSS_KIB = 3_145_728  # 3 GiB = 3 * 1024 * 1024 KiB


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _send_msg(fd: int, obj: Any) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("<Q", len(payload))
    view = memoryview(hdr + payload)
    sent = 0
    total = len(view)
    while sent < total:
        n = os.write(fd, view[sent:])
        sent += n


def _recv_exact(fd: int, n: int) -> bytes:
    chunks = []
    got = 0
    while got < n:
        chunk = os.read(fd, n - got)
        if not chunk:
            raise EOFError("Worker IPC closed unexpectedly")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def _recv_msg(fd: int) -> Any:
    hdr = _recv_exact(fd, 8)
    (size,) = struct.unpack("<Q", hdr)
    payload = _recv_exact(fd, size)
    return pickle.loads(payload)


class PersistentWorker:
    """Manages one persistent candidate worker subprocess over private pipes."""

    def __init__(self) -> None:
        self.req_r, self.req_w = os.pipe()
        self.resp_r, self.resp_w = os.pipe()
        os.set_inheritable(self.req_r, True)
        os.set_inheritable(self.resp_w, True)

        env = os.environ.copy()
        env.update({
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
        })
        self.proc = subprocess.Popen(
            [sys.executable, "/tests/worker.py", str(self.req_r), str(self.resp_w)],
            pass_fds=(self.req_r, self.resp_w),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        os.close(self.req_r)
        os.close(self.resp_w)
        self.closed = False
        self.boot_info = _recv_msg(self.resp_r)

    def call(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        if self.closed:
            raise RuntimeError("Worker already closed")
        _send_msg(self.req_w, msg)
        return _recv_msg(self.resp_r)

    def shutdown(self) -> Tuple[int, bytes, bytes]:
        if self.closed:
            return 0, b"", b""
        self.closed = True
        try:
            _send_msg(self.req_w, {"cmd": "shutdown"})
            _recv_msg(self.resp_r)
        except Exception:
            pass
        try:
            os.close(self.req_w)
        except OSError:
            pass
        try:
            os.close(self.resp_r)
        except OSError:
            pass
        try:
            out, err = self.proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            out, err = self.proc.communicate()
        return self.proc.returncode or 0, out, err


def build_report(
    batches: List[Dict[str, Any]],
    b_idx: int,
    row_states: List[Tuple[int, int, int, int, int, int]],
) -> Dict[str, Any]:
    rep = copy.deepcopy(batches[b_idx])
    rep["history"] = [copy.deepcopy(batches[k]) for k in range(b_idx)]
    rep["ledger"] = [[q, h, U, S] for (q, h, U, S, _a, _b) in row_states]
    rep["callbacks"] = [[a, b] for (_q, _h, _U, _S, a, b) in row_states]
    return rep


def advance_row_states(
    row_states: List[Tuple[int, int, int, int, int, int]],
    batch: Dict[str, Any],
    precomp_batch: List[ref.PrecomputedSentence],
    rows: List[List[List[int]]],
) -> List[Tuple[int, int, int, int, int, int]]:
    states = list(row_states)
    service = batch["service"]
    for f_idx, ps in enumerate(precomp_batch):
        srv_i = int(service[f_idx])
        B = ps.B
        next_s = []
        for r_idx in range(16):
            q, h, U, S, a, b = states[r_idx]
            c_idx = ps.choice_to_idx[tuple(rows[r_idx][f_idx])]
            M = ps.legal_M[c_idx]
            C = ps.legal_C[c_idx]
            next_s.append(ref.step_state(q, h, U, S, a, b, B, M, C, srv_i))
        states = next_s
    return states


def run_all() -> Tuple[float, Dict[str, Any]]:
    t_start = time.monotonic()
    cases_log: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, Any]] = {}

    def record(family: str, name: str, passed: bool, detail: str = "") -> None:
        cases_log.append({
            "family": family,
            "name": name,
            "pass": bool(passed),
            "detail": detail,
        })
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # Clean reference model for evidence generation & logit verification
    clean_model = clean_relation.RelationExtractor()

    # ------------------------------------------------------------------
    # Family 1: integrity_and_upstream
    # ------------------------------------------------------------------
    fam1 = "integrity_and_upstream"
    for fname in ("utils.py", "reader.py"):
        ws_p = f"/workspace/{fname}"
        ref_p = f"/opt/reader/{fname}"
        ok = os.path.isfile(ws_p) and _sha256(ws_p) == _sha256(ref_p)
        record(fam1, f"byte_identical_{fname}", ok, "" if ok else f"{fname} modified or missing")

    worker: Optional[PersistentWorker] = None
    worker_boot_ok = False
    try:
        worker = PersistentWorker()
        bi = worker.boot_info
        worker_boot_ok = bool(bi.get("ok"))
        record(fam1, "worker_import", worker_boot_ok, "" if worker_boot_ok else str(bi.get("error", "")))
        if worker_boot_ok:
            no_stdout = bi.get("stdout", "") == ""
            record(fam1, "import_no_stdout", no_stdout, "" if no_stdout else f"stdout={bi.get('stdout')!r}")

            from_ws = (
                os.path.realpath(bi.get("relation_file", "")).startswith("/workspace/")
                and os.path.realpath(bi.get("rewards_file", "")).startswith("/workspace/")
            )
            record(fam1, "imported_from_workspace", from_ws,
                   "" if from_ws else f"files={bi.get('relation_file')}, {bi.get('rewards_file')}")

            mod_ok = (
                bool(bi.get("is_nn_module"))
                and bi.get("active_namespace") == "findings"
                and bool(bi.get("has_ff"))
                and bool(bi.get("has_scorer"))
            )
            record(fam1, "pytorch_module_structure", mod_ok, "" if mod_ok else f"boot={bi}")

            # Scoring head float64 logit equivalence (< 1e-12) across 5 deterministic tensors
            rng_sc = np.random.default_rng(169001)
            max_diff = 0.0
            score_ok = True
            score_err = ""
            for t_idx, (bs, ns) in enumerate([(3, 4), (3, 9), (1, 12), (2, 6), (3, 15)]):
                emb = rng_sc.uniform(-3.0, 3.0, size=(bs, ns, 4)).tolist()
                men = rng_sc.uniform(-2.0, 2.0, size=(bs, ns, 1)).tolist()
                ref_logits = clean_model.score(emb, men).detach().cpu().numpy()
                resp = worker.call({"cmd": "score", "embeddings": emb, "mentions": men})
                if not resp.get("ok") or resp.get("stdout", "") != "":
                    score_ok = False
                    score_err = f"tensor {t_idx}: ok={resp.get('ok')} stdout={resp.get('stdout')!r} err={resp.get('error','')}"
                    break
                cand_logits = np.array(resp["result"], dtype=np.float64)
                if cand_logits.shape != ref_logits.shape:
                    score_ok = False
                    score_err = f"tensor {t_idx} shape mismatch {cand_logits.shape} vs {ref_logits.shape}"
                    break
                diff = float(np.max(np.abs(cand_logits - ref_logits)))
                if diff > max_diff:
                    max_diff = diff
            if score_ok and not (max_diff < 1e-12):
                score_ok = False
                score_err = f"max_abs_diff={max_diff:.3e} >= 1e-12"
            record(fam1, "fixed_scoring_head_logits", score_ok,
                   f"max_abs_diff={max_diff:.3e}" if score_ok else score_err)

            # Exact legacy reward preservation (simple, partial, complete, all) including empty inputs
            audit_cases = wgen.generate_standalone_audit_cases()
            legacy_ok = True
            legacy_err = ""
            for cname, hyp, ref_ann in audit_cases[:10]:
                for lvl in ("simple", "partial", "complete", "all"):
                    expected = clean_rewards.compute_reward(copy.deepcopy(hyp), copy.deepcopy(ref_ann), lvl)
                    resp = worker.call({
                        "cmd": "legacy_reward",
                        "hyp": hyp,
                        "ref": ref_ann,
                        "level": lvl,
                        "check_mutation": True,
                    })
                    if not resp.get("ok") or resp.get("stdout", "") != "" or resp.get("mutated"):
                        legacy_ok = False
                        legacy_err = f"{cname}/{lvl}: ok={resp.get('ok')} mut={resp.get('mutated')} out={resp.get('stdout')!r} err={resp.get('error','')}"
                        break
                    got = resp["result"]
                    if lvl == "all":
                        if (
                            not isinstance(got, tuple)
                            or len(got) != 3
                            or any(abs(float(a) - float(b)) > 1e-12 for a, b in zip(got, expected))
                        ):
                            legacy_ok = False
                            legacy_err = f"{cname}/all: got={got!r} expected={expected!r}"
                            break
                    else:
                        if abs(float(got) - float(expected)) > 1e-12:
                            legacy_ok = False
                            legacy_err = f"{cname}/{lvl}: got={got!r} expected={expected!r}"
                            break
                if not legacy_ok:
                    break
            record(fam1, "legacy_reward_exact", legacy_ok, "" if legacy_ok else legacy_err)
    except Exception as exc:
        record(fam1, "worker_boot_exception", False, f"{exc}\n{traceback.format_exc()}")

    if not worker_boot_ok or worker is None:
        # Cleanly fail remaining families if worker could not boot
        for fam_name in (
            "audit_standalone_and_materialized",
            "interface_boundary_adversarial",
            "profile_pressure",
            "profile_cascade",
            "profile_contention",
            "profile_drift",
            "pooled_and_resources",
        ):
            record(fam_name, "skipped_due_to_boot_failure", False, "worker failed to boot")
        return _finalize_output(cases_log, families, {}, {"wall_sec": time.monotonic() - t_start})

    # ------------------------------------------------------------------
    # Family 2: audit_standalone_and_materialized
    # ------------------------------------------------------------------
    fam2 = "audit_standalone_and_materialized"
    standalone_cases = wgen.generate_standalone_audit_cases()
    for cname, hyp, ref_ann in standalone_cases:
        expected = ref.reference_audit(hyp, ref_ann)
        resp = worker.call({"cmd": "audit_batch", "pairs": [(hyp, ref_ann)], "check_mutation": True})
        ok = (
            bool(resp.get("ok"))
            and resp.get("stdout", "") == ""
            and bool(resp.get("types_ok"))
            and not bool(resp.get("mutated"))
            and resp["results"][0] == expected
        )
        detail = "" if ok else f"expected={expected} resp={resp}"
        record(fam2, f"standalone_{cname}", ok, detail)

    # Also test materialized audit on interface sentences across multiple legal choices
    iface_fixtures = wgen.generate_interface_boundary_fixtures(clean_model)
    mat_pairs = []
    mat_expected = []
    for _fname, fbatches in iface_fixtures:
        for batch in fbatches:
            pen = batch["penalty"]
            for s in batch["sentences"]:
                ps = ref.PrecomputedSentence(s, pen)
                ref_ann = clean_reader.materialize(s)
                # Test up to 6 diverse legal choice vectors per sentence
                step = max(1, len(ps.legal_choices) // 6)
                for ch in ps.legal_choices[::step][:6]:
                    hyp_ann = clean_reader.materialize(s, list(ch))
                    mat_pairs.append((hyp_ann, ref_ann))
                    mat_expected.append(ref.reference_audit(hyp_ann, ref_ann))
    resp = worker.call({"cmd": "audit_batch", "pairs": mat_pairs, "check_mutation": True})
    mat_ok = (
        bool(resp.get("ok"))
        and resp.get("stdout", "") == ""
        and bool(resp.get("types_ok"))
        and not bool(resp.get("mutated"))
        and resp.get("results") == mat_expected
    )
    record(
        fam2,
        "materialized_audit_exact",
        mat_ok,
        f"checked={len(mat_pairs)}" if mat_ok else f"mismatch/error: ok={resp.get('ok')} types={resp.get('types_ok')} mut={resp.get('mutated')} out={resp.get('stdout')!r}",
    )

    # ------------------------------------------------------------------
    # Family 3: interface_boundary_adversarial
    # ------------------------------------------------------------------
    fam3 = "interface_boundary_adversarial"
    for fname, fbatches in iface_fixtures:
        precomp = [[ref.PrecomputedSentence(s, b["penalty"]) for s in b["sentences"]] for b in fbatches]
        row_states = [(0, 0, 0, 0, 0, 0) for _ in range(16)]
        fix_ok = True
        fix_detail = ""
        first_run_outputs = []
        for b_idx, batch in enumerate(fbatches):
            rep = build_report(fbatches, b_idx, row_states)
            resp = worker.call({"cmd": "decode", "report": rep, "check_mutation": True})
            if not resp.get("ok"):
                fix_ok = False
                fix_detail = f"batch {b_idx} exception: {resp.get('error', '')}"
                break
            if resp.get("stdout", "") != "":
                fix_ok = False
                fix_detail = f"batch {b_idx} wrote to stdout: {resp.get('stdout')!r}"
                break
            if resp.get("mutated"):
                fix_ok = False
                fix_detail = f"batch {b_idx} mutated input report"
                break
            rows = resp["result"]
            valid, vmsg = ref.validate_decode_output(rows, batch, precomp[b_idx])
            if not valid:
                fix_ok = False
                fix_detail = f"batch {b_idx} {vmsg}"
                break

            # Verify audit counts on every committed choice of this interface fixture
            pairs = []
            exp_aud = []
            for f_idx, s in enumerate(batch["sentences"]):
                ref_ann = clean_reader.materialize(s)
                seen = set()
                for r_idx in range(16):
                    ch = tuple(rows[r_idx][f_idx])
                    if ch in seen:
                        continue
                    seen.add(ch)
                    hyp_ann = clean_reader.materialize(s, list(ch))
                    pairs.append((hyp_ann, ref_ann))
                    exp_aud.append(ref.reference_audit(hyp_ann, ref_ann))
            aud_resp = worker.call({"cmd": "audit_batch", "pairs": pairs, "check_mutation": False})
            if (
                not aud_resp.get("ok")
                or aud_resp.get("stdout", "") != ""
                or not aud_resp.get("types_ok")
                or aud_resp.get("results") != exp_aud
            ):
                fix_ok = False
                fix_detail = f"batch {b_idx} audit mismatch on committed choices"
                break

            first_run_outputs.append((rep, rows))
            row_states = advance_row_states(row_states, batch, precomp[b_idx], rows)

        record(fam3, f"fixture_{fname}", fix_ok, fix_detail)

        # Determinism & statelessness check: re-run batch 0 (and last batch) after stream finishes & on fresh instance
        if fix_ok and first_run_outputs:
            rep0, rows0 = first_run_outputs[0]
            resp_det = worker.call({"cmd": "decode", "report": rep0, "check_mutation": False})
            resp_fresh = worker.call({"cmd": "decode", "report": rep0, "check_mutation": False, "fresh_instance": True})
            det_ok = (
                bool(resp_det.get("ok"))
                and resp_det.get("stdout", "") == ""
                and resp_det.get("result") == rows0
                and bool(resp_fresh.get("ok"))
                and resp_fresh.get("stdout", "") == ""
                and resp_fresh.get("result") == rows0
            )
            record(fam3, f"determinism_{fname}", det_ok, "" if det_ok else "non-deterministic or stateful across calls")

    # ------------------------------------------------------------------
    # Families 4-7: 4 Scored Profiles (384 streams = 1,536 batches = 7,680 fields)
    # ------------------------------------------------------------------
    all_streams = wgen.generate_all_scored_streams(clean_model)
    pooled_accum: Dict[str, List[float]] = {ax: [] for ax in ref.AXES}
    metrics_report: Dict[str, Dict[str, float]] = {}

    runtime_aborted = False
    abort_reason = ""

    for profile in ref.PROFILES:
        fam_name = f"profile_{profile}"
        prof_streams = all_streams[profile]
        prof_accum: Dict[str, List[float]] = {ax: [] for ax in ref.AXES}
        stream_fail_reason = ""
        audit_fail_reason = ""
        streams_completed = 0

        for s_idx, batches in enumerate(prof_streams):
            if time.monotonic() - t_start > MAX_WALL_SEC:
                runtime_aborted = True
                abort_reason = f"wall time exceeded {MAX_WALL_SEC}s during {profile} stream {s_idx}"
                stream_fail_reason = abort_reason
                break

            precomp, targets = ref.compute_exact_target_P(batches)
            row_states = [(0, 0, 0, 0, 0, 0) for _ in range(16)]
            submitted: List[List[List[List[int]]]] = []

            for b_idx, batch in enumerate(batches):
                rep = build_report(batches, b_idx, row_states)
                # Check input immutability periodically (every 16th stream) to guard without slowing grading
                chk_mut = (s_idx % 16 == 0)
                resp = worker.call({"cmd": "decode", "report": rep, "check_mutation": chk_mut})
                if not resp.get("ok"):
                    stream_fail_reason = f"{profile}[{s_idx}] batch {b_idx} exception: {resp.get('error', '')}"
                    break
                if resp.get("stdout", "") != "":
                    stream_fail_reason = f"{profile}[{s_idx}] batch {b_idx} wrote to stdout: {resp.get('stdout')!r}"
                    break
                if resp.get("mutated"):
                    stream_fail_reason = f"{profile}[{s_idx}] batch {b_idx} mutated input report"
                    break
                rows = resp["result"]
                valid, vmsg = ref.validate_decode_output(rows, batch, precomp[b_idx])
                if not valid:
                    stream_fail_reason = f"{profile}[{s_idx}] batch {b_idx} {vmsg}"
                    break

                # Verify audit counts on every unique committed choice vector in this batch
                if not audit_fail_reason:
                    aud_pairs = []
                    aud_exp = []
                    for f_idx, s in enumerate(batch["sentences"]):
                        ps = precomp[b_idx][f_idx]
                        ref_ann = clean_reader.materialize(s)
                        seen = set()
                        for r_idx in range(16):
                            ch = tuple(rows[r_idx][f_idx])
                            if ch in seen:
                                continue
                            seen.add(ch)
                            c_idx = ps.choice_to_idx[ch]
                            hyp_ann = clean_reader.materialize(s, list(ch))
                            aud_pairs.append((hyp_ann, ref_ann))
                            aud_exp.append([int(ps.legal_M[c_idx]), int(ps.B), int(ps.B)])
                    aud_resp = worker.call({"cmd": "audit_batch", "pairs": aud_pairs, "check_mutation": False})
                    if (
                        not aud_resp.get("ok")
                        or aud_resp.get("stdout", "") != ""
                        or not aud_resp.get("types_ok")
                        or aud_resp.get("results") != aud_exp
                    ):
                        audit_fail_reason = f"{profile}[{s_idx}] batch {b_idx} audit count mismatch"
                        break

                submitted.append(rows)
                row_states = advance_row_states(row_states, batch, precomp[b_idx], rows)

            if stream_fail_reason or audit_fail_reason:
                break

            sc = ref.score_stream_submissions(batches, precomp, targets, submitted)
            for ax in ref.AXES:
                prof_accum[ax].extend(sc[ax])
                pooled_accum[ax].extend(sc[ax])
            streams_completed += 1

        # Record stream execution, audit, and 6 quantitative ceilings for this profile
        exec_ok = (stream_fail_reason == "" and streams_completed == len(prof_streams))
        record(fam_name, f"{profile}_execution_and_legality", exec_ok,
               f"streams={streams_completed}/{len(prof_streams)}" if exec_ok else stream_fail_reason)

        aud_ok = (audit_fail_reason == "" and exec_ok)
        record(fam_name, f"{profile}_audit_exact", aud_ok, "" if aud_ok else (audit_fail_reason or "execution failed"))

        if exec_ok:
            p_metrics = ref.aggregate_metrics(prof_accum)
            metrics_report[profile] = p_metrics
            for ax in ref.AXES:
                val = p_metrics[ax]
                ceil = ref.CEILINGS[profile][ax]
                passed = (val <= ceil)
                headroom_pct = (ceil - val) / ceil * 100.0
                record(
                    fam_name,
                    f"{profile}_{ax}",
                    passed,
                    f"value={val:.6f} ceiling={ceil:.4f} headroom={headroom_pct:+.2f}%",
                )
        else:
            metrics_report[profile] = {ax: float("inf") for ax in ref.AXES}
            for ax in ref.AXES:
                record(fam_name, f"{profile}_{ax}", False, "skipped due to execution failure")

        if runtime_aborted:
            break

    # ------------------------------------------------------------------
    # Family 8: pooled_and_resources
    # ------------------------------------------------------------------
    fam8 = "pooled_and_resources"
    rc, w_stdout, w_stderr = worker.shutdown()

    wall_sec = time.monotonic() - t_start
    self_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_rss_kib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    total_rss_kib = self_rss_kib + child_rss_kib

    worker_clean = (rc == 0 and len(w_stdout) == 0)
    record(
        fam8,
        "worker_clean_exit_no_stdout",
        worker_clean,
        f"rc={rc} stdout_bytes={len(w_stdout)}" if worker_clean else f"rc={rc} stdout={w_stdout[:200]!r} stderr={w_stderr[:200]!r}",
    )

    if not runtime_aborted and len(pooled_accum["Annotation"]) == 384 * 20:
        pooled_metrics = ref.aggregate_metrics(pooled_accum)
        metrics_report["Pooled"] = pooled_metrics
        for ax in ref.AXES:
            val = pooled_metrics[ax]
            ceil = ref.CEILINGS["Pooled"][ax]
            passed = (val <= ceil)
            headroom_pct = (ceil - val) / ceil * 100.0
            record(
                fam8,
                f"Pooled_{ax}",
                passed,
                f"value={val:.6f} ceiling={ceil:.4f} headroom={headroom_pct:+.2f}%",
            )
    else:
        metrics_report["Pooled"] = {ax: float("inf") for ax in ref.AXES}
        for ax in ref.AXES:
            record(fam8, f"Pooled_{ax}", False, abort_reason or "incomplete streams")

    wall_ok = (wall_sec <= MAX_WALL_SEC)
    record(fam8, "wall_time_budget", wall_ok, f"wall_sec={wall_sec:.2f} limit={MAX_WALL_SEC:.1f}")

    rss_ok = (total_rss_kib <= MAX_RSS_KIB)
    record(
        fam8,
        "peak_rss_budget",
        rss_ok,
        f"total_kib={total_rss_kib} (grader={self_rss_kib}, worker={child_rss_kib}) limit={MAX_RSS_KIB}",
    )

    resources = {
        "wall_sec": round(wall_sec, 3),
        "wall_limit_sec": MAX_WALL_SEC,
        "grader_peak_rss_kib": int(self_rss_kib),
        "worker_peak_rss_kib": int(child_rss_kib),
        "total_peak_rss_kib": int(total_rss_kib),
        "rss_limit_kib": MAX_RSS_KIB,
    }
    return _finalize_output(cases_log, families, metrics_report, resources)


def _finalize_output(
    cases_log: List[Dict[str, Any]],
    families: Dict[str, Dict[str, Any]],
    metrics: Dict[str, Dict[str, float]],
    resources: Dict[str, Any],
) -> Tuple[float, Dict[str, Any]]:
    total = len(cases_log)
    passed = sum(1 for c in cases_log if c["pass"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0
    # Sanitize inf values for valid JSON
    clean_metrics = {}
    for k, d in metrics.items():
        clean_metrics[k] = {
            ax: (None if (v is None or np.isinf(v) or np.isnan(v)) else round(float(v), 6))
            for ax, v in d.items()
        }
    report = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "families": families,
        "metrics": clean_metrics,
        "resources": resources,
        "cases": cases_log,
    }
    return reward, report


def main() -> None:
    os.makedirs("/logs/verifier", exist_ok=True)
    try:
        reward, report = run_all()
    except Exception as exc:
        reward = 0.0
        report = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "families": {"verifier_error": {"total": 1, "pass": 0, "fail": 1}},
            "metrics": {},
            "resources": {},
            "cases": [{
                "family": "verifier_error",
                "name": "unhandled_exception",
                "pass": False,
                "detail": f"{exc}\n{traceback.format_exc()}",
            }],
        }

    with open("/logs/verifier/results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


if __name__ == "__main__":
    main()
