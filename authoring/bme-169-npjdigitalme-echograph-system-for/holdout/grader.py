"""Private verifier for the streaming findings review task.

Evaluates 8 distinct hidden verification families strictly from CONTRACT.md and writes
/logs/verifier/results.json and /logs/verifier/reward.txt.
"""
from __future__ import annotations

import time
START = time.monotonic()
import hashlib
import copy
import importlib.util
import json
import math
import os
import pickle
import random
import resource
import struct
import subprocess
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

from engine import (
    POOLED_CEILINGS,
    REGIME_CEILINGS,
    LossAccumulator,
    compute_exact_stream_target,
    evaluate_batch_commit,
    reference_audit,
    step_state, compile_sentence, evaluate_choice_details,
    validate_choice_vector,
)
from scenarios import (
    REGIME_SPECS,
    build_boundary_streams,
    build_standalone_audit_fixtures,
    generate_regime_streams,
)

BUDGET_SEC = 560.0
MAX_RSS_KIB = 3_145_728  # 3 GiB


def _load_clean(name: str, filename: str):
    root = "/opt/reader"
    path = os.path.join(root, filename)
    added = False
    if root not in sys.path:
        sys.path.insert(0, root)
        added = True
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if added and sys.path and sys.path[0] == root:
            sys.path.pop(0)


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("Worker closed pipe unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


class PersistentWorker:
    def __init__(self, script_path: str) -> None:
        self._c2p_r, self._c2p_w = os.pipe()
        self._p2c_r, self._p2c_w = os.pipe()
        self.proc = subprocess.Popen(
            [sys.executable, script_path, str(self._p2c_r), str(self._c2p_w)],
            cwd="/workspace",
            pass_fds=(self._p2c_r, self._c2p_w),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            close_fds=True,
        )
        os.close(self._p2c_r)
        os.close(self._c2p_w)
        self._out = os.fdopen(self._p2c_w, "wb", buffering=0)
        self._in = os.fdopen(self._c2p_r, "rb", buffering=0)
        self.closed = False
        self.digest = hashlib.sha256()
        self.raw_stdout = ""
        self.raw_stderr = ""

    def call(self, payload: dict) -> dict:
        data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        self._out.write(struct.pack("!I", len(data)))
        self._out.write(data)
        self._out.flush()
        header = _read_exact(self._in, 4)
        (length,) = struct.unpack("!I", header)
        raw = _read_exact(self._in, length)
        result = pickle.loads(raw)
        if payload['cmd'] in ('audit','decode') and result['ok']:
            self.digest.update(repr(result['result']['value']).encode('utf8')+b'\n')
        return result

    def close(self) -> int:
        if self.closed:
            return self.proc.returncode or 0
        self.closed = True
        try:
            self.call({"cmd": "shutdown"})
        except Exception:
            pass
        try:
            self._out.close()
        except Exception:
            pass
        try:
            self._in.close()
        except Exception:
            pass
        try:
            out_b, err_b = self.proc.communicate(timeout=10)
            self.raw_stdout = out_b.decode("utf-8", errors="replace")
            self.raw_stderr = err_b.decode("utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            self.proc.kill()
            out_b, err_b = self.proc.communicate()
            self.raw_stdout = out_b.decode("utf-8", errors="replace")
            self.raw_stderr = err_b.decode("utf-8", errors="replace")
        return self.proc.returncode if self.proc.returncode is not None else -1


def _validate_decode_output(rows: Any, sentences: List[dict]) -> Tuple[bool, str]:
    if type(rows) is not list:
        return False, f"decode must return list, got {type(rows).__name__}"
    if len(rows) != 16:
        return False, f"decode must return 16 rows, got {len(rows)}"
    N = len(sentences)
    for r_idx, row in enumerate(rows):
        if type(row) is not list:
            return False, f"row {r_idx} must be list, got {type(row).__name__}"
        if len(row) != N:
            return False, f"row {r_idx} has length {len(row)} != N={N}"
        for f_idx, choices in enumerate(row):
            ok, msg = validate_choice_vector(sentences[f_idx], choices)
            if not ok:
                return False, f"row {r_idx} field {f_idx}: {msg}"
    return True, ""


def _build_report_for_batch(batches: List[dict], b_idx: int, ledger: List[List[int]]) -> dict:
    report = copy.deepcopy(batches[b_idx])
    report["history"] = [copy.deepcopy(batches[k]) for k in range(b_idx)]
    report["ledger"] = [st[:4] for st in ledger]
    report["callbacks"] = [st[4:] for st in ledger]
    return report


def run_verification() -> Tuple[dict, float]:
    t_start = START
    cases: List[dict] = []
    families: Dict[str, dict] = {}

    def record(family: str, name: str, passed: bool, detail: str = "", metrics: dict | None = None):
        cases.append(
            {
                "family": family,
                "name": name,
                "passed": bool(passed),
                "detail": detail,
                **({"metrics": metrics} if metrics is not None else {}),
            }
        )
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    clean_relation = _load_clean("_ref_relation", "relation.py")
    clean_rewards = _load_clean("_ref_rewards", "rewards.py")
    clean_reader = _load_clean("_ref_reader", "reader.py")
    ref_model = clean_relation.RelationExtractor()

    # =========================================================================
    # Family 1: Integrity & Upstream Preservation
    # =========================================================================
    fam1 = "integrity_and_upstream_preservation"
    for fname in ("utils.py", "reader.py"):
        ws_path = os.path.join("/workspace", fname)
        ref_path = os.path.join("/opt/reader", fname)
        try:
            with open(ws_path, "rb") as f1, open(ref_path, "rb") as f2:
                same = f1.read() == f2.read()
            record(fam1, f"byte_identical_{fname}", same, "exact match" if same else "file modified")
        except Exception as exc:
            record(fam1, f"byte_identical_{fname}", False, f"read error: {exc}")

    worker_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker_runner.py")
    worker = PersistentWorker(worker_script)
    worker_alive = False

    try:
        init_resp = worker.call({"cmd": "init"})
        if not init_resp["ok"]:
            record(fam1, "worker_init", False, f"{init_resp['error']}")
            return _finalize(cases, families, {}, t_start, worker), 0.0
        if init_resp["stdout"]:
            record(fam1, "worker_init", False, f"stdout leaked during import/init: {init_resp['stdout'][:120]!r}")
            return _finalize(cases, families, {}, t_start, worker), 0.0
        record(fam1, "worker_init", True, "RelationExtractor is torch.nn.Module; clean import")
        worker_alive = True

        # Check RelationExtractor.score() fidelity (< 1e-12 float64 max abs diff)
        score_rng = np.random.default_rng(169001)
        max_abs_diff = 0.0
        score_ok = True
        score_detail = ""
        for idx, (bs, ns) in enumerate([(3, 4), (3, 12), (2, 7), (4, 15)]):
            emb = score_rng.uniform(-3.0, 3.0, size=(bs, ns, 4)).tolist()
            ment = score_rng.uniform(-2.5, 2.5, size=(bs, ns, 1)).tolist()
            ref_out = ref_model.score(emb, ment).detach().cpu().numpy().astype(np.float64)
            resp = worker.call({"cmd": "score", "embeddings": emb, "mentions": ment})
            if not resp["ok"]:
                score_ok = False
                score_detail = f"score raised: {resp['error']}"
                break
            if resp["stdout"]:
                score_ok = False
                score_detail = f"score wrote to stdout: {resp['stdout'][:80]!r}"
                break
            cand_out = np.asarray(resp["result"]["values"], dtype=np.float64)
            if cand_out.shape != ref_out.shape:
                score_ok = False
                score_detail = f"shape mismatch {cand_out.shape} vs {ref_out.shape}"
                break
            diff = float(np.max(np.abs(cand_out - ref_out)))
            max_abs_diff = max(max_abs_diff, diff)
            if not (diff < 1e-12):
                score_ok = False
                score_detail = f"max abs logit diff {diff:.3e} >= 1e-12"
                break
        record(
            fam1,
            "scoring_head_fidelity",
            score_ok,
            score_detail or f"max abs float64 diff = {max_abs_diff:.3e}",
            {"max_abs_diff": max_abs_diff},
        )

        # Check legacy compute_reward preservation including empty inputs
        audit_fixtures = build_standalone_audit_fixtures()
        legacy_ok = True
        legacy_detail = ""
        for fx_name, hyp, ref, _expected in audit_fixtures[:6]:
            for lvl in ("simple", "partial", "complete", "all"):
                expected_val = clean_rewards.compute_reward(hyp, ref, lvl)
                resp = worker.call({"cmd": "legacy_reward", "hyp": hyp, "ref": ref, "level": lvl})
                if not resp["ok"]:
                    legacy_ok = False
                    legacy_detail = f"{fx_name}/{lvl} raised: {resp['error']}"
                    break
                if resp["stdout"]:
                    legacy_ok = False
                    legacy_detail = f"{fx_name}/{lvl} wrote to stdout"
                    break
                if resp["result"]["mutated"]:
                    legacy_ok = False
                    legacy_detail = f"{fx_name}/{lvl} mutated input"
                    break
                got = resp["result"]["value"]
                if got != expected_val:
                    legacy_ok = False
                    legacy_detail = f"{fx_name}/{lvl}: got {got!r}, expected {expected_val!r}"
                    break
            if not legacy_ok:
                break
        record(fam1, "legacy_rewards_exact", legacy_ok, legacy_detail or "all 4 legacy levels match including empty inputs")

        # =====================================================================
        # Family 2: Standalone & Materialized Audit Exactness
        # =====================================================================
        fam2 = "audit_standalone_and_materialized"
        for fx_name, hyp, ref, expected in audit_fixtures:
            resp = worker.call({"cmd": "audit", "hyp": hyp, "ref": ref, "check_mutation": True})
            if not resp["ok"]:
                record(fam2, f"standalone_{fx_name}", False, f"raised: {resp['error']}")
                continue
            r = resp["result"]
            errs = []
            if resp["stdout"]:
                errs.append(f"stdout leaked: {resp['stdout'][:60]!r}")
            if r["mutated"]:
                errs.append("mutated input")
            if not r["type_ok"]:
                errs.append(f"bad return type: {r['type_desc']}")
            if r["value"] != expected:
                errs.append(f"got {r['value']!r}, expected {expected!r}")
            record(fam2, f"standalone_{fx_name}", len(errs) == 0, "; ".join(errs) or f"exact {expected}")

        # =====================================================================
        # Family 3: Boundary, Numerical, Determinism & Interface Cases
        # =====================================================================
        fam3 = "boundary_and_edge_cases"
        boundary_streams = build_boundary_streams()
        saved_replay = None
        materialized_audit_checks = 0
        materialized_audit_ok = True
        materialized_audit_err = ""

        for b_name, batches in boundary_streams:
            ledger = [[0, 0, 0, 0, 0, 0] for _ in range(16)]
            st_ok = True
            st_err = ""
            saved_boundary = None
            for b_idx in range(len(batches)):
                report = _build_report_for_batch(batches, b_idx, ledger)
                resp = worker.call({"cmd": "decode", "report": report, "check_mutation": True})
                if not resp["ok"]:
                    st_ok = False
                    st_err = f"batch {b_idx} raised: {resp['error']}"
                    break
                if resp["stdout"]:
                    st_ok = False
                    st_err = f"batch {b_idx} wrote stdout: {resp['stdout'][:80]!r}"
                    break
                if resp["result"]["mutated"]:
                    st_ok = False
                    st_err = f"batch {b_idx} mutated report argument"
                    break
                rows = resp["result"]["value"]
                v_ok, v_msg = _validate_decode_output(rows, batches[b_idx]["sentences"])
                if not v_ok:
                    st_ok = False
                    st_err = f"batch {b_idx} invalid output: {v_msg}"
                    break
                if b_idx == len(batches)-1:
                    saved_boundary = (copy.deepcopy(report), copy.deepcopy(rows))
                # Advance ledger & verify candidate audit on materialized sentences
                for f_idx, sent in enumerate(batches[b_idx]["sentences"]):
                    ref_ann = clean_reader.materialize(sent)
                    cs = compile_sentence(sent)
                    for r_idx in range(16):
                        choices = rows[r_idx][f_idx]
                        hyp_ann = clean_reader.materialize(sent, choices)
                        expected_counts = reference_audit(hyp_ann, ref_ann)
                        if r_idx < 4 and materialized_audit_ok:
                            aresp = worker.call(
                                {"cmd": "audit", "hyp": hyp_ann, "ref": ref_ann, "check_mutation": True}
                            )
                            materialized_audit_checks += 1
                            if (
                                not aresp["ok"]
                                or aresp["stdout"]
                                or not aresp["result"]["type_ok"]
                                or aresp["result"]["value"] != expected_counts
                            ):
                                materialized_audit_ok = False
                                materialized_audit_err = (
                                    f"{b_name} b{b_idx} f{f_idx} r{r_idx}: "
                                    f"resp={aresp.get('result') or aresp.get('error')} expected={expected_counts}"
                                )
                        M, _H, B = expected_counts
                        C = evaluate_choice_details(cs,choices)[-1]
                        ledger[r_idx] = list(step_state(ledger[r_idx], M, C, B, batches[b_idx]["service"][f_idx]))

            if st_ok and saved_boundary is not None and len(batches)==3:
                saved_replay = (b_name, saved_boundary[0], saved_boundary[1])
            record(fam3, b_name, st_ok, st_err or f"{len(batches)} batches valid")

        # Determinism & self-containment check: replay saved_replay AFTER running other streams!
        if saved_replay is not None:
            fs_name, fs_report, fs_rows = saved_replay
            resp_rep = worker.call({"cmd": "decode", "report": fs_report, "check_mutation": True})
            det_ok = (
                resp_rep["ok"]
                and not resp_rep["stdout"]
                and not resp_rep["result"]["mutated"]
                and resp_rep["result"]["value"] == fs_rows
            )
            record(
                fam3,
                "determinism_after_interleaved_streams",
                det_ok,
                "exact identical replay" if det_ok else f"mismatch on replay of {fs_name}",
            )
        else:
            record(fam3, "determinism_after_interleaved_streams", False, "no valid stream to replay")

        record(
            fam2,
            "materialized_boundary_audit_consistency",
            materialized_audit_ok and materialized_audit_checks > 0,
            materialized_audit_err or f"{materialized_audit_checks} materialized checks exact",
        )

        # =====================================================================
        # Families 4-7: Four Independent Adversarial Clinical Regimes
        # =====================================================================
        pooled_acc = LossAccumulator()
        all_regime_metrics: Dict[str, Dict[str, float]] = {}
        stream_audit_ok = True
        stream_audit_err = ""
        stream_audit_checked = 0
        runtime_aborted = False

        for regime_name in REGIME_SPECS.keys():
            count = 144 if regime_name == "regime_port_contention" else 80
            streams = generate_regime_streams(regime_name, num_streams=count)
            reg_acc = LossAccumulator()
            reg_valid = True
            reg_err = ""

            for s_idx, batches in enumerate(streams):
                if time.monotonic() - t_start > BUDGET_SEC:
                    reg_valid = False
                    reg_err = f"exceeded {BUDGET_SEC}s verifier budget at stream {s_idx}"
                    runtime_aborted = True
                    break

                target = compute_exact_stream_target(batches)
                ledger = [[0, 0, 0, 0, 0, 0] for _ in range(16)]

                for b_idx in range(4):
                    report = _build_report_for_batch(batches, b_idx, ledger)
                    check_mut = True
                    resp = worker.call({"cmd": "decode", "report": report, "check_mutation": check_mut})
                    if not resp["ok"]:
                        reg_valid = False
                        reg_err = f"stream {s_idx} batch {b_idx} raised: {resp['error']}"
                        break
                    if resp["stdout"]:
                        reg_valid = False
                        reg_err = f"stream {s_idx} batch {b_idx} wrote stdout: {resp['stdout'][:80]!r}"
                        break
                    if resp["result"]["mutated"]:
                        reg_valid = False
                        reg_err = f"stream {s_idx} batch {b_idx} mutated report"
                        break
                    rows = resp["result"]["value"]
                    if s_idx == 0 and b_idx == 3:
                        repeat = worker.call({"cmd":"decode","report":report,"check_mutation":True})
                        if not repeat["ok"] or repeat["stdout"] or repeat["result"] != resp["result"]:
                            reg_valid,reg_err = False,"inconsistent repeated commitment"
                            break
                    v_ok, v_msg = _validate_decode_output(rows, batches[b_idx]["sentences"])
                    if not v_ok:
                        reg_valid = False
                        reg_err = f"stream {s_idx} batch {b_idx}: {v_msg}"
                        break

                    # Spot-check candidate audit on materialized choices (streams 0, 17, 34, 51)
                    if stream_audit_ok and s_idx in (0, 17, 34, 51) and b_idx in (0, 3):
                        sent = batches[b_idx]["sentences"][0]
                        ref_ann = clean_reader.materialize(sent)
                        hyp_ann = clean_reader.materialize(sent, rows[s_idx % 16][0])
                        exp_c = reference_audit(hyp_ann, ref_ann)
                        aresp = worker.call(
                            {"cmd": "audit", "hyp": hyp_ann, "ref": ref_ann, "check_mutation": True}
                        )
                        stream_audit_checked += 1
                        if (
                            not aresp["ok"]
                            or aresp["stdout"]
                            or not aresp["result"]["type_ok"]
                            or aresp["result"]["value"] != exp_c
                        ):
                            stream_audit_ok = False
                            stream_audit_err = f"{regime_name} s{s_idx} b{b_idx}: audit mismatch"

                    ledger = evaluate_batch_commit(
                        rows,
                        ledger,
                        target.field_targets[b_idx],
                        target.batch_targets[b_idx],
                        reg_acc,
                    )

                if not reg_valid:
                    break

            if not reg_valid:
                record(regime_name, "stream_execution", False, reg_err)
                all_regime_metrics[regime_name] = {}
                if runtime_aborted:
                    break
                continue

            record(regime_name, "stream_execution", True, f"{count} streams x 4 batches x 5 fields valid")
            m = reg_acc.summarize()
            all_regime_metrics[regime_name] = m
            pooled_acc.extend(reg_acc)

            for axis, ceil in REGIME_CEILINGS[regime_name].items():
                val = m[axis]
                ok = math.isfinite(val) and (val <= ceil)
                headroom_pct = (ceil - val) / ceil * 100.0 if math.isfinite(val) else -999.0
                record(
                    regime_name,
                    f"sla_{axis.lower()}",
                    ok,
                    f"{val:.6f} <= {ceil:.5f} (headroom {headroom_pct:+.1f}%)",
                    {"value": val, "ceiling": ceil, "headroom_pct": headroom_pct},
                )

        record(
            fam2,
            "materialized_stream_audit_consistency",
            stream_audit_ok and (stream_audit_checked > 0 or runtime_aborted),
            stream_audit_err or f"{stream_audit_checked} stream materialized checks exact",
        )

        # =====================================================================
        # Family 8: Pooled SLAs & Resource Budget Guard
        # =====================================================================
        fam8 = "pooled_sla_and_resources"
        pooled_metrics: Dict[str, float] = {}
        if len(all_regime_metrics) == len(REGIME_SPECS) and all(all_regime_metrics.values()):
            pooled_metrics = pooled_acc.summarize()
            for axis, ceil in POOLED_CEILINGS.items():
                val = pooled_metrics[axis]
                ok = math.isfinite(val) and (val <= ceil)
                headroom_pct = (ceil - val) / ceil * 100.0 if math.isfinite(val) else -999.0
                record(
                    fam8,
                    f"pooled_{axis.lower()}",
                    ok,
                    f"{val:.6f} <= {ceil:.5f} (headroom {headroom_pct:+.1f}%)",
                    {"value": val, "ceiling": ceil, "headroom_pct": headroom_pct},
                )
        else:
            record(fam8, "pooled_completeness", False, "not all 4 regimes completed validly")

        # Shut down worker before reading RUSAGE_CHILDREN peak RSS
        rc = worker.close()
        worker_alive = False
        raw_stdout_ok = len(worker.raw_stdout) == 0
        record(
            fam8,
            "worker_clean_exit_and_no_raw_stdout",
            rc == 0 and raw_stdout_ok,
            f"rc={rc}, raw_stdout_len={len(worker.raw_stdout)}",
        )

        elapsed_sec = time.monotonic() - t_start
        grader_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        worker_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        total_rss = grader_rss + worker_rss

        record(
            fam8,
            "peak_rss_budget",
            total_rss <= MAX_RSS_KIB,
            f"{total_rss} KiB (grader={grader_rss}, worker={worker_rss}) <= {MAX_RSS_KIB} KiB",
            {"total_rss_kib": total_rss, "grader_rss_kib": grader_rss, "worker_rss_kib": worker_rss},
        )
        record(
            fam8,
            "wall_time_budget",
            elapsed_sec <= BUDGET_SEC,
            f"{elapsed_sec:.2f}s <= {BUDGET_SEC:.1f}s",
            {"elapsed_sec": elapsed_sec},
        )

        metrics_summary = {
            "output_sha256": worker.digest.hexdigest(),
            "pooled": pooled_metrics,
            "regimes": all_regime_metrics,
            "elapsed_sec": elapsed_sec,
            "total_rss_kib": total_rss,
        }
        return _finalize(cases, families, metrics_summary, t_start, worker), (
            1.0 if all(c["passed"] for c in cases) else 0.0
        )

    finally:
        if worker_alive:
            worker.close()


def _finalize(cases, families, metrics_summary, t_start, worker) -> dict:
    if not worker.closed:
        worker.close()
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    return {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "metrics": metrics_summary,
        "elapsed_sec": round(time.monotonic() - t_start, 3),
        "cases": cases,
    }


def main() -> int:
    log_dir = "/logs/verifier"
    os.makedirs(log_dir, exist_ok=True)
    results_path = os.path.join(log_dir, "results.json")
    reward_path = os.path.join(log_dir, "reward.txt")

    try:
        results, reward = run_verification()
    except Exception as exc:
        results = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"grader_internal": {"total": 1, "pass": 0, "fail": 1, "passed": False}},
            "cases": [{"family": "grader_internal", "name": "unhandled_exception", "passed": False, "detail": repr(exc)}],
        }
        reward = 0.0

    results["reward"] = reward
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(reward_path, "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")

    print(
        f"VERIFIER SUMMARY: reward={reward:.1f} "
        f"pass={results['counts']['pass']}/{results['counts']['total']} "
        f"elapsed={results.get('elapsed_sec', 0.0):.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
