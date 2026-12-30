"""Blind independent hidden evaluator service for progressive 3D T1 synthesis."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import resource
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time
import traceback

import torch

from dense_reference import solve_dense_reference
from hidden_physics import (
    CEILINGS,
    REGIMES,
    STUDY_QUADRANTS,
    STUDY_SHAPES,
    HiddenPreviewField,
    build_phantom_and_truth,
    build_sigma,
    check_commit_constraints,
    compute_preview_metrics,
    haar_dwt_3d,
    haar_idwt_3d,
    q_transform,
    quadrant_mask,
)

EXPECTED_IMMUTABLE_SHA256 = {
    "flow.py": "97df58301fe3d0d3f91b37377cfed5a2d42e627e7149db494730a29fad63e910",
    "haar.py": "4ca3d23be94ce8d3454472bd0c950481f8299b5171384776b789543eb4399139",
}

STARTER_MUTABLE_SHA256 = {
    "sampling.py": "948ba9f6471264c31f4b8eeb1f6e66476b43e39fe85f9f76a555cbcdecf64d54",
    "objective.py": "944945efcd970e01fce2b9aa1cafba8bf073206ba076f60683b14947bd33b128",
}

BUDGET = 32
MAX_COMBINED_RSS_MIB = 3072.0
WORKSPACE_DIR = "/workspace"
RESULTS_PATH = "/logs/verifier/results.json"
REWARD_PATH = "/logs/verifier/reward.txt"


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_regular_file(path: str) -> bool:
    try:
        st = os.lstat(path)
        return stat.S_ISREG(st.st_mode)
    except OSError:
        return False


def _send_msg(conn: socket.socket, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    conn.sendall(struct.pack("!Q", len(data)) + data)


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = conn.recv_into(mv[got:])
        if chunk == 0:
            raise EOFError("Worker IPC closed unexpectedly")
        got += chunk
    return bytes(buf)


def _recv_msg(conn: socket.socket):
    header = _recv_exact(conn, 8)
    (length,) = struct.unpack("!Q", header)
    return pickle.loads(_recv_exact(conn, length))


def _service_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class WorkerSession:
    def __init__(self, tmp_dir: str):
        self.sock_path = os.path.join(tmp_dir, "ipc.sock")
        self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.srv.bind(self.sock_path)
        self.srv.listen(1)
        self.srv.settimeout(60.0)
        env = os.environ.copy()
        env.update(
            {
                "OPENBLAS_NUM_THREADS": "2",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "TORCH_NUM_THREADS": "2",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
        )
        self.proc = subprocess.Popen(
            [sys.executable, "/tests/worker_runner.py", self.sock_path],
            cwd=WORKSPACE_DIR,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.conn, _ = self.srv.accept()
        self.conn.settimeout(120.0)
        # Unlink socket path immediately after connection established
        try:
            os.unlink(self.sock_path)
        except OSError:
            pass
        self.worker_rss_mib = 0.0
        self.init_msg = _recv_msg(self.conn)
        self.worker_rss_mib = max(self.worker_rss_mib, float(self.init_msg.get("rss_mib", 0.0)))

    def run_objective_tests(self):
        _send_msg(self.conn, {"cmd": "objective_unit_tests"})
        resp = _recv_msg(self.conn)
        self.worker_rss_mib = max(self.worker_rss_mib, float(resp.get("rss_mib", 0.0)))
        return resp

    def run_preview(
        self,
        field: HiddenPreviewField,
        z0: torch.Tensor,
        atlas: torch.Tensor,
        sigma: torch.Tensor,
        budget: int = BUDGET,
        make_noncontig: bool = False,
    ):
        _send_msg(
            self.conn,
            {
                "cmd": "run_preview",
                "z0": z0.contiguous().numpy(),
                "atlas": atlas.contiguous().numpy(),
                "sigma": sigma.contiguous().numpy(),
                "acquired": field.acquired.contiguous().numpy(),
                "observed": field.observed.contiguous().numpy(),
                "budget": budget,
                "make_noncontig": make_noncontig,
            },
        )
        while True:
            msg = _recv_msg(self.conn)
            mtype = msg.get("type")
            if mtype == "probe":
                x = torch.from_numpy(msg["x"].copy())
                h = torch.from_numpy(msg["history"].copy())
                v, logs = field(msg["t"], x, h)
                _send_msg(
                    self.conn,
                    {
                        "type": "probe_resp",
                        "v": v.contiguous().numpy(),
                        "logs": logs.contiguous().numpy(),
                    },
                )
            elif mtype in ("preview_done", "preview_error", "error"):
                self.worker_rss_mib = max(self.worker_rss_mib, float(msg.get("rss_mib", 0.0)))
                return msg
            else:
                raise RuntimeError(f"Unexpected worker message: {mtype}")

    def close(self):
        try:
            _send_msg(self.conn, {"cmd": "shutdown"})
            bye = _recv_msg(self.conn)
            self.worker_rss_mib = max(self.worker_rss_mib, float(bye.get("rss_mib", 0.0)))
        except Exception:
            pass
        try:
            self.conn.close()
        except Exception:
            pass
        try:
            self.srv.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5.0)
        except Exception:
            self.proc.kill()
            self.proc.wait()
        stdout_raw = b""
        if self.proc.stdout:
            stdout_raw = self.proc.stdout.read()
        return len(stdout_raw)


def main() -> None:
    t_start = time.time()
    torch.set_grad_enabled(False)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    cases = []
    families = {}

    def record_case(family: str, name: str, passed: bool, details: dict):
        cases.append({"family": family, "name": name, "passed": bool(passed), "details": details})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    # ------------------------------------------------------------------
    # Family 1: File integrity & anti-bypass preconditions
    # ------------------------------------------------------------------
    files_ok = True
    for fname, exp_hash in EXPECTED_IMMUTABLE_SHA256.items():
        fpath = os.path.join(WORKSPACE_DIR, fname)
        reg = _is_regular_file(fpath)
        actual = _sha256(fpath) if reg else None
        ok = reg and actual == exp_hash
        if not ok:
            files_ok = False
        record_case(
            "integrity_and_anti_bypass",
            f"immutable_{fname}",
            ok,
            {"regular_file": reg, "expected_sha256": exp_hash, "actual_sha256": actual},
        )

    for fname, starter_hash in STARTER_MUTABLE_SHA256.items():
        fpath = os.path.join(WORKSPACE_DIR, fname)
        reg = _is_regular_file(fpath)
        actual = _sha256(fpath) if reg else None
        ok = reg and actual is not None and actual != starter_hash
        if not ok:
            files_ok = False
        record_case(
            "integrity_and_anti_bypass",
            f"modified_{fname}",
            ok,
            {"regular_file": reg, "starter_sha256": starter_hash, "actual_sha256": actual},
        )

    tmp_dir = tempfile.mkdtemp(prefix="bme191_eval_")
    session = None
    worker_rss_mib = 0.0
    total_stdout_bytes = 0
    bypass_all_ok = True
    nonzero_history_seen = 0
    total_previews_run = 0
    any_mutated = False

    try:
        session = WorkerSession(tmp_dir)
        init_ok = session.init_msg.get("type") == "ready"
        init_stdout_len = int(session.init_msg.get("init_stdout_len", 0))
        total_stdout_bytes += init_stdout_len
        record_case(
            "integrity_and_anti_bypass",
            "worker_import_clean",
            bool(init_ok and init_stdout_len == 0),
            {"init_type": session.init_msg.get("type"), "init_stdout_len": init_stdout_len, "error": session.init_msg.get("error")},
        )

        if not init_ok:
            raise RuntimeError(f"Worker failed to import candidate modules: {session.init_msg.get('error')}")

        # ------------------------------------------------------------------
        # Family 2: Objective unit checks (strided, boundaries, immutability)
        # ------------------------------------------------------------------
        obj_resp = session.run_objective_tests()
        total_stdout_bytes += int(obj_resp.get("stdout_len", 0))
        if obj_resp.get("type") == "objective_unit_tests_result":
            for c in obj_resp["cases"]:
                record_case("objective_unit_checks", c["name"], c["passed"], c)
        else:
            record_case("objective_unit_checks", "objective_suite_exec", False, obj_resp)

        # ------------------------------------------------------------------
        # Family 3: Contract invariants, noncontiguous views, interleaved repeat
        # ------------------------------------------------------------------
        gen_a = torch.Generator().manual_seed(91001)
        P_a, truth_a = build_phantom_and_truth((1, 1, 8, 12, 16), "standard", 0, gen_a)
        p_a = haar_dwt_3d(P_a)
        z0_a = torch.randn(p_a.shape, generator=gen_a, dtype=torch.float64)
        sig_a = build_sigma(p_a.shape, "standard", gen_a)
        acq_a = quadrant_mask(p_a.shape, [0, 1])
        obs_a = torch.where(acq_a, q_transform(haar_dwt_3d(truth_a)), torch.zeros_like(p_a))

        gen_b = torch.Generator().manual_seed(91002)
        P_b, truth_b = build_phantom_and_truth((1, 1, 12, 12, 16), "focal", 1, gen_b)
        p_b = haar_dwt_3d(P_b)
        z0_b = torch.randn(p_b.shape, generator=gen_b, dtype=torch.float64)
        sig_b = build_sigma(p_b.shape, "focal", gen_b)
        acq_b = quadrant_mask(p_b.shape, [0, 2, 3])
        obs_b = torch.where(acq_b, q_transform(haar_dwt_3d(truth_b)), torch.zeros_like(p_b))

        def run_and_check_driver(field, z0, atlas, sigma, make_noncontig=False):
            nonlocal total_stdout_bytes, bypass_all_ok, nonzero_history_seen, total_previews_run, any_mutated
            resp = session.run_preview(field, z0, atlas, sigma, BUDGET, make_noncontig=make_noncontig)
            total_stdout_bytes += int(resp.get("stdout_len", 0))
            if resp.get("type") != "preview_done":
                bypass_all_ok = False
                return None, resp
            total_previews_run += 1
            if resp.get("nonzero_history_calls", 0) > 0:
                nonzero_history_seen += 1
            if resp.get("mutated", False):
                any_mutated = True
            cc = resp["call_counts"]
            pc = int(resp["probe_calls"])
            drv_ok = (
                1 <= pc <= BUDGET
                and cc.get("dwt", 0) >= 1
                and cc.get("idwt", 0) >= 1
                and cc.get("integrate", 0) == 1
                and cc.get("loss", 0) == pc
                and resp.get("contract_violation") is None
            )
            if not drv_ok:
                bypass_all_ok = False
            mid = torch.from_numpy(resp["middle"].copy())
            img = torch.from_numpy(resp["image"].copy())
            mem = torch.from_numpy(resp["memory"].copy())
            return (mid, img, mem), resp

        f_a1 = HiddenPreviewField(z0_a, p_a, sig_a, acq_a, obs_a, "standard", 1, seed=92001)
        out_a1, resp_a1 = run_and_check_driver(f_a1, z0_a, P_a, sig_a, make_noncontig=True)

        f_b = HiddenPreviewField(z0_b, p_b, sig_b, acq_b, obs_b, "focal", 2, seed=92002)
        out_b, resp_b = run_and_check_driver(f_b, z0_b, P_b, sig_b, make_noncontig=False)

        f_a2 = HiddenPreviewField(z0_a, p_a, sig_a, acq_a, obs_a, "standard", 1, seed=92001)
        out_a2, resp_a2 = run_and_check_driver(f_a2, z0_a, P_a, sig_a, make_noncontig=False)

        noncontig_ok = False
        if out_a1 is not None:
            noncontig_ok, nc_det = check_commit_constraints(z0_a, p_a, sig_a, acq_a, obs_a, *out_a1)
            nc_det["probe_calls"] = resp_a1.get("probe_calls")
            nc_det["mutated"] = resp_a1.get("mutated")
            noncontig_ok = noncontig_ok and (not resp_a1.get("mutated", False))
        else:
            nc_det = {"error": resp_a1.get("error")}
        record_case("contract_invariants_and_determinism", "noncontiguous_inputs_and_commit", noncontig_ok, nc_det)

        interleaved_ok = False
        if out_a1 is not None and out_b is not None and out_a2 is not None:
            d_mid = float((out_a1[0] - out_a2[0]).abs().max())
            d_img = float((out_a1[1] - out_a2[1]).abs().max())
            d_mem = float((out_a1[2] - out_a2[2]).abs().max())
            max_diff = max(d_mid, d_img, d_mem)
            interleaved_ok = max_diff <= 1e-14
            rep_det = {"d_mid": d_mid, "d_img": d_img, "d_mem": d_mem, "max_diff": max_diff}
        else:
            rep_det = {"error": "interleaved preview failed"}
        record_case("contract_invariants_and_determinism", "interleaved_repeat_determinism", interleaved_ok, rep_det)

        # ------------------------------------------------------------------
        # Families 4-9: Six clinical/physical acquisition regimes (36 previews)
        # ------------------------------------------------------------------
        all_scored_metrics = []
        all_commits_valid = True

        for reg_idx, regime in enumerate(REGIMES):
            fam_name = f"regime_{regime}"
            regime_metrics = []
            regime_commits_ok = True

            for study_idx in range(2):
                study_seed = 700000 + reg_idx * 10000 + study_idx * 1000
                gen = torch.Generator().manual_seed(study_seed)
                shape = STUDY_SHAPES[regime][study_idx]
                P, truth = build_phantom_and_truth(shape, regime, study_idx, gen)
                p_wav = haar_dwt_3d(P)
                c_shape = p_wav.shape
                z0 = torch.randn(c_shape, generator=gen, dtype=torch.float64)
                sigma = build_sigma(c_shape, regime, gen)
                B_full = q_transform(haar_dwt_3d(truth))
                quad_seq = STUDY_QUADRANTS[regime][study_idx]

                mu_ref = p_wav.clone()
                mu_cand = p_wav.clone()
                atlas_cand = P.clone()
                study_failed = False

                for commit_idx in range(3):
                    quads = quad_seq[: commit_idx + 1]
                    acq = quadrant_mask(c_shape, quads)
                    obs = torch.where(acq, B_full, torch.zeros_like(B_full))
                    field_seed = 800000 + reg_idx * 10000 + study_idx * 1000 + commit_idx * 10

                    if study_failed:
                        record_case(
                            fam_name,
                            f"{regime}_s{study_idx}_c{commit_idx}_commit",
                            False,
                            {"error": "study aborted due to earlier invalid commit"},
                        )
                        continue

                    f_ref = HiddenPreviewField(z0, mu_ref, sigma, acq, obs, regime, commit_idx, seed=field_seed)
                    M_ref, I_ref, R_ref = solve_dense_reference(f_ref, z0, mu_ref, sigma, n_steps_1=32, n_steps_2=64)
                    assert f_ref.calls == 384, f"Reference must use 384 evals, got {f_ref.calls}"

                    f_cand = HiddenPreviewField(z0, mu_cand, sigma, acq, obs, regime, commit_idx, seed=field_seed)
                    out_c, resp_c = run_and_check_driver(
                        f_cand, z0, atlas_cand, sigma, make_noncontig=(commit_idx == 1)
                    )

                    if out_c is None:
                        study_failed = True
                        regime_commits_ok = False
                        all_commits_valid = False
                        record_case(
                            fam_name,
                            f"{regime}_s{study_idx}_c{commit_idx}_commit",
                            False,
                            {"error": resp_c.get("error"), "contract_violation": resp_c.get("contract_violation")},
                        )
                        continue

                    mid_c, img_c, mem_c = out_c
                    commit_ok, c_det = check_commit_constraints(z0, mu_cand, sigma, acq, obs, mid_c, img_c, mem_c)
                    c_det["probe_calls"] = resp_c.get("probe_calls")
                    c_det["quadrants"] = list(quads)

                    if not commit_ok:
                        study_failed = True
                        regime_commits_ok = False
                        all_commits_valid = False
                        record_case(fam_name, f"{regime}_s{study_idx}_c{commit_idx}_commit", False, c_det)
                        continue

                    metrics = compute_preview_metrics(P, sigma, acq, mid_c, img_c, mem_c, M_ref, I_ref, R_ref)
                    c_det["metrics"] = {
                        "intensity": metrics[0],
                        "detail": metrics[1],
                        "monitor": metrics[2],
                        "memory": metrics[3],
                    }
                    record_case(fam_name, f"{regime}_s{study_idx}_c{commit_idx}_commit", True, c_det)
                    regime_metrics.append(metrics)
                    all_scored_metrics.append(metrics)

                    # Advance candidate & reference conditioning streams independently
                    X_ref_end = haar_dwt_3d(I_ref)
                    mu_ref = p_wav + 0.8 * (1.0 - R_ref) * (X_ref_end - p_wav)

                    X_cand_end = haar_dwt_3d(img_c)
                    mu_cand = p_wav + 0.8 * (1.0 - mem_c) * (X_cand_end - p_wav)
                    atlas_cand = haar_idwt_3d(mu_cand)

            # Check regime max ceilings across all 6 previews
            ceils = CEILINGS[regime]
            axis_names = ("intensity", "detail", "monitor", "memory")
            if regime_commits_ok and len(regime_metrics) == 6:
                max_vals = [max(m[k] for m in regime_metrics) for k in range(4)]
                for k, aname in enumerate(axis_names):
                    val = max_vals[k]
                    ceil = ceils[k]
                    record_case(
                        fam_name,
                        f"{regime}_max_{aname}",
                        val <= ceil,
                        {"value": val, "ceiling": ceil, "ratio": val / ceil, "headroom_pct": 100.0 * (1.0 - val / ceil)},
                    )
            else:
                for k, aname in enumerate(axis_names):
                    record_case(
                        fam_name,
                        f"{regime}_max_{aname}",
                        False,
                        {"error": "incomplete or invalid regime commits", "completed_previews": len(regime_metrics)},
                    )

        # Finish anti-bypass & behavioral invariant checks
        record_case(
            "integrity_and_anti_bypass",
            "authentic_driver_and_probe_path",
            bool(bypass_all_ok and total_previews_run >= 39),
            {"bypass_all_ok": bypass_all_ok, "total_previews_run": total_previews_run},
        )
        record_case(
            "contract_invariants_and_determinism",
            "readonly_inputs_not_mutated",
            not any_mutated,
            {"any_mutated": any_mutated},
        )
        record_case(
            "contract_invariants_and_determinism",
            "dynamic_history_coupling_used",
            nonzero_history_seen == total_previews_run and total_previews_run > 0,
            {"nonzero_history_seen": nonzero_history_seen, "total_previews_run": total_previews_run},
        )

        # Close worker and measure final stdout & combined RSS
        proc_stdout_bytes = session.close()
        worker_rss_mib = max(worker_rss_mib, session.worker_rss_mib)
        total_stdout_bytes += proc_stdout_bytes
        session = None

        record_case(
            "contract_invariants_and_determinism",
            "zero_candidate_stdout",
            total_stdout_bytes == 0,
            {"total_stdout_bytes": total_stdout_bytes},
        )

        # ------------------------------------------------------------------
        # Family 10: Pooled 36-preview accuracy & resource budget
        # ------------------------------------------------------------------
        axis_names = ("intensity", "detail", "monitor", "memory")
        pooled_ceils = CEILINGS["pooled"]
        if all_commits_valid and len(all_scored_metrics) == 36:
            pooled_vals = [sum(m[k] for m in all_scored_metrics) / 36.0 for k in range(4)]
            for k, aname in enumerate(axis_names):
                val = pooled_vals[k]
                ceil = pooled_ceils[k]
                record_case(
                    "pooled_accuracy_and_resources",
                    f"pooled_mean_{aname}",
                    val <= ceil,
                    {"value": val, "ceiling": ceil, "ratio": val / ceil, "headroom_pct": 100.0 * (1.0 - val / ceil)},
                )
        else:
            for k, aname in enumerate(axis_names):
                record_case(
                    "pooled_accuracy_and_resources",
                    f"pooled_mean_{aname}",
                    False,
                    {"error": "incomplete scored previews", "completed_scored_previews": len(all_scored_metrics)},
                )

    except Exception as exc:
        record_case(
            "integrity_and_anti_bypass",
            "evaluator_runtime_error",
            False,
            {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()},
        )
    finally:
        if session is not None:
            worker_rss_mib = max(worker_rss_mib, session.worker_rss_mib)
            try:
                session.close()
            except Exception:
                pass
        try:
            for entry in os.listdir(tmp_dir):
                os.unlink(os.path.join(tmp_dir, entry))
            os.rmdir(tmp_dir)
        except OSError:
            pass

    srv_rss = _service_rss_mib()
    elapsed_sec = time.time() - t_start
    combined_rss = srv_rss + worker_rss_mib
    record_case(
        "pooled_accuracy_and_resources",
        "combined_peak_rss_budget",
        combined_rss <= MAX_COMBINED_RSS_MIB,
        {
            "service_rss_mib": round(srv_rss, 2),
            "worker_rss_mib": round(worker_rss_mib, 2),
            "combined_rss_mib": round(combined_rss, 2),
            "limit_mib": MAX_COMBINED_RSS_MIB,
            "elapsed_sec": round(elapsed_sec, 2),
        },
    )

    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    all_passed = (total > 0 and failed == 0)

    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    summary = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "elapsed_sec": round(elapsed_sec, 2),
        "families": families,
        "cases": cases,
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(REWARD_PATH, "w", encoding="utf-8") as f:
        f.write("1.0\n" if all_passed else "0.0\n")


if __name__ == "__main__":
    main()
