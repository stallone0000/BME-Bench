"""Main blind verifier service process for progressive 3D T1 synthesis."""
from __future__ import annotations

import json
import math
import os
import resource
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

import torch

from dense_solver import solve_dense_reference
from hidden_studies import (
    REGIMES,
    build_edge_study,
    build_scored_study,
    make_shot_tensors,
    make_velocity_service,
)
from ipc_wire import recv_message, send_message
from math_ops import (
    AXES,
    POOLED_CEILINGS,
    REGIME_CEILINGS,
    ConditionalOperator,
    check_commit_invariants,
    compute_preview_metrics,
    next_conditioning_image,
)

# Import unmodified Haar transforms from /workspace ONLY after verifying SHA-256
EXPECTED_HAAR_SHA = "4ca3d23be94ce8d3454472bd0c950481f8299b5171384776b789543eb4399139"
WATCHDOG_SECONDS = 540
MAX_COMBINED_RSS_MIB = 1350.0
BUDGET = 32
LOG_DIR = "/logs/verifier"


class WatchdogTimeout(Exception):
    pass


def _alarm_handler(_signum, _frame):
    raise WatchdogTimeout(f"Python verifier watchdog exceeded {WATCHDOG_SECONDS}s")


def _load_trusted_haar():
    import hashlib
    haar_path = "/workspace/haar.py"
    with open(haar_path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if digest != EXPECTED_HAAR_SHA:
        raise RuntimeError(f"haar.py integrity check failed: {digest}")
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")
    import haar as haar_mod
    return haar_mod.dwt_3d, haar_mod.idwt_3d


class GraderSession:
    def __init__(self, tmpdir: str) -> None:
        self.tmpdir = tmpdir
        self.stdout_capture = os.path.join(tmpdir, "worker_stdout.log")
        self.p2c_r, self.p2c_w = os.pipe()
        self.c2p_r, self.c2p_w = os.pipe()
        self.worker_maxrss_kib = 0

        env = os.environ.copy()
        env.update(
            {
                "OPENBLAS_NUM_THREADS": "2",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "TORCH_NUM_THREADS": "2",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONUNBUFFERED": "1",
                "CUDA_VISIBLE_DEVICES": "",
            }
        )
        worker_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "candidate_worker.py")
        self.proc = subprocess.Popen(
            [
                sys.executable,
                worker_script,
                "--ipc-in",
                str(self.p2c_r),
                "--ipc-out",
                str(self.c2p_w),
                "--stdout-capture",
                self.stdout_capture,
            ],
            pass_fds=(self.p2c_r, self.c2p_w),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        os.close(self.p2c_r)
        os.close(self.c2p_w)

    def wait_ready(self) -> dict[str, Any]:
        meta, _ = recv_message(self.c2p_r)
        self.worker_maxrss_kib = max(self.worker_maxrss_kib, int(meta.get("worker_maxrss_kib", 0)))
        return meta

    def run_unit_objective(self) -> dict[str, Any]:
        send_message(self.p2c_w, {"cmd": "unit_objective"})
        meta, _ = recv_message(self.c2p_r)
        self.worker_maxrss_kib = max(self.worker_maxrss_kib, int(meta.get("worker_maxrss_kib", 0)))
        return meta

    def run_preview(
        self,
        z0: torch.Tensor,
        atlas: torch.Tensor,
        sigma: torch.Tensor,
        acquired: torch.Tensor,
        observed: torch.Tensor,
        encoding: torch.Tensor,
        carry: torch.Tensor,
        service_fn,
        budget: int = BUDGET,
        stride_mode: int = 0,
    ) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        send_message(
            self.p2c_w,
            {"cmd": "run_preview", "budget": budget, "stride_mode": stride_mode},
            {
                "z0": z0,
                "atlas": atlas,
                "sigma": sigma,
                "acquired": acquired,
                "observed": observed,
                "encoding": encoding,
                "carry": carry,
            },
        )
        calls = 0
        max_hist = 0.0
        while True:
            meta, tensors = recv_message(self.c2p_r)
            cmd = meta.get("cmd")
            if cmd == "probe_query":
                calls += 1
                if calls > budget:
                    send_message(self.p2c_w, {"ok": False, "error": f"service budget exceeded ({calls} > {budget})"})
                    continue
                t_val = float(meta["t"])
                x = tensors["x"]
                hist = tensors["history"]
                if not (math.isfinite(t_val) and 0.0 <= t_val <= 1.0):
                    send_message(self.p2c_w, {"ok": False, "error": f"invalid t={t_val}"})
                    continue
                if float(x.abs().max()) > 32.0 or float(hist.abs().max()) > 4.0:
                    send_message(self.p2c_w, {"ok": False, "error": "x or history exceeded bounds"})
                    continue
                h_cur = float(hist.abs().max())
                if h_cur > max_hist:
                    max_hist = h_cur
                v, logs = service_fn(t_val, x, hist)
                send_message(self.p2c_w, {"ok": True}, {"v": v, "logs": logs})
            elif cmd == "preview_done":
                self.worker_maxrss_kib = max(self.worker_maxrss_kib, int(meta.get("worker_maxrss_kib", 0)))
                meta["service_calls"] = calls
                meta["service_max_hist"] = max_hist
                return meta, tensors
            else:
                raise RuntimeError(f"Unexpected worker message: {cmd}")

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                send_message(self.p2c_w, {"cmd": "shutdown"})
                meta, _ = recv_message(self.c2p_r)
                self.worker_maxrss_kib = max(self.worker_maxrss_kib, int(meta.get("worker_maxrss_kib", 0)))
        except Exception:
            pass
        for fd in (self.p2c_w, self.c2p_r):
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except Exception:
                pass

    def combined_rss_mib(self) -> float:
        svc_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return (svc_kib + self.worker_maxrss_kib) / 1024.0


def main() -> int:
    os.makedirs(LOG_DIR, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    torch.set_grad_enabled(False)

    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(WATCHDOG_SECONDS)

    t_start = time.time()
    cases: list[dict[str, Any]] = []
    families: dict[str, dict[str, Any]] = {}

    def record_case(family: str, name: str, ok: bool, detail: dict[str, Any] | None = None) -> None:
        entry = {"family": family, "name": name, "pass": bool(ok)}
        if detail:
            entry["detail"] = detail
        cases.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if ok:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    tmpdir = tempfile.mkdtemp(prefix="bme191_verify_")
    session: GraderSession | None = None
    summary: dict[str, Any] = {}

    try:
        # 1. Start worker and check submission integrity / imports
        session = GraderSession(tmpdir)
        ready = session.wait_ready()
        fcheck = ready.get("file_check", {})
        record_case(
            "submission_integrity_and_antibypass",
            "files_and_hashes",
            bool(fcheck.get("ok", False)),
            {"errors": fcheck.get("errors", [])},
        )
        record_case(
            "submission_integrity_and_antibypass",
            "clean_import_and_stdout_silence",
            bool(ready.get("import_ok", False)) and int(ready.get("stdout_bytes", -1)) == 0,
            {"import_error": ready.get("import_error", ""), "stdout_bytes": ready.get("stdout_bytes", -1)},
        )

        if not (fcheck.get("ok", False) and ready.get("import_ok", False)):
            # Cannot safely run candidate code if files/imports failed
            summary["aborted_early"] = "submission_or_import_failed"
        else:
            dwt_3d, idwt_3d = _load_trusted_haar()

            # 2. Objective score field unit tests
            unit_res = session.run_unit_objective()
            for ucase in unit_res.get("cases", []):
                record_case(
                    "objective_score_field_unit",
                    ucase["name"],
                    bool(ucase["ok"]),
                    {"error": ucase.get("error", "")},
                )

            # 3. Interface, boundary shapes, strided views, and interleaved statelessness repeat
            edge_min = build_edge_study("edge_min_shape", (8, 8, 8), seed=88001)
            edge_strided = build_edge_study("edge_noncubic_strided", (12, 20, 16), seed=88002)

            # 3a. Run non-cubic strided preview FIRST (stride_mode=1)
            enc_s, acq_s, obs_s = make_shot_tensors(edge_strided, 1, dwt_3d)
            atlas_s = edge_strided["V"]
            mu_s = torch.cat(dwt_3d(atlas_s), dim=1)
            carry_s = torch.full_like(edge_strided["z0"], 0.23)
            op_s = ConditionalOperator(enc_s, acq_s, obs_s, mu_s, edge_strided["sigma"], edge_strided["z0"])
            meta_s1, out_s1 = session.run_preview(
                edge_strided["z0"],
                atlas_s,
                edge_strided["sigma"],
                acq_s,
                obs_s,
                enc_s,
                carry_s,
                make_velocity_service(edge_strided, op_s),
                stride_mode=1,
            )
            ok_s1 = bool(meta_s1.get("ok", False))
            diag_s1: dict[str, Any] = {"hygiene_errors": meta_s1.get("hygiene_errors", []), "error": meta_s1.get("error", "")}
            if ok_s1:
                ok_c, cdiag = check_commit_invariants(
                    op_s, out_s1["middle"], out_s1["image"], out_s1["memory"],
                    tuple(edge_strided["z0"].shape), tuple(atlas_s.shape), dwt_3d
                )
                ok_s1 = ok_s1 and ok_c
                diag_s1.update(cdiag)
            record_case("interface_bounds_and_statelessness", "noncubic_strided_preview", ok_s1, diag_s1)

            # 3b. Interleave a DIFFERENT subject/shape (minimum contract shape 8x8x8)
            enc_m, acq_m, obs_m = make_shot_tensors(edge_min, 0, dwt_3d)
            atlas_m = edge_min["V"]
            mu_m = torch.cat(dwt_3d(atlas_m), dim=1)
            carry_m = torch.zeros_like(edge_min["z0"])
            op_m = ConditionalOperator(enc_m, acq_m, obs_m, mu_m, edge_min["sigma"], edge_min["z0"])
            meta_m, out_m = session.run_preview(
                edge_min["z0"],
                atlas_m,
                edge_min["sigma"],
                acq_m,
                obs_m,
                enc_m,
                carry_m,
                make_velocity_service(edge_min, op_m),
                stride_mode=0,
            )
            ok_m = bool(meta_m.get("ok", False))
            diag_m: dict[str, Any] = {"hygiene_errors": meta_m.get("hygiene_errors", []), "error": meta_m.get("error", "")}
            if ok_m:
                ok_c, cdiag = check_commit_invariants(
                    op_m, out_m["middle"], out_m["image"], out_m["memory"],
                    tuple(edge_min["z0"].shape), tuple(atlas_m.shape), dwt_3d
                )
                ok_m = ok_m and ok_c
                diag_m.update(cdiag)
            record_case("interface_bounds_and_statelessness", "min_shape_8x8x8_preview", ok_m, diag_m)

            # 3c. Interleaved REPEAT of non-cubic preview with DIFFERENT strides (stride_mode=2) -> must match <= 1e-14!
            meta_s2, out_s2 = session.run_preview(
                edge_strided["z0"],
                atlas_s,
                edge_strided["sigma"],
                acq_s,
                obs_s,
                enc_s,
                carry_s,
                make_velocity_service(edge_strided, op_s),
                stride_mode=2,
            )
            ok_rep = bool(ok_s1 and meta_s2.get("ok", False))
            rep_diag: dict[str, Any] = {"hygiene_errors": meta_s2.get("hygiene_errors", []), "error": meta_s2.get("error", "")}
            if ok_rep:
                diffs = {
                    k: float((out_s1[k] - out_s2[k]).abs().max())
                    for k in ("middle", "image", "memory")
                }
                rep_diag["max_abs_diff"] = diffs
                ok_rep = all(math.isfinite(v) and v <= 1e-14 for v in diffs.values())
            record_case("interface_bounds_and_statelessness", "interleaved_strided_repeat_1e14", ok_rep, rep_diag)

            # 4. Scored 6 regimes x 2 studies x 3 irreversible shots = 36 previews
            all_preview_metrics: list[dict[str, float]] = []
            regime_summary: dict[str, Any] = {}
            all_scored_commits_ok = True
            total_antibypass_ok = True

            for regime in REGIMES:
                fam_name = f"regime_{regime.lower()}"
                reg_metrics: list[dict[str, float]] = []
                reg_commits_ok = True

                for study_idx in range(2):
                    study = build_scored_study(regime, study_idx)
                    V = study["V"]
                    z0 = study["z0"]
                    sigma = study["sigma"]
                    p_atlas = torch.cat(dwt_3d(V), dim=1)

                    atlas_ref = V.clone()
                    carry_ref = torch.zeros_like(z0)
                    atlas_cand = V.clone()
                    carry_cand = torch.zeros_like(z0)
                    study_aborted = False

                    for shot_idx in range(3):
                        shot_label = f"{regime}_s{study_idx}_shot{shot_idx + 1}"
                        if study_aborted:
                            record_case(fam_name, f"{shot_label}_commit", False, {"error": "aborted after prior invalid commit"})
                            reg_commits_ok = False
                            all_scored_commits_ok = False
                            continue

                        enc, acq, obs = make_shot_tensors(study, shot_idx, dwt_3d)
                        mu_ref = torch.cat(dwt_3d(atlas_ref), dim=1)
                        mu_cand = torch.cat(dwt_3d(atlas_cand), dim=1)
                        op_ref = ConditionalOperator(enc, acq, obs, mu_ref, sigma, z0)
                        op_cand = ConditionalOperator(enc, acq, obs, mu_cand, sigma, z0)

                        # Dense 312-eval float64 reference
                        mid_ref, fin_ref, mem_ref, ref_evals = solve_dense_reference(
                            op_ref, mu_ref, carry_ref, make_velocity_service(study, op_ref)
                        )
                        assert ref_evals == 312, f"Expected 312 dense ref evals, got {ref_evals}"
                        img_ref = idwt_3d(fin_ref[:, :1], *torch.split(fin_ref[:, 1:], 1, dim=1))

                        # Candidate evaluation over IPC (with varied stride mode on shot 2!)
                        smode = 1 if (shot_idx == 1 and study_idx == 1) else 0
                        meta_c, out_c = session.run_preview(
                            z0,
                            atlas_cand,
                            sigma,
                            acq,
                            obs,
                            enc,
                            carry_cand,
                            make_velocity_service(study, op_cand),
                            budget=BUDGET,
                            stride_mode=smode,
                        )
                        cand_ok = bool(meta_c.get("ok", False))
                        if not cand_ok:
                            total_antibypass_ok = False

                        cdiag: dict[str, Any] = {
                            "calls": meta_c.get("service_calls", 0),
                            "hygiene_errors": meta_c.get("hygiene_errors", []),
                            "error": meta_c.get("error", ""),
                        }
                        if cand_ok:
                            commit_ok, inv_diag = check_commit_invariants(
                                op_cand, out_c["middle"], out_c["image"], out_c["memory"],
                                tuple(z0.shape), tuple(V.shape), dwt_3d
                            )
                            cdiag.update(inv_diag)
                        else:
                            commit_ok = False

                        if not (cand_ok and commit_ok):
                            record_case(fam_name, f"{shot_label}_commit", False, cdiag)
                            study_aborted = True
                            reg_commits_ok = False
                            all_scored_commits_ok = False
                            continue

                        m_dict = compute_preview_metrics(
                            V, op_ref,
                            out_c["middle"], out_c["image"], out_c["memory"],
                            mid_ref, img_ref, mem_ref,
                            dwt_3d,
                        )
                        cdiag["metrics"] = m_dict
                        record_case(fam_name, f"{shot_label}_commit", True, cdiag)
                        reg_metrics.append(m_dict)
                        all_preview_metrics.append(m_dict)

                        # Independent progression for reference and candidate
                        atlas_ref = next_conditioning_image(p_atlas, img_ref, mem_ref, dwt_3d, idwt_3d)
                        carry_ref = mem_ref
                        atlas_cand = next_conditioning_image(p_atlas, out_c["image"], out_c["memory"], dwt_3d, idwt_3d)
                        carry_cand = out_c["memory"]

                # Regime worst-preview locks (all 6 previews must exist and pass all 5 axes)
                reg_max: dict[str, float | None] = {}
                for axis in AXES:
                    ceil = REGIME_CEILINGS[regime][axis]
                    if reg_commits_ok and len(reg_metrics) == 6:
                        worst = max(m[axis] for m in reg_metrics)
                        ok_ax = math.isfinite(worst) and worst <= ceil
                        reg_max[axis] = worst
                        record_case(
                            fam_name,
                            f"lock_{axis}",
                            ok_ax,
                            {"worst": worst, "ceiling": ceil, "ratio": worst / ceil},
                        )
                    else:
                        reg_max[axis] = None
                        record_case(
                            fam_name,
                            f"lock_{axis}",
                            False,
                            {"error": "incomplete_regime_due_to_invalid_commit", "ceiling": ceil},
                        )
                regime_summary[regime] = reg_max

            # 5. Pooled mean SLA locks across all 36 previews
            pooled_means: dict[str, float | None] = {}
            for axis in AXES:
                ceil = POOLED_CEILINGS[axis]
                if all_scored_commits_ok and len(all_preview_metrics) == 36:
                    mean_val = sum(m[axis] for m in all_preview_metrics) / 36.0
                    ok_p = math.isfinite(mean_val) and mean_val <= ceil
                    pooled_means[axis] = mean_val
                    record_case(
                        "pooled_sla_locks",
                        f"pooled_{axis}",
                        ok_p,
                        {"mean": mean_val, "ceiling": ceil, "ratio": mean_val / ceil},
                    )
                else:
                    pooled_means[axis] = None
                    record_case(
                        "pooled_sla_locks",
                        f"pooled_{axis}",
                        False,
                        {"error": f"completed {len(all_preview_metrics)}/36 valid previews", "ceiling": ceil},
                    )

            # 6. Final resource budget & anti-bypass summary checks
            rss_mib = session.combined_rss_mib()
            record_case(
                "submission_integrity_and_antibypass",
                "runtime_hygiene_and_antibypass_all_previews",
                total_antibypass_ok,
                {},
            )
            record_case(
                "submission_integrity_and_antibypass",
                "combined_peak_rss_limit",
                rss_mib <= MAX_COMBINED_RSS_MIB,
                {"combined_peak_rss_mib": round(rss_mib, 2), "limit_mib": MAX_COMBINED_RSS_MIB},
            )

            summary = {
                "elapsed_sec": round(time.time() - t_start, 3),
                "combined_peak_rss_mib": round(rss_mib, 2),
                "pooled_means": pooled_means,
                "regime_max": regime_summary,
            }

    except WatchdogTimeout as exc:
        record_case("submission_integrity_and_antibypass", "watchdog_timeout", False, {"error": str(exc)})
        summary["error"] = str(exc)
    except Exception as exc:
        record_case("submission_integrity_and_antibypass", "grader_runtime_exception", False, {"error": str(exc)})
        summary["error"] = str(exc)
    finally:
        signal.alarm(0)
        if session is not None:
            session.close()
        try:
            for fn in os.listdir(tmpdir):
                os.unlink(os.path.join(tmpdir, fn))
            os.rmdir(tmpdir)
        except OSError:
            pass

    total = len(cases)
    passed = sum(1 for c in cases if c["pass"])
    failed = total - passed
    # Must have completed full verification suite (no early abort) and 0 failures
    reward = 1.0 if (total > 0 and failed == 0 and "aborted_early" not in summary) else 0.0

    results_doc = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "cases": cases,
        "summary": summary,
    }

    with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results_doc, f, indent=2)
    with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward}\n")

    print(f"Verifier complete: pass={passed}/{total} fail={failed} reward={reward}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
