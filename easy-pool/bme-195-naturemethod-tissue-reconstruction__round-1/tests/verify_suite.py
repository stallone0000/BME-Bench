"""Independent blind verifier for closed-loop section reconstruction."""
import hashlib
import json
import os
import pathlib
import pickle
import resource
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import numpy as np

from hidden_regimes import (
    HIDDEN_REGIMES,
    draw_capture,
    evaluate_section,
    illum_fraction,
    rename_kind_lane,
    reverse_section_and_captures,
    sample_section,
)
from limits import (
    CAUSAL_CHANGE_MIN,
    CAUSAL_PRESERVE_TOL,
    IMMUTABLE_SHA256,
    MAX_COMBINED_RSS_MIB,
    MAX_TORCH_THREADS,
    MAX_WALL_SECONDS,
    POOLED_CEILINGS,
    REGIME_CEILINGS,
    RENAME_MAX_ABS_TOL,
    REPEAT_MAX_ABS_TOL,
    REVERSE_MEAN_EUCLID_TOL,
    SECTIONS_PER_REGIME,
    STARTER_EDITABLE_SHA256,
)

WORKSPACE = pathlib.Path("/workspace")
LOG_DIR = pathlib.Path("/logs/verifier")
TESTS_DIR = pathlib.Path(__file__).resolve().parent


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def get_self_peak_rss_mib() -> float:
    try:
        for line in pathlib.Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _send_msg(fd: int, obj) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("!Q", len(payload))
    view = memoryview(hdr + payload)
    sent = 0
    while sent < len(view):
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("Pipe to worker closed")
        sent += n


def _recv_msg(fd: int):
    hdr = b""
    while len(hdr) < 8:
        chunk = os.read(fd, 8 - len(hdr))
        if not chunk:
            return None
        hdr += chunk
    (length,) = struct.unpack("!Q", hdr)
    buf = bytearray()
    while len(buf) < length:
        chunk = os.read(fd, min(65536, length - len(buf)))
        if not chunk:
            raise EOFError("Unexpected EOF from worker")
        buf.extend(chunk)
    return pickle.loads(bytes(buf))


class WorkerClient:
    def __init__(self, pkg_dir: pathlib.Path):
        self.p2c_r, self.p2c_w = os.pipe()
        self.c2p_r, self.c2p_w = os.pipe()
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "TORCH_NUM_THREADS": "1",
            "PYTHONHASHSEED": "0",
        }
        cmd = [
            sys.executable,
            "-I",
            str(TESTS_DIR / "worker.py"),
            "--pkg-dir",
            str(pkg_dir),
            "--in-fd",
            str(self.p2c_r),
            "--out-fd",
            str(self.c2p_w),
        ]
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(pkg_dir),
            env=env,
            pass_fds=(self.p2c_r, self.c2p_w),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        os.close(self.p2c_r)
        os.close(self.c2p_w)
        self.worker_peak_rss_mib = 0.0

        ready = _recv_msg(self.c2p_r)
        if ready is None or ready.get("cmd") != "ready":
            stderr_out = ""
            try:
                self.proc.wait(timeout=2)
                stderr_out = self.proc.stderr.read().decode("utf-8", errors="replace")[:2000]
            except Exception:
                pass
            err = ready.get("error", "Worker failed to start") if isinstance(ready, dict) else "Worker crashed on startup"
            tb = ready.get("traceback", "") if isinstance(ready, dict) else stderr_out
            raise RuntimeError(f"Worker init failed: {err}\n{tb}")
        self.worker_peak_rss_mib = max(self.worker_peak_rss_mib, float(ready.get("rss_mib", 0.0)))

    def run_live_section(self, section: dict, latent: dict, broad_seed: int, narrow_seed: int):
        _send_msg(self.p2c_w, {"cmd": "run_section", "section": section})

        # Step 1: wait for P_8 commitment
        m1 = _recv_msg(self.c2p_r)
        if m1 is None:
            raise RuntimeError("Worker terminated before committing P_8")
        if m1.get("cmd") == "section_error":
            raise RuntimeError(f"Candidate error before P_8: {m1['error']}")
        if m1.get("cmd") != "commit_p8":
            raise RuntimeError(f"Unexpected worker message: {m1.get('cmd')}")
        P8 = m1["P8"]

        # Irrevocably draw broad capture using committed P_8
        w = float(latent["focus"])
        A_true = illum_fraction(latent["R"], P8, w)
        broad = draw_capture(
            latent["broad_meta"],
            latent["B"],
            latent["V"],
            A_true,
            np.random.default_rng(broad_seed),
        )
        _send_msg(self.p2c_w, {"cmd": "broad_capture", "capture": broad})

        # Step 2: wait for P_5 commitment
        m2 = _recv_msg(self.c2p_r)
        if m2 is None:
            raise RuntimeError("Worker terminated before committing P_5")
        if m2.get("cmd") == "section_error":
            raise RuntimeError(f"Candidate error before P_5: {m2['error']}")
        if m2.get("cmd") != "commit_p5":
            raise RuntimeError(f"Unexpected worker message: {m2.get('cmd')}")
        P5 = m2["P5"]

        # Irrevocably draw narrow capture using committed P_8 and P_5
        L2_true = (1.0 - 0.45 * A_true) * illum_fraction(latent["B"], P5, 0.8 * w)
        narrow = draw_capture(
            latent["narrow_meta"],
            latent["C"],
            latent["V"],
            L2_true,
            np.random.default_rng(narrow_seed),
        )
        _send_msg(self.p2c_w, {"cmd": "narrow_capture", "capture": narrow})

        # Step 3: wait for completion
        m3 = _recv_msg(self.c2p_r)
        if m3 is None:
            raise RuntimeError("Worker terminated before finishing section")
        if m3.get("cmd") == "section_error":
            raise RuntimeError(f"Candidate error after P_5: {m3['error']}")
        if m3.get("cmd") != "section_done":
            raise RuntimeError(f"Unexpected worker message: {m3.get('cmd')}")

        self.worker_peak_rss_mib = max(self.worker_peak_rss_mib, float(m3.get("rss_mib", 0.0)))
        return m3, broad, narrow

    def run_recorded_section(self, section: dict, broad: dict, narrow: dict):
        """Replay a section with fixed recorded captures (no resampling)."""
        _send_msg(self.p2c_w, {"cmd": "run_section", "section": section})

        m1 = _recv_msg(self.c2p_r)
        if m1 is None or m1.get("cmd") != "commit_p8":
            err = m1.get("error", "unexpected termination") if isinstance(m1, dict) else "EOF"
            raise RuntimeError(f"Recorded replay failed at P_8: {err}")
        _send_msg(self.p2c_w, {"cmd": "broad_capture", "capture": broad})

        m2 = _recv_msg(self.c2p_r)
        if m2 is None or m2.get("cmd") != "commit_p5":
            err = m2.get("error", "unexpected termination") if isinstance(m2, dict) else "EOF"
            raise RuntimeError(f"Recorded replay failed at P_5: {err}")
        _send_msg(self.p2c_w, {"cmd": "narrow_capture", "capture": narrow})

        m3 = _recv_msg(self.c2p_r)
        if m3 is None or m3.get("cmd") != "section_done":
            err = m3.get("error", "unexpected termination") if isinstance(m3, dict) else "EOF"
            raise RuntimeError(f"Recorded replay failed at completion: {err}")

        self.worker_peak_rss_mib = max(self.worker_peak_rss_mib, float(m3.get("rss_mib", 0.0)))
        return m3

    def close(self):
        try:
            _send_msg(self.p2c_w, {"cmd": "shutdown"})
            reply = _recv_msg(self.c2p_r)
            if isinstance(reply, dict):
                self.worker_peak_rss_mib = max(self.worker_peak_rss_mib, float(reply.get("rss_mib", 0.0)))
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
            self.proc.kill()
            self.proc.wait()


def write_results(cases: list, families: dict, meta: dict) -> bool:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = len(cases) - n_pass
    all_ok = (len(cases) > 0) and (n_fail == 0)
    payload = {
        "counts": {"total": len(cases), "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
        "meta": meta,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text("1.0\n" if all_ok else "0.0\n")
    return all_ok


def main():
    t_start = time.monotonic()
    cases = []
    families = {}
    meta = {}

    def add_case(family: str, name: str, passed: bool, detail: dict):
        cases.append({"family": family, "name": name, "passed": bool(passed), "detail": detail})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    # 1. Workspace integrity & anti-bypass static check
    integrity_ok = True
    for rel, expected_sha in IMMUTABLE_SHA256.items():
        p = WORKSPACE / rel
        exists = p.is_file()
        actual = sha256_file(p) if exists else None
        ok = exists and (actual == expected_sha)
        if not ok:
            integrity_ok = False
        add_case(
            "workspace_integrity",
            f"immutable_{rel}",
            ok,
            {"expected": expected_sha, "actual": actual},
        )

    for rel, starter_sha in STARTER_EDITABLE_SHA256.items():
        p = WORKSPACE / rel
        exists = p.is_file()
        actual = sha256_file(p) if exists else None
        ok = exists and (actual != starter_sha)
        if not ok:
            integrity_ok = False
        add_case(
            "workspace_integrity",
            f"modified_{rel}",
            ok,
            {"starter": starter_sha, "actual": actual},
        )

    if not integrity_ok:
        meta["abort_reason"] = "workspace_integrity_failed"
        meta["wall_sec"] = round(time.monotonic() - t_start, 3)
        write_results(cases, families, meta)
        return

    # 2. Copy ONLY the five models/ files to an isolated temporary directory
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="bme195_iso_"))
    worker = None
    try:
        iso_models = tmp_dir / "models"
        iso_models.mkdir(parents=True, exist_ok=True)
        for fname in ("__init__.py", "sampling.py", "engine.py", "self_attention.py", "model.py"):
            shutil.copy2(WORKSPACE / "models" / fname, iso_models / fname)

        try:
            worker = WorkerClient(tmp_dir)
            add_case("isolation_and_runtime", "worker_startup", True, {"rss_mib": round(worker.worker_peak_rss_mib, 2)})
        except Exception as exc:
            add_case("isolation_and_runtime", "worker_startup", False, {"error": str(exc)})
            meta["wall_sec"] = round(time.monotonic() - t_start, 3)
            write_results(cases, families, meta)
            return

        # 3. Evaluate all 6 hidden regimes x 40 independent sections = 240 sections
        regime_means = {}
        sa_inits_min = 999999
        sa_active_sections = 0
        sa_fps = set()
        max_torch_threads_seen = 0
        all_no_children = True
        total_sections_run = 0
        aborted = False

        # Base seeds chosen independently for Role B
        BASE_SEC_SEED = 918273000
        BASE_BROAD_SEED = 736152000
        BASE_NARROW_SEED = 554031000

        for r_idx, (r_name, r_cfg) in enumerate(HIDDEN_REGIMES):
            sec_metrics = []
            r_error = None
            for s_idx in range(SECTIONS_PER_REGIME):
                if time.monotonic() - t_start > MAX_WALL_SECONDS:
                    r_error = f"Wall-clock budget exceeded ({MAX_WALL_SECONDS}s) at {r_name}[{s_idx}]"
                    aborted = True
                    break
                sec_seed = BASE_SEC_SEED + r_idx * 1000 + s_idx
                b_seed = BASE_BROAD_SEED + r_idx * 1000 + s_idx
                n_seed = BASE_NARROW_SEED + r_idx * 1000 + s_idx
                section, latent = sample_section(r_cfg, sec_seed)
                try:
                    out, _, _ = worker.run_live_section(section, latent, b_seed, n_seed)
                except Exception as exc:
                    r_error = f"Execution error at {r_name}[{s_idx}]: {exc}"
                    aborted = True
                    break

                trace = out["trace"]
                F = out["F"]
                P8, P5, P2 = trace[0], trace[3], trace[6]
                m = evaluate_section(P8, P5, P2, F, latent)
                sec_metrics.append(m)

                total_sections_run += 1
                sa_inits_min = min(sa_inits_min, out["sa_inits"])
                if out["sa_inits"] >= 1 and (out["sa_calls"] >= 1 or bool(out["sa_fp"])):
                    sa_active_sections += 1
                if out["sa_fp"]:
                    sa_fps.add(out["sa_fp"])
                max_torch_threads_seen = max(max_torch_threads_seen, out["torch_threads"])
                all_no_children = all_no_children and bool(out["no_children"])

            if r_error is not None:
                add_case(r_name, "execution", False, {"error": r_error, "completed": len(sec_metrics)})
                break

            means = {
                k: float(np.mean([m[k] for m in sec_metrics]))
                for k in POOLED_CEILINGS.keys()
            }
            regime_means[r_name] = means
            recoil_lim = (
                REGIME_CEILINGS["recoil_tracking_high"]
                if r_cfg["recoil_class"] == "high"
                else REGIME_CEILINGS["recoil_tracking_low"]
            )
            ceilings_this = {
                "illumination_loss": REGIME_CEILINGS["illumination_loss"],
                "broad_tracking": REGIME_CEILINGS["broad_tracking"],
                "recoil_tracking": recoil_lim,
                "reference_localization": REGIME_CEILINGS["reference_localization"],
                "contact_loss": REGIME_CEILINGS["contact_loss"],
            }
            for metric_name, lim in ceilings_this.items():
                val = means[metric_name]
                headroom_pct = 100.0 * (1.0 - val / lim)
                add_case(
                    r_name,
                    metric_name,
                    val <= lim,
                    {
                        "value": val,
                        "ceiling": lim,
                        "headroom_pct": round(headroom_pct, 2),
                        "recoil_class": r_cfg["recoil_class"],
                    },
                )

        # 4. Pooled evaluation across all 6 regimes
        if not aborted and len(regime_means) == len(HIDDEN_REGIMES):
            pooled = {}
            for metric_name, lim in POOLED_CEILINGS.items():
                val = float(np.mean([regime_means[r_name][metric_name] for r_name, _ in HIDDEN_REGIMES]))
                pooled[metric_name] = val
                headroom_pct = 100.0 * (1.0 - val / lim)
                add_case(
                    "pooled_metrics",
                    metric_name,
                    val <= lim,
                    {"value": val, "ceiling": lim, "headroom_pct": round(headroom_pct, 2)},
                )
            meta["pooled_metrics"] = pooled
            meta["regime_means"] = regime_means

        # 5. Seven additional interface, determinism, invariance, equivariance, and causality executions
        if not aborted:
            try:
                base_cfg = HIDDEN_REGIMES[0][1]
                other_cfg = HIDDEN_REGIMES[4][1]
                sec_base, lat_base = sample_section(base_cfg, 888001)
                sec_other, lat_other = sample_section(other_cfg, 888002)

                # Execution 1: base replay section
                out_base, broad_base, narrow_base = worker.run_live_section(sec_base, lat_base, 888101, 888201)
                # Execution 2: intervening different section
                out_other, _, _ = worker.run_live_section(sec_other, lat_other, 888102, 888202)
                # Execution 3: exact repeat of base section separated by intervening run
                out_rep, _, _ = worker.run_live_section(sec_base, lat_base, 888101, 888201)

                rep_diffs = [
                    float(np.abs(a - b).max())
                    for a, b in zip(out_base["trace"], out_rep["trace"])
                ] + [float(np.abs(out_base["F"] - out_rep["F"]).max())]
                rep_max = max(rep_diffs)
                add_case(
                    "replay_and_invariance",
                    "repeat_determinism",
                    rep_max <= REPEAT_MAX_ABS_TOL,
                    {"max_abs_diff": rep_max, "tol": REPEAT_MAX_ABS_TOL},
                )

                # Execution 4: one-to-one renaming of kind and lane IDs
                sec_ren = rename_kind_lane(sec_base)
                out_ren, _, _ = worker.run_live_section(sec_ren, lat_base, 888101, 888201)
                ren_diffs = [
                    float(np.abs(a - b).max())
                    for a, b in zip(out_base["trace"], out_ren["trace"])
                ] + [float(np.abs(out_base["F"] - out_ren["F"]).max())]
                ren_max = max(ren_diffs)
                add_case(
                    "replay_and_invariance",
                    "kind_lane_renaming_invariance",
                    ren_max <= RENAME_MAX_ABS_TOL,
                    {"max_abs_diff": ren_max, "tol": RENAME_MAX_ABS_TOL},
                )

                # Execution 5: independent anchor & query reversal with recorded counts (no resampling)
                sec_rev, broad_rev, narrow_rev = reverse_section_and_captures(sec_base, broad_base, narrow_base)
                out_rev = worker.run_recorded_section(sec_rev, broad_rev, narrow_rev)
                rev_checks = {
                    "P8": float(np.linalg.norm(out_rev["trace"][0][::-1] - out_base["trace"][0], axis=1).mean()),
                    "P5": float(np.linalg.norm(out_rev["trace"][3][::-1] - out_base["trace"][3], axis=1).mean()),
                    "P2": float(np.linalg.norm(out_rev["trace"][6][::-1] - out_base["trace"][6], axis=1).mean()),
                    "F": float(np.linalg.norm(out_rev["F"][::-1] - out_base["F"], axis=1).mean()),
                }
                rev_ok = all(v <= REVERSE_MEAN_EUCLID_TOL for v in rev_checks.values())
                add_case(
                    "replay_and_invariance",
                    "anchor_query_reversal_equivariance",
                    rev_ok,
                    {"mean_euclid_diffs": rev_checks, "tol": REVERSE_MEAN_EUCLID_TOL},
                )

                # Execution 6: resample ONLY broad count randomness
                out_b_res, _, _ = worker.run_live_section(sec_base, lat_base, 888999, 888201)
                p8_diff_b = float(np.abs(out_b_res["trace"][0] - out_base["trace"][0]).max())
                p5_diff_b = float(np.abs(out_b_res["trace"][3] - out_base["trace"][3]).max())
                add_case(
                    "replay_and_invariance",
                    "broad_causality_and_assimilation",
                    (p8_diff_b <= CAUSAL_PRESERVE_TOL) and (p5_diff_b > CAUSAL_CHANGE_MIN),
                    {
                        "P8_max_abs_diff": p8_diff_b,
                        "P8_tol": CAUSAL_PRESERVE_TOL,
                        "P5_max_abs_diff": p5_diff_b,
                        "P5_min_change": CAUSAL_CHANGE_MIN,
                    },
                )

                # Execution 7: resample ONLY narrow count randomness
                out_n_res, _, _ = worker.run_live_section(sec_base, lat_base, 888101, 888998)
                p8_to_p5_diff = max(
                    float(np.abs(out_n_res["trace"][i] - out_base["trace"][i]).max())
                    for i in range(4)  # steps t=8,7,6,5
                )
                p2_diff_n = float(np.abs(out_n_res["trace"][6] - out_base["trace"][6]).max())
                add_case(
                    "replay_and_invariance",
                    "narrow_causality_and_assimilation",
                    (p8_to_p5_diff <= CAUSAL_PRESERVE_TOL) and (p2_diff_n > CAUSAL_CHANGE_MIN),
                    {
                        "P8_to_P5_max_abs_diff": p8_to_p5_diff,
                        "P8_to_P5_tol": CAUSAL_PRESERVE_TOL,
                        "P2_max_abs_diff": p2_diff_n,
                        "P2_min_change": CAUSAL_CHANGE_MIN,
                    },
                )

                for out_extra in (out_base, out_other, out_rep, out_ren, out_rev, out_b_res, out_n_res):
                    total_sections_run += 1
                    sa_inits_min = min(sa_inits_min, out_extra["sa_inits"])
                    if out_extra["sa_inits"] >= 1 and (out_extra["sa_calls"] >= 1 or bool(out_extra["sa_fp"])):
                        sa_active_sections += 1
                    if out_extra["sa_fp"]:
                        sa_fps.add(out_extra["sa_fp"])
                    max_torch_threads_seen = max(max_torch_threads_seen, out_extra["torch_threads"])
                    all_no_children = all_no_children and bool(out_extra["no_children"])

            except Exception as exc:
                add_case("replay_and_invariance", "replay_suite_execution", False, {"error": str(exc)})

        # 6. Anti-bypass, thread, child-process, memory, and wall-clock checks
        sa_ok = (
            total_sections_run > 0
            and sa_inits_min >= 1
            and sa_active_sections == total_sections_run
            and len(sa_fps) >= 2
        )
        add_case(
            "isolation_and_runtime",
            "self_attention_instantiated_and_used",
            sa_ok,
            {
                "sections_run": total_sections_run,
                "min_inits_per_section": sa_inits_min if total_sections_run else 0,
                "active_sections": sa_active_sections,
                "distinct_output_fingerprints": len(sa_fps),
            },
        )
        add_case(
            "isolation_and_runtime",
            "thread_and_process_limits",
            (max_torch_threads_seen <= MAX_TORCH_THREADS) and all_no_children,
            {
                "max_torch_threads": max_torch_threads_seen,
                "limit": MAX_TORCH_THREADS,
                "no_child_processes": all_no_children,
            },
        )

        worker.close()
        worker_rss = float(worker.worker_peak_rss_mib)
        worker = None

        grader_rss = get_self_peak_rss_mib()
        combined_rss = grader_rss + worker_rss
        wall_sec = time.monotonic() - t_start

        add_case(
            "isolation_and_runtime",
            "memory_budget",
            combined_rss <= MAX_COMBINED_RSS_MIB,
            {
                "grader_peak_rss_mib": round(grader_rss, 2),
                "worker_peak_rss_mib": round(worker_rss, 2),
                "combined_rss_mib": round(combined_rss, 2),
                "limit_mib": MAX_COMBINED_RSS_MIB,
            },
        )
        add_case(
            "isolation_and_runtime",
            "wall_clock_budget",
            wall_sec <= MAX_WALL_SECONDS,
            {
                "wall_sec": round(wall_sec, 3),
                "limit_sec": MAX_WALL_SECONDS,
            },
        )
        meta["grader_peak_rss_mib"] = round(grader_rss, 2)
        meta["worker_peak_rss_mib"] = round(worker_rss, 2)
        meta["combined_rss_mib"] = round(combined_rss, 2)
    finally:
        if worker is not None:
            worker.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    meta["wall_sec"] = round(time.monotonic() - t_start, 3)
    write_results(cases, families, meta)


if __name__ == "__main__":
    main()
