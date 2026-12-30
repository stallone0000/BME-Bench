"""Blind independent hidden verifier for paired laboratory reconstruction."""

from __future__ import annotations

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
from typing import Any

import numpy as np

from cohorts import (
    EXPECTED_PANEL_SHA256,
    HIDDEN_REGIMES,
    generate_probe,
    generate_study,
    load_reference_model,
    ref_simulate,
    slice_release,
)

# Exact SHA-256 of starter model.py bytes outside the extension region.
EXPECTED_PREFIX_SHA256 = (
    "0489158364c6de2110db5dd9eecbfa42dbcf9356d317803fc7ffed94b27bf66d"
)
EXPECTED_SUFFIX_SHA256 = (
    "1a4e6d661ad3525d871ee908709b45cd0befc446d0b7616cd5fcc8afe1376e6b"
)
BEGIN_MARKER = b"  # BEGIN EXTENSION\n"
END_MARKER = b"  # END EXTENSION\n"

METRIC_NAMES = [
    "diff_v_minus_U",
    "log_P_over_Y_ch0_2",
    "log_P_over_Y_ch3_7",
    "contrast_log_PQ_minus_YA",
    "bridge_s_minus_S",
]

CEILINGS = {
    "pooled": (0.0281, 0.0192, 0.00151, 0.00885, 0.311),
    "standard": (0.0283, 0.01935, 0.00153, 0.00895, 0.319),
    "elevated_retention": (0.0299, 0.0205, 0.00168, 0.00945, 0.323),
    "high_exchange": (0.0307, 0.0213, 0.00174, 0.00965, 0.319),
}

MAX_RSS_MIB = 3072.0
REPLAY_ATOL = 1e-7
DETERMINISM_ATOL = 1e-10
EARLY_STOP_FACTOR = 5.0


class WorkerClient:
    """Manages an isolated candidate worker process communicating over binary pipes."""

    def __init__(self, workspace: Path, tests_dir: Path):
        p2c_r, p2c_w = os.pipe()
        c2p_r, c2p_w = os.pipe()
        os.set_inheritable(p2c_r, True)
        os.set_inheritable(c2p_w, True)
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "2"
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["TORCH_NUM_THREADS"] = "2"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.proc = subprocess.Popen(
            [
                sys.executable,
                str(tests_dir / "worker.py"),
                "--workspace",
                str(workspace),
                "--fd-in",
                str(p2c_r),
                "--fd-out",
                str(c2p_w),
            ],
            pass_fds=(p2c_r, c2p_w),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        os.close(p2c_r)
        os.close(c2p_w)
        self.tx = os.fdopen(p2c_w, "wb", buffering=0)
        self.rx = os.fdopen(c2p_r, "rb", buffering=0)
        self.peak_rss_kb = 0
        init_resp = self._recv()
        self._update_rss(init_resp.get("rss_kb", 0))
        if not init_resp.get("ok"):
            raise RuntimeError(init_resp.get("error", "worker failed to initialize"))

    def _read_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.rx.read(n - len(buf))
            if not chunk:
                err_tail = ""
                if self.proc.stderr is not None:
                    try:
                        err_tail = self.proc.stderr.read(2048).decode("utf-8", errors="replace")
                    except Exception:
                        pass
                raise RuntimeError(f"worker exited unexpectedly ({err_tail.strip()})")
            buf.extend(chunk)
        return bytes(buf)

    def _send(self, obj: Any) -> None:
        payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        self.tx.write(struct.pack("!Q", len(payload)))
        self.tx.write(payload)
        self.tx.flush()

    def _recv(self) -> dict[str, Any]:
        (length,) = struct.unpack("!Q", self._read_exact(8))
        return pickle.loads(self._read_exact(length))

    def _poll_proc_vmhwm_kb(self) -> int:
        try:
            txt = Path(f"/proc/{self.proc.pid}/status").read_text()
            for line in txt.splitlines():
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1])
        except Exception:
            pass
        return 0

    def _update_rss(self, reported_kb: int) -> None:
        hwm = self._poll_proc_vmhwm_kb()
        self.peak_rss_kb = max(self.peak_rss_kb, int(reported_kb), hwm)

    def reconstruct(self, batch: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        self._send({"op": "reconstruct", "batch": batch})
        resp = self._recv()
        self._update_rss(resp.get("rss_kb", 0))
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "reconstruct failed"))
        return resp["u"], resp["s"]

    def simulate(self, batch: dict[str, np.ndarray], edits: np.ndarray) -> tuple[np.ndarray, int]:
        self._send({"op": "simulate", "batch": batch, "edits": edits})
        resp = self._recv()
        self._update_rss(resp.get("rss_kb", 0))
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "simulate failed"))
        return resp["y"], int(resp["hook_rows"])

    def shutdown(self, timeout_sec: float = 5.0) -> tuple[bool, str]:
        try:
            self._update_rss(0)
            self._send({"op": "shutdown"})
            resp = self._recv()
            self._update_rss(resp.get("rss_kb", 0))
        except Exception as exc:
            self.kill()
            return False, f"shutdown IPC failed: {exc}"
        try:
            rc = self.proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            self.kill()
            return False, f"worker did not exit within {timeout_sec}s"
        finally:
            self._close_streams()
        if rc != 0:
            return False, f"worker exited with nonzero code {rc}"
        return True, "ok"

    def _close_streams(self) -> None:
        for s in (self.tx, self.rx):
            try:
                s.close()
            except Exception:
                pass

    def kill(self) -> None:
        try:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait(timeout=2.0)
        except Exception:
            pass
        self._close_streams()


def classify_study(batch: dict[str, np.ndarray]) -> str:
    if float(np.max(batch["exchange"])) > 0.23:
        return "high_exchange"
    if float(np.max(batch["retain"])) > 0.30:
        return "elevated_retention"
    return "standard"


def study_error_arrays(
    v: np.ndarray,
    s: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    truth: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    e_u = v - truth["U"]
    e1 = e_u[:, 1:, :] - e_u[:, :-1, :]
    log_py = np.log(P / truth["Y"])
    e2 = log_py[:, :, :3]
    e3 = log_py[:, :, 3:]
    e4 = np.log(P / Q) - np.log(truth["Y"] / truth["A"])
    e5 = s - truth["S_full"]
    return e1, e2, e3, e4, e5


class ResultRecorder:
    def __init__(self):
        self.cases: list[dict[str, Any]] = []
        self.families: dict[str, dict[str, Any]] = {}

    def record(self, family: str, name: str, passed: bool, detail: str = "", extra: dict[str, Any] | None = None):
        item: dict[str, Any] = {"family": family, "name": name, "pass": bool(passed), "detail": detail}
        if extra:
            item.update(extra)
        self.cases.append(item)
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "pass_all": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["pass_all"] = False

    def summary(self, metrics: dict[str, Any], resources: dict[str, Any]) -> dict[str, Any]:
        total = len(self.cases)
        n_pass = sum(1 for c in self.cases if c["pass"])
        n_fail = total - n_pass
        return {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "families": self.families,
            "cases": self.cases,
            "metrics": metrics,
            "resources": resources,
        }


def check_integrity(workspace: Path, rec: ResultRecorder) -> bool:
    fam = "integrity_and_contract_bytes"
    ok = True
    model_path = workspace / "model.py"
    panel_path = workspace / "panel.npz"

    if not model_path.is_file():
        rec.record(fam, "model_py_exists", False, "missing /workspace/model.py")
        return False
    rec.record(fam, "model_py_exists", True, "present")

    raw = model_path.read_bytes()
    b_cnt = raw.count(b"# BEGIN EXTENSION")
    e_cnt = raw.count(b"# END EXTENSION")
    markers_ok = (
        b_cnt == 1
        and e_cnt == 1
        and BEGIN_MARKER in raw
        and END_MARKER in raw
        and raw.index(BEGIN_MARKER) < raw.index(END_MARKER)
    )
    rec.record(
        fam,
        "extension_markers_exact",
        markers_ok,
        f"begin_count={b_cnt} end_count={e_cnt}",
    )
    if not markers_ok:
        ok = False
    else:
        i0 = raw.index(BEGIN_MARKER) + len(BEGIN_MARKER)
        i1 = raw.index(END_MARKER)
        pre_h = hashlib.sha256(raw[:i0]).hexdigest()
        suf_h = hashlib.sha256(raw[i1:]).hexdigest()
        bytes_ok = (pre_h == EXPECTED_PREFIX_SHA256) and (suf_h == EXPECTED_SUFFIX_SHA256)
        rec.record(
            fam,
            "frozen_model_bytes_intact",
            bytes_ok,
            f"prefix_match={pre_h == EXPECTED_PREFIX_SHA256} suffix_match={suf_h == EXPECTED_SUFFIX_SHA256}",
        )
        if not bytes_ok:
            ok = False

    if not panel_path.is_file():
        rec.record(fam, "panel_npz_intact", False, "missing /workspace/panel.npz")
        ok = False
    else:
        p_h = hashlib.sha256(panel_path.read_bytes()).hexdigest()
        p_ok = p_h == EXPECTED_PANEL_SHA256
        rec.record(fam, "panel_npz_intact", p_ok, f"sha256={p_h[:16]}")
        if not p_ok:
            ok = False
    return ok


def run_probes(worker: WorkerClient, ref_model, rec: ResultRecorder) -> bool:
    fam = "worker_isolation_and_probes"
    all_ok = True

    # Probe 1: Determinism on 2-visit release (same instance, all 4 outputs <= 1e-10)
    try:
        b1, _ = generate_probe(ref_model, seed=9101, n_pat=4, n_vis=2, k_cols=8)
        u1, s1 = worker.reconstruct(b1)
        P1, _ = worker.simulate(b1, u1)
        Q1, _ = worker.simulate(b1, b1["keep"] * u1)

        u2, s2 = worker.reconstruct(b1)
        P2, _ = worker.simulate(b1, u2)
        Q2, _ = worker.simulate(b1, b1["keep"] * u2)

        d_max = max(
            float(np.max(np.abs(u1 - u2))),
            float(np.max(np.abs(s1 - s2))),
            float(np.max(np.abs(P1 - P2))),
            float(np.max(np.abs(Q1 - Q2))),
        )
        det_ok = d_max <= DETERMINISM_ATOL
        rec.record(fam, "probe_determinism_2visit", det_ok, f"max_diff={d_max:.3e}")
        all_ok &= det_ok

        ref_P1 = ref_simulate(ref_model, b1["history"], b1["calendar"], b1["condition"], u1)
        ref_Q1 = ref_simulate(ref_model, b1["history"], b1["calendar"], b1["condition"], b1["keep"] * u1)
        rep_err = max(float(np.max(np.abs(P1 - ref_P1))), float(np.max(np.abs(Q1 - ref_Q1))))
        rep_ok = rep_err <= REPLAY_ATOL
        rec.record(fam, "probe_determinism_replay_exact", rep_ok, f"max_err={rep_err:.3e}")
        all_ok &= rep_ok
    except Exception as exc:
        rec.record(fam, "probe_determinism_2visit", False, str(exc))
        return False

    # Probe 2: Extreme arbitrary edits in [-0.15, 0.15], all-NaN row, 48h year rollover
    try:
        b2, _ = generate_probe(
            ref_model, seed=9102, n_pat=6, n_vis=4, k_cols=24, all_nan_row=True, year_rollover=True
        )
        rng = np.random.default_rng(91020)
        arb_edits = rng.uniform(-0.15, 0.15, size=(6, 4, 3))
        arb_edits[0, :, :] = 0.0
        arb_edits[1, :, :] = 0.15
        arb_edits[2, :, :] = -0.15
        y_sub, hrows = worker.simulate(b2, arb_edits)
        y_ref = ref_simulate(ref_model, b2["history"], b2["calendar"], b2["condition"], arb_edits)
        err = float(np.max(np.abs(y_sub - y_ref)))
        ok2 = err <= REPLAY_ATOL and hrows >= 6 * 4
        rec.record(fam, "probe_arbitrary_replay_extrema", ok2, f"max_err={err:.3e} hook_rows={hrows}")
        all_ok &= ok2
    except Exception as exc:
        rec.record(fam, "probe_arbitrary_replay_extrema", False, str(exc))
        return False

    # Probe 3: Boundary shapes (N=2, T=2, K=4) and (N=8, T=3, K=48)
    try:
        for tag, (np_i, nv_i, kc_i, sd) in [
            ("probe_min_shape_2x2x4", (2, 2, 4, 9103)),
            ("probe_mid_shape_8x3x48", (8, 3, 48, 9104)),
        ]:
            bp, _ = generate_probe(ref_model, seed=sd, n_pat=np_i, n_vis=nv_i, k_cols=kc_i)
            up, sp = worker.reconstruct(bp)
            yp, hrows = worker.simulate(bp, up)
            yref = ref_simulate(ref_model, bp["history"], bp["calendar"], bp["condition"], up)
            err = float(np.max(np.abs(yp - yref)))
            ok_p = err <= REPLAY_ATOL and hrows >= np_i * nv_i
            rec.record(fam, tag, ok_p, f"max_err={err:.3e} hook_rows={hrows}")
            all_ok &= ok_p
    except Exception as exc:
        rec.record(fam, "probe_boundary_shapes", False, str(exc))
        return False

    # Probe 4: Cross-study state isolation (A -> B -> A must match <= 1e-10)
    try:
        bA, _ = generate_probe(ref_model, seed=9105, n_pat=4, n_vis=4, k_cols=48)
        bB, _ = generate_probe(ref_model, seed=9106, n_pat=4, n_vis=4, k_cols=48)
        uA1, sA1 = worker.reconstruct(bA)
        _uB, _sB = worker.reconstruct(bB)
        uA2, sA2 = worker.reconstruct(bA)
        leak = max(float(np.max(np.abs(uA1 - uA2))), float(np.max(np.abs(sA1 - sA2))))
        iso_ok = leak <= DETERMINISM_ATOL
        rec.record(fam, "probe_no_cross_study_leakage", iso_ok, f"max_diff={leak:.3e}")
        all_ok &= iso_ok
    except Exception as exc:
        rec.record(fam, "probe_no_cross_study_leakage", False, str(exc))
        return False

    return all_ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    t_start = time.monotonic()
    workspace = Path(args.workspace)
    out_dir = Path(args.out_dir)
    tests_dir = Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)

    rec = ResultRecorder()
    metrics_out: dict[str, Any] = {"regimes": {}, "pooled": {}}
    worker: WorkerClient | None = None
    all_passed = False

    try:
        integ_ok = check_integrity(workspace, rec)
        if not integ_ok:
            raise RuntimeError("integrity checks failed")

        ref_model = load_reference_model(workspace / "panel.npz")

        try:
            worker = WorkerClient(workspace, tests_dir)
            rec.record("worker_isolation_and_probes", "worker_startup_and_frozen_check", True, "ok")
        except Exception as exc:
            rec.record("worker_isolation_and_probes", "worker_startup_and_frozen_check", False, str(exc))
            raise

        probes_ok = run_probes(worker, ref_model, rec)
        if not probes_ok:
            raise RuntimeError("probe checks failed")

        # Run the 6 scored hidden regimes (2 independent N=144 studies each).
        regime_scores_list: list[list[float]] = []
        early_stopped = False

        for r_spec in HIDDEN_REGIMES:
            r_name = r_spec["name"]
            exp_cls = r_spec["expected_class"]
            study_errs = [[], [], [], [], []]
            study_classes = []

            for s_idx, seed in enumerate(r_spec["seeds"]):
                batch, truth = generate_study(ref_model, seed=seed, cfg=r_spec["cfg"], n_pat=144, n_vis=12)
                s_cls = classify_study(batch)
                if s_cls != exp_cls:
                    raise AssertionError(f"internal generator class mismatch: {s_cls} != {exp_cls}")
                study_classes.append(s_cls)

                v_comm = np.zeros((144, 12, 3), dtype=np.float64)
                s_comm = np.zeros((144, 144), dtype=np.float64)

                # Three sequential releases with irrevocable commitments.
                for rel in range(3):
                    prefix = slice_release(batch, rel)
                    u_rel, s_rel = worker.reconstruct(prefix)
                    v_comm[:, 4 * rel : 4 * (rel + 1), :] = u_rel[:, 4 * rel : 4 * (rel + 1), :]
                    s_comm[:, 48 * rel : 48 * (rel + 1)] = s_rel[:, 48 * rel : 48 * (rel + 1)]

                # Independent replays of original and alternate branches.
                P_sub, hP = worker.simulate(batch, v_comm)
                Q_sub, hQ = worker.simulate(batch, batch["keep"] * v_comm)

                P_ref = ref_simulate(ref_model, batch["history"], batch["calendar"], batch["condition"], v_comm)
                Q_ref = ref_simulate(
                    ref_model, batch["history"], batch["calendar"], batch["condition"], batch["keep"] * v_comm
                )
                err_P = float(np.max(np.abs(P_sub - P_ref)))
                err_Q = float(np.max(np.abs(Q_sub - Q_ref)))
                rep_ok = (err_P <= REPLAY_ATOL) and (err_Q <= REPLAY_ATOL) and (hP >= 144 * 12) and (hQ >= 144 * 12)
                rec.record(
                    r_name,
                    f"study_{s_idx}_replay_and_hooks",
                    rep_ok,
                    f"err_P={err_P:.3e} err_Q={err_Q:.3e} hook_P={hP} hook_Q={hQ}",
                )
                if not rep_ok:
                    early_stopped = True
                    break

                errs = study_error_arrays(v_comm, s_comm, P_sub, Q_sub, truth)
                for m_i in range(5):
                    study_errs[m_i].append(errs[m_i])

            if early_stopped:
                break

            ceil = CEILINGS[exp_cls]
            r_scores = []
            r_entry: dict[str, Any] = {"class": exp_cls, "metrics": {}}
            for m_i, m_name in enumerate(METRIC_NAMES):
                cat = np.concatenate(study_errs[m_i], axis=0)
                rms = float(np.sqrt(np.mean(cat ** 2)))
                limit = ceil[m_i]
                passed = rms <= limit
                ratio = rms / limit
                r_scores.append(rms)
                r_entry["metrics"][m_name] = {
                    "rms": rms,
                    "limit": limit,
                    "ratio": ratio,
                    "headroom_pct": (1.0 - ratio) * 100.0,
                    "pass": passed,
                }
                rec.record(
                    r_name,
                    f"sla_{m_name}",
                    passed,
                    f"rms={rms:.6f} limit={limit:.6f} ratio={ratio:.4f}",
                )
                if rms > EARLY_STOP_FACTOR * limit:
                    early_stopped = True

            metrics_out["regimes"][r_name] = r_entry
            regime_scores_list.append(r_scores)
            if early_stopped:
                rec.record(r_name, "early_stop_triggered", False, "score exceeded 5x regime limit or hard failure")
                break

        # Pooled SLA check (only if all 6 regimes completed).
        if len(regime_scores_list) == len(HIDDEN_REGIMES) and not early_stopped:
            arr_reg = np.array(regime_scores_list, dtype=np.float64)
            pooled_rms = np.sqrt(np.mean(arr_reg ** 2, axis=0))
            p_ceil = CEILINGS["pooled"]
            for m_i, m_name in enumerate(METRIC_NAMES):
                val = float(pooled_rms[m_i])
                limit = p_ceil[m_i]
                passed = val <= limit
                ratio = val / limit
                metrics_out["pooled"][m_name] = {
                    "rms": val,
                    "limit": limit,
                    "ratio": ratio,
                    "headroom_pct": (1.0 - ratio) * 100.0,
                    "pass": passed,
                }
                rec.record(
                    "pooled_sla_and_resources",
                    f"pooled_{m_name}",
                    passed,
                    f"rms={val:.6f} limit={limit:.6f} ratio={ratio:.4f}",
                )
        else:
            rec.record(
                "pooled_sla_and_resources",
                "pooled_all_regimes_completed",
                False,
                f"completed {len(regime_scores_list)}/{len(HIDDEN_REGIMES)} regimes",
            )

        # Clean worker shutdown & resource budget check.
        sd_ok, sd_msg = worker.shutdown(timeout_sec=5.0)
        rec.record("pooled_sla_and_resources", "worker_clean_shutdown", sd_ok, sd_msg)

        peak_rss_mib = worker.peak_rss_kb / 1024.0
        rss_ok = peak_rss_mib <= MAX_RSS_MIB
        rec.record(
            "pooled_sla_and_resources",
            "peak_worker_rss_budget",
            rss_ok,
            f"peak_rss_mib={peak_rss_mib:.2f} limit={MAX_RSS_MIB:.1f}",
        )

        elapsed = time.monotonic() - t_start
        time_ok = elapsed <= 595.0
        rec.record(
            "pooled_sla_and_resources",
            "total_runtime_budget",
            time_ok,
            f"elapsed_sec={elapsed:.2f} limit=595.0",
        )

        worker = None
        all_passed = all(c["pass"] for c in rec.cases) and (len(regime_scores_list) == len(HIDDEN_REGIMES))

    except Exception as exc:
        rec.record("runtime", "unhandled_failure", False, str(exc))
        all_passed = False
    finally:
        if worker is not None:
            worker.kill()

    elapsed_final = time.monotonic() - t_start
    peak_mib = (worker.peak_rss_kb / 1024.0) if worker is not None else 0.0
    # Pull recorded peak RSS if already closed
    for c in rec.cases:
        if c["name"] == "peak_worker_rss_budget" and "peak_rss_mib=" in c["detail"]:
            try:
                peak_mib = float(c["detail"].split("peak_rss_mib=")[1].split()[0])
            except Exception:
                pass

    summary = rec.summary(
        metrics=metrics_out,
        resources={"peak_rss_mib": round(peak_mib, 2), "elapsed_sec": round(elapsed_final, 2)},
    )
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "reward.txt").write_text("1.0\n" if all_passed else "0.0\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
