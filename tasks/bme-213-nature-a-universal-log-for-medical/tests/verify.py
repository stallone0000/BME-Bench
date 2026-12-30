"""Independent blind verifier for retrospective PPG review pipeline."""
from __future__ import annotations

import hashlib
import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import resample

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

EXPECTED_SHA256 = {
    "audit.py": "9d4a3ee2ac35bac603e472b57cb6744f0100cfbf9cb3864500f828591da65194",
    "replay.py": "610593dcb409054c2ed86c37c29ce08e239fd10ceddf55ccbdbabf0257fee6be",
}

POOLED_LIMITS = {
    "trace": 0.048,
    "slope": 0.0705,
    "timing": 0.0945,
    "contour": 0.00645,
    "overlay": 0.115,
}

REGIME_LIMITS = {
    "trace": 0.0604,
    "slope": 0.081,
    "timing": 0.1055,
    "contour": 0.0071,
    "overlay": 0.129,
}

MAX_RSS_MIB = 3072.0
WORKER_TIMEOUT_SEC = 480.0
IO_STEP_TIMEOUT_SEC = 60.0
N_REGIMES = 10
N_ADMISSIONS_PER_REGIME = 9


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def read_vm_hwm_mib(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    return 0.0


def write_all_with_timeout(fd: int, data: bytes, deadline: float) -> None:
    view = memoryview(data)
    sent = 0
    total = len(data)
    while sent < total:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError("worker stdin write timed out")
        _, wlist, _ = select.select([], [fd], [], min(rem, 1.0))
        if not wlist:
            continue
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("worker closed stdin")
        sent += n


def read_exact_with_timeout(fd: int, nbytes: int, deadline: float) -> bytes:
    chunks = []
    got = 0
    while got < nbytes:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError("worker stdout read timed out")
        rlist, _, _ = select.select([fd], [], [], min(rem, 1.0))
        if not rlist:
            continue
        chunk = os.read(fd, nbytes - got)
        if not chunk:
            raise EOFError(f"worker exited early (got {got}/{nbytes} bytes)")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def timing_loss(p: np.ndarray, p_ref: np.ndarray) -> float:
    dmat = np.abs(p[:, None] - p_ref[None, :]).astype(np.float64)
    d1 = np.minimum(10.0, dmat.min(axis=1)).mean()
    d2 = np.minimum(10.0, dmat.min(axis=0)).mean()
    return float(0.5 * (d1 + d2))


def validate_trace_and_peaks(x: np.ndarray, p: np.ndarray, archive_cls) -> str | None:
    if x.shape != (3000,) or not np.isfinite(x).all():
        return "trace not finite or wrong shape"
    if float(np.max(np.abs(x))) > 100000.0:
        return f"trace magnitude exceeds 100000: {float(np.max(np.abs(x)))}"
    seg = x[150:2850]
    if float(seg.std(ddof=0)) <= 1e-8:
        return f"trace std on I too small: {float(seg.std(ddof=0))}"
    if p.ndim != 1 or not (4 <= len(p) <= 100):
        return f"invalid peak count: {len(p)}"
    if np.any(p < 150) or np.any(p >= 2850):
        return "peaks outside I=[150,2850)"
    diffs = np.diff(p)
    if np.any(diffs < 30) or np.any(diffs > 200):
        return f"peak separations outside [30,200]: min={int(diffs.min())}, max={int(diffs.max())}"
    for j in range(len(p) - 1):
        beat = x[p[j] : p[j + 1]]
        if float(beat.max() - beat.min()) <= 1e-9:
            return "cycle peak-to-peak range <= 1e-9"
    arch = archive_cls({0: (x, p)})
    m = arch.window_median_beat(0)
    if m is None or not np.isfinite(m).all() or float(np.std(m, ddof=0)) <= 1e-10:
        return "degenerate median beat M"
    return None


class WorkerSession:
    def __init__(self) -> None:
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
            [sys.executable, str(WORKSPACE / "replay.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(WORKSPACE),
            env=env,
            bufsize=0,
        )
        self.peak_rss_mib = 0.0

    def sample_rss(self) -> None:
        if self.proc.poll() is None:
            rss = read_vm_hwm_mib(self.proc.pid)
            if rss > self.peak_rss_mib:
                self.peak_rss_mib = rss

    def run_admission(self, ledger_df, windows_by_id: dict[int, tuple[np.ndarray, np.ndarray]], deadline: float):
        assert self.proc.stdin is not None and self.proc.stdout is not None
        payload = (ledger_df.to_json(orient="split") + "\n").encode("utf-8")
        step_dl = min(deadline, time.monotonic() + IO_STEP_TIMEOUT_SEC)
        write_all_with_timeout(self.proc.stdin.fileno(), payload, step_dl)
        grp_bytes = read_exact_with_timeout(self.proc.stdout.fileno(), 24 * 8, step_dl)
        grp_f = np.frombuffer(grp_bytes, dtype=np.float64).reshape(4, 6)
        if not np.isfinite(grp_f).all() or not np.all(grp_f == np.floor(grp_f)):
            raise ValueError("non-integer group IDs returned by transport")
        groups = grp_f.astype(np.int64)
        self.sample_rss()
        return groups

    def run_window(self, samples: np.ndarray, deadline: float) -> tuple[np.ndarray, np.ndarray]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        raw = np.ascontiguousarray(samples, dtype=np.float64).tobytes()
        assert len(raw) == 72000
        step_dl = min(deadline, time.monotonic() + IO_STEP_TIMEOUT_SEC)
        write_all_with_timeout(self.proc.stdin.fileno(), raw, step_dl)
        out_bytes = read_exact_with_timeout(self.proc.stdout.fileno(), 3101 * 8, step_dl)
        out = np.frombuffer(out_bytes, dtype=np.float64)
        x = out[:3000].copy()
        n_p_f = out[3000]
        if not np.isfinite(n_p_f) or n_p_f != np.floor(n_p_f) or not (4 <= int(n_p_f) <= 100):
            raise ValueError(f"invalid peak count from transport: {n_p_f}")
        n_p = int(n_p_f)
        p_f = out[3001 : 3001 + n_p]
        if not np.isfinite(p_f).all() or not np.all(p_f == np.floor(p_f)):
            raise ValueError("non-integer peaks from transport")
        p = p_f.astype(np.int64)
        self.sample_rss()
        return x, p

    def close(self) -> str:
        self.sample_rss()
        stderr_text = ""
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5.0)
        try:
            if self.proc.stderr is not None:
                stderr_text = self.proc.stderr.read().decode("utf-8", errors="replace")[-4000:]
        except OSError:
            pass
        return stderr_text


def main() -> int:
    t_start = time.perf_counter()
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    cases: list[dict] = []
    families: dict[str, dict] = {}

    def record(family: str, name: str, passed: bool, detail: str = "", value=None, limit=None):
        cases.append(
            {
                "family": family,
                "name": name,
                "status": "pass" if passed else "fail",
                "detail": detail,
                **({"value": value} if value is not None else {}),
                **({"limit": limit} if limit is not None else {}),
            }
        )
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # --- Family 0: Integrity and Contract ---
    integrity_ok = True
    for fname, expected_hash in EXPECTED_SHA256.items():
        fpath = WORKSPACE / fname
        if not fpath.is_file():
            record("integrity_and_contract", f"intact_{fname}", False, f"missing {fpath}")
            integrity_ok = False
        else:
            got = sha256_file(fpath)
            ok = (got == expected_hash)
            record("integrity_and_contract", f"intact_{fname}", ok, f"sha256={got[:16]}...")
            if not ok:
                integrity_ok = False

    for fname in ("waveforms.py", "beat_overlay.py"):
        ok = (WORKSPACE / fname).is_file()
        record("integrity_and_contract", f"exists_{fname}", ok, "" if ok else f"missing {fname}")
        if not ok:
            integrity_ok = False

    if not integrity_ok:
        return _finalize(cases, families, {}, t_start)

    # Import intact audit.py and hidden_workload
    sys.path.insert(0, str(WORKSPACE))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import audit  # noqa: E402
    import hidden_workload as hw  # noqa: E402

    # --- Main evaluation across 10 regimes x 9 admissions = 90 admissions (2160 windows) ---
    deadline = time.monotonic() + WORKER_TIMEOUT_SEC
    worker = WorkerSession()
    worker_error: str | None = None
    linkage_failures = 0
    validity_failures = 0
    first_validity_err = ""
    first_linkage_err = ""

    regime_means: dict[str, dict[str, float]] = {}
    regime_loss_arrays: list[np.ndarray] = []
    canary_bundle = None
    canary_outputs: list[tuple[np.ndarray, np.ndarray]] = []
    canary_groups: np.ndarray | None = None

    try:
        # Step A: Dedicated edge-case linkage check (0 ID, 1e9 ID, all exact boundaries)
        edge_ledger, edge_canon, edge_exp, edge_wins = hw.generate_admission_bundle(0, 999, edge_stress=True)
        # Cross-verify our generator against intact audit.strata
        strata_check = np.asarray(audit.strata(edge_canon), dtype=np.int64)
        assert np.array_equal(strata_check, edge_exp), "internal generator mismatch with audit.strata"
        edge_got = worker.run_admission(edge_ledger, edge_wins, deadline)
        edge_ok = bool(np.array_equal(edge_got, edge_exp))
        record(
            "clinical_linkage_and_determinism",
            "edge_boundary_linkage",
            edge_ok,
            "" if edge_ok else f"expected={edge_exp.tolist()} got={edge_got.tolist()}",
        )
        if not edge_ok:
            raise RuntimeError("edge_boundary_linkage failed; aborting transport sync")
        # Drain the 24 windows for edge_stress admission so persistent transport stays in sync
        for eid in edge_got.ravel():
            samples, _ = edge_wins[int(eid)]
            x_e, p_e = worker.run_window(samples, deadline)
            verr = validate_trace_and_peaks(x_e, p_e, audit.Archive)
            if verr is not None:
                validity_failures += 1
                if not first_validity_err:
                    first_validity_err = f"edge_stress eid={int(eid)}: {verr}"
                raise RuntimeError(first_validity_err)

        # Step B: 10 regimes x 9 admissions
        for r_idx, r_name in enumerate(hw.REGIME_NAMES):
            adm_means = []
            reg_valid_ok = True
            reg_valid_detail = ""
            for a_idx in range(N_ADMISSIONS_PER_REGIME):
                ledger_df, canon_df, exp_groups, windows = hw.generate_admission_bundle(r_idx, a_idx)
                # Cross-check with audit.strata on first admission of each regime
                if a_idx == 0:
                    assert np.array_equal(np.asarray(audit.strata(canon_df), dtype=np.int64), exp_groups)
                got_groups = worker.run_admission(ledger_df, windows, deadline)
                if not np.array_equal(got_groups, exp_groups):
                    linkage_failures += 1
                    if not first_linkage_err:
                        first_linkage_err = f"{r_name} adm={a_idx}: expected={exp_groups.tolist()} got={got_groups.tolist()}"
                    raise RuntimeError(first_linkage_err)

                sub_records = {}
                ref_records = {}
                per_rec_basic: dict[int, tuple[float, float, float, float]] = {}

                if r_idx == 0 and a_idx == 0:
                    canary_bundle = (ledger_df, exp_groups, windows)
                    canary_groups = got_groups.copy()

                for eid in got_groups.ravel():
                    eid_int = int(eid)
                    samples, y_clean = windows[eid_int]
                    x_sub, p_sub = worker.run_window(samples, deadline)
                    if r_idx == 0 and a_idx == 0:
                        canary_outputs.append((x_sub.copy(), p_sub.copy()))

                    verr = validate_trace_and_peaks(x_sub, p_sub, audit.Archive)
                    if verr is not None:
                        validity_failures += 1
                        reg_valid_ok = False
                        if not reg_valid_detail:
                            reg_valid_detail = f"adm={a_idx} eid={eid_int}: {verr}"
                        if not first_validity_err:
                            first_validity_err = f"{r_name} adm={a_idx} eid={eid_int}: {verr}"
                        raise RuntimeError(first_validity_err)

                    p_ref = hw.reference_peaks(y_clean)
                    sub_records[eid_int] = (x_sub, p_sub)
                    ref_records[eid_int] = (y_clean, p_ref)

                    # Trace & Slope
                    seg_sub = x_sub[hw.I_SLICE]
                    seg_ref = y_clean[hw.I_SLICE]
                    Z = (seg_sub - seg_sub.mean()) / seg_sub.std(ddof=0)
                    Zp = (seg_ref - seg_ref.mean()) / seg_ref.std(ddof=0)
                    tr = float(np.sqrt(np.mean((Z - Zp) ** 2)))
                    sl = float(np.sqrt(np.mean(np.diff(Z - Zp) ** 2)) / np.sqrt(np.mean(np.diff(Zp) ** 2)))
                    tm = timing_loss(p_sub, p_ref)
                    per_rec_basic[eid_int] = (tr, sl, tm, 0.0)

                # Use intact audit.Archive for Contour (M) and Overlay (medoid + middle_beat)
                arch_sub = audit.Archive(sub_records)
                arch_ref = audit.Archive(ref_records)

                rec_losses_24 = []
                for g_idx in range(4):
                    g_eids = [int(e) for e in got_groups[g_idx]]
                    c_eid, n_usable = arch_sub.medoid_window(g_eids)
                    if c_eid is None or n_usable != 6:
                        raise RuntimeError(f"{r_name} adm={a_idx} g={g_idx}: medoid_window returned ({c_eid}, {n_usable})")
                    _, beat_c, H_c = arch_sub.middle_beat(c_eid)
                    B_c = resample(beat_c, audit.BEAT_RESAMPLE)

                    for eid_int in g_eids:
                        M_sub = arch_sub.window_median_beat(eid_int)
                        M_ref = arch_ref.window_median_beat(eid_int)
                        ct = float(np.sqrt(np.mean((M_sub - M_ref) ** 2)))
                        _, beat_ref, H_ref = arch_ref.middle_beat(eid_int)
                        B_ref = resample(beat_ref, audit.BEAT_RESAMPLE)
                        ov = float(np.sqrt(np.mean((B_c - B_ref) ** 2)) + abs(H_c / H_ref - 1.0))
                        tr, sl, tm, _ = per_rec_basic[eid_int]
                        rec_losses_24.append([tr, sl, tm, ct, ov])

                adm_means.append(np.mean(rec_losses_24, axis=0))

            reg_arr = np.mean(adm_means, axis=0)
            regime_loss_arrays.append(reg_arr)
            rmap = {
                "trace": float(reg_arr[0]),
                "slope": float(reg_arr[1]),
                "timing": float(reg_arr[2]),
                "contour": float(reg_arr[3]),
                "overlay": float(reg_arr[4]),
            }
            regime_means[r_name] = rmap
            record(r_name, "validity_invariants", reg_valid_ok, reg_valid_detail)
            for metric_key, limit_val in REGIME_LIMITS.items():
                val = rmap[metric_key]
                record(
                    r_name,
                    f"{metric_key}_sla",
                    val <= limit_val,
                    f"{val:.6f} <= {limit_val}",
                    value=val,
                    limit=limit_val,
                )
    except Exception as exc:
        worker_error = f"{type(exc).__name__}: {exc}"
    finally:
        stderr_tail = worker.close()

    peak_rss = worker.peak_rss_mib
    record(
        "integrity_and_contract",
        "worker_execution_clean",
        worker_error is None,
        (worker_error or "") + (f" | stderr: {stderr_tail}" if (worker_error and stderr_tail) else ""),
    )
    record(
        "integrity_and_contract",
        "memory_budget_3gib",
        peak_rss <= MAX_RSS_MIB,
        f"peak_rss_mib={peak_rss:.1f} <= {MAX_RSS_MIB:.1f}",
        value=peak_rss,
        limit=MAX_RSS_MIB,
    )
    record(
        "clinical_linkage_and_determinism",
        "all_90_admissions_linkage",
        linkage_failures == 0 and worker_error is None,
        first_linkage_err or ("incomplete evaluation" if worker_error else "all 90 admissions exact match"),
    )

    # Step C: Determinism replay in a fresh second worker process
    if worker_error is None and canary_bundle is not None and canary_groups is not None:
        w2 = WorkerSession()
        det_ok = True
        det_detail = "exact bit-identical replay"
        try:
            dl2 = time.monotonic() + 120.0
            c_ledger, c_exp, c_wins = canary_bundle
            g2 = w2.run_admission(c_ledger, c_wins, dl2)
            if not np.array_equal(g2, canary_groups):
                det_ok = False
                det_detail = "non-deterministic link() groups"
            else:
                for idx_w, eid in enumerate(g2.ravel()):
                    samples, _ = c_wins[int(eid)]
                    x2, p2 = w2.run_window(samples, dl2)
                    x1, p1 = canary_outputs[idx_w]
                    if not (np.array_equal(x1, x2) and np.array_equal(p1, p2)):
                        det_ok = False
                        det_detail = f"non-deterministic window output at idx={idx_w} eid={int(eid)}"
                        break
        except Exception as exc:
            det_ok = False
            det_detail = f"determinism replay error: {type(exc).__name__}: {exc}"
        finally:
            w2.close()
        record("clinical_linkage_and_determinism", "deterministic_replay", det_ok, det_detail)
    else:
        record("clinical_linkage_and_determinism", "deterministic_replay", False, "skipped due to primary run failure")

    # Step D: Pooled SLAs
    pooled_map: dict[str, float] = {}
    if len(regime_loss_arrays) == N_REGIMES and worker_error is None:
        pooled_arr = np.mean(regime_loss_arrays, axis=0)
        pooled_map = {
            "trace": float(pooled_arr[0]),
            "slope": float(pooled_arr[1]),
            "timing": float(pooled_arr[2]),
            "contour": float(pooled_arr[3]),
            "overlay": float(pooled_arr[4]),
        }
        for metric_key, limit_val in POOLED_LIMITS.items():
            val = pooled_map[metric_key]
            record(
                "pooled_sla",
                f"pooled_{metric_key}_sla",
                val <= limit_val,
                f"{val:.6f} <= {limit_val}",
                value=val,
                limit=limit_val,
            )
    else:
        for metric_key, limit_val in POOLED_LIMITS.items():
            record("pooled_sla", f"pooled_{metric_key}_sla", False, "incomplete evaluation", limit=limit_val)

    metrics = {
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "peak_rss_mib": round(peak_rss, 2),
        "pooled": pooled_map,
        "regimes": regime_means,
    }
    return _finalize(cases, families, metrics, t_start)


def _finalize(cases: list[dict], families: dict, metrics: dict, t_start: float) -> int:
    total = len(cases)
    n_pass = sum(1 for c in cases if c["status"] == "pass")
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
    result = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "families": families,
        "metrics": metrics,
        "cases": cases,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
    print(f"VERIFIER SUMMARY: pass={n_pass}/{total} fail={n_fail} reward={reward} elapsed={result['elapsed_sec']}s")
    if metrics.get("pooled"):
        p = metrics["pooled"]
        print(
            f"POOLED: trace={p['trace']:.5f} slope={p['slope']:.5f} "
            f"timing={p['timing']:.5f} contour={p['contour']:.6f} overlay={p['overlay']:.5f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
