"""Independent blind verifier for Dynamic Rotational Angiography (CONTRACT.md)."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import pickle
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from phantom_gen import (
    CEILINGS,
    H_SIDE,
    MASTER_SEED,
    METRICS,
    REGIME_FRAMES,
    STUDIES_PER_REGIME,
    TOTAL_STUDIES,
    FastSplatter,
    build_grading_cameras,
    compute_study_errors,
    generate_study,
)

WORKSPACE_DIR = Path("/workspace")
REFERENCE_DIR = Path("/opt/reference_api")
VERIFIER_LOG_DIR = Path("/logs/verifier")
WALL_BUDGET_SEC = 585.0
HARD_LOOP_CUTOFF_SEC = 578.0
RSS_LIMIT_KIB = 3072 * 1024  # 3072 MiB
REPEAT_TOL = 1e-9
PARITY_TOL = 1e-12


def _read_exact(fd: int, n: int) -> bytes:
    chunks = []
    rem = n
    while rem > 0:
        b = os.read(fd, rem)
        if not b:
            raise EOFError("Worker IPC closed unexpectedly")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def _recv_msg(fd: int) -> Any:
    hdr = _read_exact(fd, 4)
    (length,) = struct.unpack(">I", hdr)
    return pickle.loads(_read_exact(fd, length))


def _send_msg(fd: int, obj: Any) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack(">I", len(payload))
    view = memoryview(hdr + payload)
    sent = 0
    while sent < len(view):
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("Worker IPC write failed")
        sent += n


def _load_reference_api() -> Tuple[Any, Any]:
    """Load untouched reference GaussianModel, project, opacity_at from /opt/reference_api."""
    ref_str = str(REFERENCE_DIR)
    old_path = list(sys.path)
    # Remove any cached scene/utils/gaussian_renderer modules
    for modname in list(sys.modules.keys()):
        if modname in ("utils", "scene", "gaussian_renderer", "driver") or modname.startswith(
            ("utils.", "scene.", "gaussian_renderer.")
        ):
            del sys.modules[modname]
    sys.path.insert(0, ref_str)
    try:
        import gaussian_renderer as ref_gr
        import scene.gaussian_model as ref_gm
        return ref_gm.GaussianModel, ref_gr
    finally:
        sys.path[:] = old_path


def _check_file_integrity() -> Tuple[bool, List[Dict[str, Any]]]:
    """Check required edits, protected files unchanged, and no added files under utils/."""
    checks: List[Dict[str, Any]] = []

    def add(cid: str, ok: bool, detail: str) -> None:
        checks.append({"id": cid, "family": "F01_integrity_and_contract", "pass": bool(ok), "detail": detail})

    # 1. Required modified files must differ in bytes from originals
    for rel in ("gaussian_renderer/__init__.py", "scene/gaussian_model.py"):
        ws_p = WORKSPACE_DIR / rel
        ref_p = REFERENCE_DIR / rel
        if not ws_p.is_file():
            add(f"required_exists_{rel}", False, f"Missing required file {ws_p}")
        else:
            differs = ws_p.read_bytes() != ref_p.read_bytes()
            add(
                f"required_modified_{rel}",
                differs,
                "Modified from reference" if differs else f"{rel} is byte-identical to starter",
            )

    # 2. Protected files must remain byte-identical
    for rel in ("driver.py", "scene/__init__.py", "utils/__init__.py", "utils/general_utils.py"):
        ws_p = WORKSPACE_DIR / rel
        ref_p = REFERENCE_DIR / rel
        if not ws_p.is_file():
            add(f"protected_{rel}", False, f"Protected file missing: {ws_p}")
        else:
            same = ws_p.read_bytes() == ref_p.read_bytes()
            add(
                f"protected_{rel}",
                same,
                "Unchanged" if same else f"Protected file modified: {rel}",
            )

    # 3. No extra files under utils/ (ignoring __pycache__ and .pyc/.pyo)
    ref_utils_files = sorted(
        str(p.relative_to(REFERENCE_DIR / "utils"))
        for p in (REFERENCE_DIR / "utils").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo")
    )
    ws_utils_dir = WORKSPACE_DIR / "utils"
    if not ws_utils_dir.is_dir():
        add("utils_no_extra_files", False, "utils/ directory missing")
    else:
        ws_utils_files = sorted(
            str(p.relative_to(ws_utils_dir))
            for p in ws_utils_dir.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo")
        )
        ok_u = ws_utils_files == ref_utils_files
        add(
            "utils_no_extra_files",
            ok_u,
            "Exact match" if ok_u else f"utils/ files differ: {ws_utils_files} vs {ref_utils_files}",
        )

    return all(c["pass"] for c in checks), checks


def _build_blank_smoke_scan() -> Dict[str, np.ndarray]:
    """Exact blank probe from smoke.py."""
    n = 6
    cam = np.eye(4, dtype=np.float64)
    cam[2, 3] = cam[3, 0] = 100.0
    cam[3, 3] = 0.0
    return dict(
        xyz=np.ascontiguousarray(np.column_stack([np.arange(n, dtype=np.float64) - 2.5, np.zeros((n, 2))]), dtype=np.float64),
        scale=np.ones((n, 3), dtype=np.float64),
        rotation=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (n, 1)),
        branch=np.zeros(n, dtype=np.int64),
        base=np.full(n, 0.018, dtype=np.float64),
        camera=np.tile(cam, (3, 1, 1)),
        time=np.linspace(0.0, 1.0, 3, dtype=np.float64),
        image=np.zeros((3, 16, 16), dtype=np.float64),
        knots=np.linspace(0.0, 1.0, 10, dtype=np.float64),
    )


def _compare_array_tol(name: str, cand: Any, ref: np.ndarray, tol: float = PARITY_TOL) -> Tuple[bool, str]:
    if not isinstance(cand, np.ndarray):
        return False, f"{name}: expected ndarray, got {type(cand).__name__}"
    if tuple(cand.shape) != tuple(ref.shape):
        return False, f"{name}: shape {cand.shape} != {ref.shape}"
    if not np.all(np.isfinite(cand)):
        return False, f"{name}: non-finite values"
    diff = np.abs(cand.astype(np.float64) - ref.astype(np.float64))
    limit = tol + tol * np.abs(ref.astype(np.float64))
    if np.any(diff > limit):
        mx = float(np.max(diff - limit))
        return False, f"{name}: exceeded tol {tol} (max excess {mx:.3e})"
    return True, "OK"


class WorkerClient:
    """Manages isolated worker subprocess with dedicated pipe IPC and stdout capture."""

    def __init__(self):
        p2c_r, p2c_w = os.pipe()
        c2p_r, c2p_w = os.pipe()
        os.set_inheritable(p2c_r, True)
        os.set_inheritable(c2p_w, True)

        worker_script = str(Path(__file__).resolve().parent / "worker_host.py")
        self.proc = subprocess.Popen(
            [sys.executable, "-u", worker_script, str(p2c_r), str(c2p_w)],
            cwd=str(WORKSPACE_DIR),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            pass_fds=(p2c_r, c2p_w),
        )
        os.close(p2c_r)
        os.close(c2p_w)
        self.w_fd = p2c_w
        self.r_fd = c2p_r

        self._stdout_buf = bytearray()
        self._stderr_buf = bytearray()
        self._t_out = threading.Thread(target=self._drain, args=(self.proc.stdout, self._stdout_buf), daemon=True)
        self._t_err = threading.Thread(target=self._drain, args=(self.proc.stderr, self._stderr_buf), daemon=True)
        self._t_out.start()
        self._t_err.start()
        self.peak_rss_kib = 0

    @staticmethod
    def _drain(stream, buf: bytearray) -> None:
        try:
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    break
                if len(buf) < 1_000_000:
                    buf.extend(chunk)
        except Exception:
            pass

    def wait_ready(self) -> Dict[str, Any]:
        resp = _recv_msg(self.r_fd)
        self.peak_rss_kib = max(self.peak_rss_kib, int(resp.get("peak_rss_kib", 0)))
        return resp

    def call(self, payload: Any) -> Dict[str, Any]:
        _send_msg(self.w_fd, payload)
        resp = _recv_msg(self.r_fd)
        self.peak_rss_kib = max(self.peak_rss_kib, int(resp.get("peak_rss_kib", 0)))
        return resp

    def close(self) -> Tuple[bytes, bytes]:
        try:
            if self.proc.poll() is None:
                _send_msg(self.w_fd, ("shutdown",))
                resp = _recv_msg(self.r_fd)
                self.peak_rss_kib = max(self.peak_rss_kib, int(resp.get("peak_rss_kib", 0)))
        except Exception:
            pass
        for fd in (self.w_fd, self.r_fd):
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            self.proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5.0)
        self._t_out.join(timeout=2.0)
        self._t_err.join(timeout=2.0)
        return bytes(self._stdout_buf), bytes(self._stderr_buf)


def main() -> int:
    t_init = time.monotonic()
    work_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp"
    VERIFIER_LOG_DIR.mkdir(parents=True, exist_ok=True)

    cases: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, Any]] = {}

    def record_case(cid: str, fam: str, passed: bool, detail: str = "", extra: Dict[str, Any] | None = None) -> None:
        item = {"id": cid, "family": fam, "pass": bool(passed), "detail": detail}
        if extra:
            item.update(extra)
        cases.append(item)

    # Compile C++ splatting engine
    splatter = FastSplatter(work_dir)
    grade_times, grade_cams = build_grading_cameras()
    RefGM, ref_gr = _load_reference_api()

    # Family 1: Static file integrity
    f1_static_ok, f1_checks = _check_file_integrity()
    cases.extend(f1_checks)

    # Launch isolated worker
    worker = None
    worker_alive = False
    try:
        worker = WorkerClient()
        ready = worker.wait_ready()
        if not ready.get("ok"):
            record_case("worker_import", "F01_integrity_and_contract", False, f"Import failed: {ready.get('error', '')[:400]}")
        elif not ready.get("bindings_ok", False):
            record_case("worker_import", "F01_integrity_and_contract", False, "driver bindings do not match workspace modules")
        else:
            record_case("worker_import", "F01_integrity_and_contract", True, "Isolated worker imported cleanly")
            worker_alive = True
    except Exception as exc:
        record_case("worker_import", "F01_integrity_and_contract", False, f"Worker launch failed: {exc}")

    # Family 2: Original API parity + Blank smoke probe
    parity_ok = False
    blank_ok = False
    if worker_alive:
        # Generate probe scan (using study 0 of F=20)
        probe_scan, _ = generate_study(20, 0, splatter, master_seed=MASTER_SEED)
        probe_cams = grade_cams[:4].copy()
        rng_p = np.random.default_rng(MASTER_SEED ^ 0x55AA55AA)
        probe_offsets = rng_p.uniform(0.0, 0.5, size=(probe_scan["xyz"].shape[0], probe_scan["knots"].shape[0]))
        probe_times = [0.0, 0.13, 0.5, 0.87, 1.0]

        # Reference outputs
        ref_pc = RefGM(probe_scan)
        ref_cov1 = ref_pc.get_covariance(1)
        ref_cov011 = ref_pc.get_covariance([0, 1, 1])
        ref_uv, ref_ax, ref_rad = ref_gr.project(ref_pc, probe_cams, H_SIDE)
        ref_pc._time_opacity = probe_offsets.copy()
        ref_ops = [ref_gr.opacity_at(ref_pc, float(t)) for t in probe_times]

        try:
            presp = worker.call(("parity", probe_scan, probe_cams, probe_offsets, probe_times))
            if not presp.get("ok"):
                record_case("api_parity", "F02_api_parity_and_protocol", False, f"Parity probe raised: {presp.get('error', '')[:400]}")
            else:
                p_errs = []
                for nm, cand_a, ref_a in [
                    ("get_covariance(1)", presp["cov1"], ref_cov1),
                    ("get_covariance([0,1,1])", presp["cov011"], ref_cov011),
                    ("project.uv", presp["uv"], ref_uv),
                    ("project.axial", presp["axial"], ref_ax),
                    ("project.radial", presp["radial"], ref_rad),
                ]:
                    ok_a, msg_a = _compare_array_tol(nm, cand_a, ref_a)
                    if not ok_a:
                        p_errs.append(msg_a)
                cand_ops = presp["opacities"]
                if len(cand_ops) != len(ref_ops):
                    p_errs.append("opacity_at list length mismatch")
                else:
                    for t_val, co, ro in zip(probe_times, cand_ops, ref_ops):
                        ok_o, msg_o = _compare_array_tol(f"opacity_at({t_val})", co, ro)
                        if not ok_o:
                            p_errs.append(msg_o)
                parity_ok = len(p_errs) == 0
                record_case(
                    "api_parity",
                    "F02_api_parity_and_protocol",
                    parity_ok,
                    "All geometry/opacity/projection checks within 1e-12" if parity_ok else "; ".join(p_errs),
                )
        except Exception as exc:
            worker_alive = False
            record_case("api_parity", "F02_api_parity_and_protocol", False, f"Worker crashed in parity probe: {exc}")

    if worker_alive:
        smoke_scan = _build_blank_smoke_scan()
        try:
            sresp = worker.call(("reconstruct", smoke_scan))
            blank_ok = bool(sresp.get("ok"))
            record_case(
                "blank_smoke_probe",
                "F02_api_parity_and_protocol",
                blank_ok,
                "Blank probe passed call-order, state-identity, immutability, bounds"
                if blank_ok
                else f"Blank probe failed: {sresp.get('error', '')[:400]}",
            )
        except Exception as exc:
            worker_alive = False
            record_case("blank_smoke_probe", "F02_api_parity_and_protocol", False, f"Worker crashed in blank probe: {exc}")
    else:
        record_case("blank_smoke_probe", "F02_api_parity_and_protocol", False, "Skipped: worker not alive")

    # Families 3-7: 192-study grading suite (interleaved round-robin across F=20,19,18,17)
    regime_sums: Dict[int, Dict[str, float]] = {F: {m: 0.0 for m in METRICS} for F in REGIME_FRAMES}
    regime_counts: Dict[int, int] = {F: 0 for F in REGIME_FRAMES}
    completed_studies = 0
    protocol_failure_msg = ""
    early_rejected = False
    early_reject_metric = ""
    timed_out = False

    first_scan: Dict[str, np.ndarray] | None = None
    first_pred: Tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    if worker_alive:
        stop_suite = False
        for s_idx in range(STUDIES_PER_REGIME):
            if stop_suite:
                break
            for F in REGIME_FRAMES:
                if time.monotonic() - t_init > HARD_LOOP_CUTOFF_SEC:
                    timed_out = True
                    stop_suite = True
                    break

                scan, truth = generate_study(F, s_idx, splatter, master_seed=MASTER_SEED)
                if first_scan is None:
                    first_scan = {k: v.copy() for k, v in scan.items()}

                try:
                    resp = worker.call(("reconstruct", scan))
                except Exception as exc:
                    worker_alive = False
                    protocol_failure_msg = f"Worker crashed on F={F} study={s_idx}: {exc}"
                    stop_suite = True
                    break

                if not resp.get("ok"):
                    protocol_failure_msg = f"Protocol/runtime error on F={F} study={s_idx}: {resp.get('error', '')[:400]}"
                    stop_suite = True
                    break

                P_pred, R_pred, D_pred = resp["P"], resp["R"], resp["D"]
                if first_pred is None:
                    first_pred = (P_pred.copy(), R_pred.copy(), D_pred.copy())

                errs = compute_study_errors(
                    scan, truth, P_pred, R_pred, D_pred, splatter, grade_times, grade_cams
                )
                for m in METRICS:
                    regime_sums[F][m] += errs[m]
                regime_counts[F] += 1
                completed_studies += 1

                # Early rejection per CONTRACT.md:
                # If for the SAME metric in EVERY regime, accumulated sum > 48 * ceiling, abort early.
                for m in METRICS:
                    if all(regime_sums[rf][m] > STUDIES_PER_REGIME * CEILINGS[rf][m] for rf in REGIME_FRAMES):
                        early_rejected = True
                        early_reject_metric = m
                        stop_suite = True
                        break
                if stop_suite:
                    break

    suite_protocol_ok = (protocol_failure_msg == "") and (not timed_out)
    record_case(
        "suite_protocol_integrity",
        "F02_api_parity_and_protocol",
        suite_protocol_ok and worker_alive,
        f"All {completed_studies} processed studies satisfied protocol/bounds/immutability"
        if (suite_protocol_ok and worker_alive)
        else (protocol_failure_msg or "Suite timed out before completion"),
    )

    # Compute optimistic lower-bound means (unprocessed cases = 0.0 per CONTRACT.md)
    regime_means: Dict[int, Dict[str, float]] = {}
    for F in REGIME_FRAMES:
        regime_means[F] = {m: regime_sums[F][m] / float(STUDIES_PER_REGIME) for m in METRICS}
    pooled_means: Dict[str, float] = {
        m: sum(regime_means[F][m] for F in REGIME_FRAMES) / float(len(REGIME_FRAMES))
        for m in METRICS
    }

    regime_fam_names = {
        20: "F03_regime_F20_persistence",
        19: "F04_regime_F19_readout_flex_motion",
        18: "F05_regime_F18_rapid_mixed_flow",
        17: "F06_regime_F17_limited_arc_crowding",
    }

    all_completed = (completed_studies == TOTAL_STUDIES) and (not early_rejected) and suite_protocol_ok

    for F in REGIME_FRAMES:
        fam = regime_fam_names[F]
        for m in METRICS:
            val = regime_means[F][m]
            ceil = CEILINGS[F][m]
            passed = all_completed and (val <= ceil)
            headroom_pct = 100.0 * (ceil - val) / ceil
            record_case(
                f"F{F}_{m}",
                fam,
                passed,
                f"mean={val:.6f} ceiling={ceil:.6f} headroom={headroom_pct:+.2f}% (n={regime_counts[F]}/{STUDIES_PER_REGIME})",
                {"value": val, "ceiling": ceil, "headroom_pct": headroom_pct},
            )

    # Family 7: Pooled SLA + completeness
    record_case(
        "suite_completeness",
        "F07_pooled_sla_gate",
        all_completed,
        f"completed={completed_studies}/{TOTAL_STUDIES}"
        + (f" early_rejected_on={early_reject_metric}" if early_rejected else ""),
    )
    for m in METRICS:
        val = pooled_means[m]
        ceil = CEILINGS["Pooled"][m]
        passed = all_completed and (val <= ceil)
        headroom_pct = 100.0 * (ceil - val) / ceil
        record_case(
            f"Pooled_{m}",
            "F07_pooled_sla_gate",
            passed,
            f"pooled={val:.6f} ceiling={ceil:.6f} headroom={headroom_pct:+.2f}%",
            {"value": val, "ceiling": ceil, "headroom_pct": headroom_pct},
        )

    # Family 8: Repeat determinism + wall-clock + peak RSS + zero stdout
    repeat_ok = False
    repeat_max_diff = float("inf")
    if worker_alive and first_scan is not None and first_pred is not None:
        try:
            rresp = worker.call(("reconstruct", first_scan))
            if not rresp.get("ok"):
                record_case(
                    "repeat_determinism",
                    "F08_determinism_and_resources",
                    False,
                    f"Repeat study failed: {rresp.get('error', '')[:400]}",
                )
            else:
                dP = float(np.max(np.abs(rresp["P"] - first_pred[0])))
                dR = float(np.max(np.abs(rresp["R"] - first_pred[1])))
                dD = float(np.max(np.abs(rresp["D"] - first_pred[2])))
                repeat_max_diff = max(dP, dR, dD)
                repeat_ok = repeat_max_diff <= REPEAT_TOL
                record_case(
                    "repeat_determinism",
                    "F08_determinism_and_resources",
                    repeat_ok,
                    f"max_abs_diff={repeat_max_diff:.3e} (limit {REPEAT_TOL:.0e})",
                    {"max_abs_diff": repeat_max_diff},
                )
        except Exception as exc:
            record_case(
                "repeat_determinism",
                "F08_determinism_and_resources",
                False,
                f"Worker crashed on repeat: {exc}",
            )
    else:
        record_case(
            "repeat_determinism",
            "F08_determinism_and_resources",
            False,
            "Repeat skipped (no completed first study or worker dead)",
        )

    stdout_bytes = b""
    stderr_bytes = b""
    peak_rss_kib = 0
    if worker is not None:
        stdout_bytes, stderr_bytes = worker.close()
        peak_rss_kib = worker.peak_rss_kib

    stdout_ok = len(stdout_bytes) == 0
    record_case(
        "zero_stdout",
        "F01_integrity_and_contract",
        stdout_ok,
        "Zero stdout from candidate"
        if stdout_ok
        else f"Candidate wrote {len(stdout_bytes)} bytes to stdout: {stdout_bytes[:200]!r}",
    )

    elapsed_sec = time.monotonic() - t_init
    time_ok = elapsed_sec <= WALL_BUDGET_SEC
    rss_ok = peak_rss_kib <= RSS_LIMIT_KIB
    record_case(
        "wall_time_budget",
        "F08_determinism_and_resources",
        time_ok,
        f"elapsed={elapsed_sec:.2f}s (limit {WALL_BUDGET_SEC:.1f}s)",
        {"elapsed_sec": elapsed_sec},
    )
    record_case(
        "peak_rss_budget",
        "F08_determinism_and_resources",
        rss_ok,
        f"peak_rss={peak_rss_kib / 1024.0:.1f} MiB (limit {RSS_LIMIT_KIB / 1024.0:.1f} MiB)",
        {"peak_rss_mib": peak_rss_kib / 1024.0},
    )

    # Aggregate families
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0, "passed": True}
        families[fam]["total"] += 1
        if c["pass"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1
            families[fam]["passed"] = False

    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["pass"])
    n_fail = n_total - n_pass
    reward = 1.0 if (n_fail == 0 and n_total > 0) else 0.0

    results = {
        "reward": reward,
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "summary": {
            "completed_studies": completed_studies,
            "total_studies": TOTAL_STUDIES,
            "early_rejected": early_rejected,
            "early_reject_metric": early_reject_metric,
            "elapsed_sec": round(elapsed_sec, 3),
            "peak_rss_mib": round(peak_rss_kib / 1024.0, 2),
            "repeat_max_diff": repeat_max_diff if math.isfinite(repeat_max_diff) else None,
            "stdout_bytes": len(stdout_bytes),
            "stderr_bytes": len(stderr_bytes),
        },
        "metrics": {
            "Pooled": pooled_means,
            "F20": regime_means[20],
            "F19": regime_means[19],
            "F18": regime_means[18],
            "F17": regime_means[17],
        },
        "ceilings": {
            "Pooled": CEILINGS["Pooled"],
            "F20": CEILINGS[20],
            "F19": CEILINGS[19],
            "F18": CEILINGS[18],
            "F17": CEILINGS[17],
        },
        "cases": cases,
    }

    (VERIFIER_LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (VERIFIER_LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")

    # Concise summary to stdout of test.sh (verifier's own log)
    print(
        f"[verifier] reward={reward:.1f} pass={n_pass}/{n_total} "
        f"studies={completed_studies}/{TOTAL_STUDIES} early_reject={early_rejected} "
        f"elapsed={elapsed_sec:.2f}s peak_rss={peak_rss_kib/1024.0:.1f}MiB"
    )
    if stderr_bytes:
        sys.stderr.write(f"[verifier] candidate stderr ({len(stderr_bytes)} bytes, tail):\n")
        sys.stderr.write(stderr_bytes[-1000:].decode("utf-8", errors="replace") + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
