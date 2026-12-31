"""Blind independent hidden verifier for the dual-receive sector scanner task.

Enforces every interface, physical, causal, anti-bypass, memory, and
quantitative SLA requirement strictly from CONTRACT.md.
"""

import hashlib
import importlib
import json
import os
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Ensure /tests and /workspace are importable cleanly
TESTS_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path(os.environ.get("VERIFIER_WORKSPACE", "/workspace")).resolve()
LOG_DIR = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier")).resolve()

sys.path.insert(0, str(TESTS_DIR))
sys.path.insert(0, str(WORKSPACE_DIR))

from synth_cines import H, W, N_FRAMES, REGIMES, CineStream, make_edge_case_cines

# Expected SHA-256 of immutable workspace files (from PUBLIC-HANDOFF.md)
IMMUTABLE_FILES_SHA256 = {
    "agent.py": "4d8b9ff5b9296c8acc66ba69759ca4345e9df0a2692b2ab73f2360e14ecd242d",
    "buffer.py": "660a88bc37f51cc88f38b8affa0658e580f2b7769e8a2b276adfc13eac0ff827",
    "entropy.py": "aeceb5f636c9eb0475f68e46393bd224469501a838be3db20f7acead5f8b1239",
    "CONTRACT.md": "a219c2b657f5bb0cf36166efa4ca5bf2464ab85112abca229854ba68db8c2df6",
    "smoke.py": "cf5344b0c130ee3c354c0a2fa5767a9227796c6a5643ae543e657b849ebd6f35",
}

POOLED_CEILINGS = {
    "image": 0.0284,
    "fast_recovery": 0.0275,
    "motion": 0.0249,
    "reference_regret": 0.1870,
    "refresh": 0.8900,
    "interval": 0.0950,
}

REGIME_CEILINGS = {
    "image": 0.0298,
    "fast_recovery": 0.0285,
    "motion": 0.0258,
    "reference_regret": 0.1930,
    "refresh": 0.9120,
    "interval": 0.0995,
}

EXPECTED_INIT_BATCH = np.array([4, 12, 20, 28, 36, 44, 52, 60, 68, 76, 84, 92], dtype=np.int64)
MAX_RSS_MIB = 3072.0
MAX_RUNTIME_SEC = 580.0
CINES_PER_REGIME = 10
BASE_SEED_OFFSET = 20260312


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_peak_rss_mib() -> float:
    # ru_maxrss on Linux is in KiB
    ru_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    vmhwm_mib = ru_mib
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    vmhwm_mib = float(parts[1]) / 1024.0
                    break
    except OSError:
        pass
    return max(ru_mib, vmhwm_mib)


def compute_optimal_4line_coverage(w: np.ndarray) -> float:
    """Exact DP for M = max_{|S|=4} U(S) with coverage radius 3 (inclusive)."""
    n = w.shape[0]
    ps = np.empty(n + 1, dtype=np.float64)
    ps[0] = 0.0
    np.cumsum(w, out=ps[1:])

    idx = np.arange(n)
    lo1 = np.maximum(0, idx - 3)
    hi1 = np.minimum(n - 1, idx + 3)
    dp = ps[hi1 + 1] - ps[lo1]

    for k in range(2, 5):
        new_dp = np.full(n, -np.inf, dtype=np.float64)
        for s in range(k - 1, n):
            p = np.arange(k - 2, s)
            lo = np.maximum(np.maximum(0, p + 4), s - 3)
            hi = min(n - 1, s + 3)
            valid = lo <= hi
            gain = np.where(valid, ps[hi + 1] - ps[np.minimum(lo, n)], 0.0)
            new_dp[s] = float(np.max(dp[k - 2 : s] + gain))
        dp = new_dp

    return float(np.max(dp))


def compute_set_coverage(w: np.ndarray, lines: np.ndarray) -> float:
    covered = np.zeros(w.shape[0], dtype=bool)
    for col in lines:
        lo = max(0, int(col) - 3)
        hi = min(w.shape[0] - 1, int(col) + 3)
        covered[lo : hi + 1] = True
    return float(np.sum(w[covered]))


def frame_regret_value(x_t: np.ndarray, x_prev: np.ndarray, h_lines: np.ndarray) -> float:
    d = np.empty_like(x_t)
    d[:, 1:-1] = 0.5 * (x_t[:, 2:] - x_t[:, :-2])
    d[:, 0] = x_t[:, 1] - x_t[:, 0]
    d[:, -1] = x_t[:, -1] - x_t[:, -2]
    dt = x_t - x_prev
    w = np.sum(d * d + 0.35 * dt * dt, axis=0)
    m_opt = compute_optimal_4line_coverage(w)
    if m_opt <= 0.0:
        return 0.0
    u_h = compute_set_coverage(w, h_lines)
    return max(0.0, 1.0 - u_h / m_opt)


class MetricAccumulator:
    def __init__(self) -> None:
        self.img_sq_sum = 0.0
        self.img_count = 0
        self.fast_sq_sum = 0.0
        self.fast_count = 0
        self.mot_sq_sum = 0.0
        self.mot_count = 0
        self.regret_sum = 0.0
        self.regret_count = 0
        self.refresh_sum = 0.0
        self.refresh_count = 0
        self.interval_sum = 0.0
        self.interval_count = 0

    def add_accumulator(self, other: "MetricAccumulator") -> None:
        self.img_sq_sum += other.img_sq_sum
        self.img_count += other.img_count
        self.fast_sq_sum += other.fast_sq_sum
        self.fast_count += other.fast_count
        self.mot_sq_sum += other.mot_sq_sum
        self.mot_count += other.mot_count
        self.regret_sum += other.regret_sum
        self.regret_count += other.regret_count
        self.refresh_sum += other.refresh_sum
        self.refresh_count += other.refresh_count
        self.interval_sum += other.interval_sum
        self.interval_count += other.interval_count

    def finalize(self) -> Dict[str, float]:
        return {
            "image": float(np.sqrt(self.img_sq_sum / max(1, self.img_count))),
            "fast_recovery": float(np.sqrt(self.fast_sq_sum / max(1, self.fast_count))),
            "motion": float(np.sqrt(self.mot_sq_sum / max(1, self.mot_count))),
            "reference_regret": float(np.sqrt(self.regret_sum / max(1, self.regret_count))),
            "refresh": float(self.refresh_sum / max(1, self.refresh_count)),
            "interval": float(self.interval_sum / max(1, self.interval_count)),
        }


def run_cine_with_contract_checks(
    scanner_cls: Any,
    x0: np.ndarray,
    frame_provider: Any,
    record_trace: bool = False,
) -> Tuple[MetricAccumulator, Optional[Dict[str, Any]]]:
    """Run one 18-frame cine through Scanner.step with full contract enforcement."""
    cal_orig = x0.copy()
    scanner = scanner_cls(x0.copy(), 12, seed=0)

    # Verify initial batch matches contract
    if not np.array_equal(scanner.state.selected_lines, EXPECTED_INIT_BATCH):
        raise AssertionError(
            f"Initial batch mismatch: got {scanner.state.selected_lines.tolist()}"
        )

    # Wrap Perception.posterior_sample and Selector.sample to audit every call in-process
    orig_post = scanner.perception.posterior_sample
    orig_sel = scanner.selector.sample
    call_counts = {"posterior": 0, "selector": 0}
    step_ctx: Dict[str, Any] = {
        "t": 0,
        "prev_particles": None,
        "current_H": None,
        "last_particles": None,
        "last_selected": None,
    }

    def checked_posterior(measurements, mask, previous, seed):
        call_counts["posterior"] += 1
        t = step_ctx["t"]
        h_lines = step_ctx["current_H"]

        # Snapshot inputs for read-only verification
        meas_snap = measurements.copy()
        mask_snap = mask.copy()
        prev_snap = None if previous is None else previous.copy()
        ref_snap = scanner.perception.reference_lines.copy()

        # Verify reference_lines is read-only length-4 matching H
        if scanner.perception.reference_lines.flags.writeable:
            raise AssertionError(f"t={t}: reference_lines must be read-only")
        if not np.array_equal(scanner.perception.reference_lines, h_lines):
            raise AssertionError(f"t={t}: reference_lines mismatch")

        out = orig_post(measurements, mask, previous, seed)

        # Verify read-only compliance
        if not np.array_equal(measurements, meas_snap):
            raise AssertionError(f"t={t}: posterior_sample mutated measurements")
        if not np.array_equal(mask, mask_snap):
            raise AssertionError(f"t={t}: posterior_sample mutated mask")
        if prev_snap is not None and not np.array_equal(previous, prev_snap):
            raise AssertionError(f"t={t}: posterior_sample mutated previous")
        if not np.array_equal(scanner.perception.reference_lines, ref_snap):
            raise AssertionError(f"t={t}: posterior_sample mutated reference_lines")

        # Validate return value contract
        if not isinstance(out, np.ndarray):
            raise AssertionError(f"t={t}: posterior_sample must return np.ndarray, got {type(out)}")
        if out.dtype != np.float64:
            raise AssertionError(f"t={t}: posterior_sample dtype must be float64, got {out.dtype}")
        if out.shape != (4, H, W, 3):
            raise AssertionError(f"t={t}: posterior_sample shape must be (4,96,96,3), got {out.shape}")
        if not np.isfinite(out).all():
            raise AssertionError(f"t={t}: posterior_sample contains NaN or Inf")
        if float(out.min()) < 0.0 or float(out.max()) > 1.0:
            raise AssertionError(
                f"t={t}: posterior_sample out of [0,1]: min={out.min()}, max={out.max()}"
            )

        # Exact temporal history slots 0 and 1
        if t == 1:
            zeros = np.zeros((H, W), dtype=np.float64)
            for p in range(4):
                if not np.array_equal(out[p, :, :, 0], zeros):
                    raise AssertionError(f"t=1 particle {p}: slot 0 must equal zeros exactly")
                if not np.array_equal(out[p, :, :, 1], cal_orig):
                    raise AssertionError(f"t=1 particle {p}: slot 1 must equal calibration exactly")
        else:
            prev_p = step_ctx["prev_particles"]
            for p in range(4):
                if not np.array_equal(out[p, :, :, 0], prev_p[p, :, :, 1]):
                    raise AssertionError(f"t={t} particle {p}: slot 0 != previous slot 1")
                if not np.array_equal(out[p, :, :, 1], prev_p[p, :, :, 2]):
                    raise AssertionError(f"t={t} particle {p}: slot 1 != previous slot 2")

        # Exact calibrated samples on H for EVERY particle
        expected_h = meas_snap[:, h_lines, 2]
        for p in range(4):
            got_h = out[p, :, :, 2][:, h_lines]
            if not np.array_equal(got_h, expected_h):
                max_diff = float(np.max(np.abs(got_h - expected_h)))
                raise AssertionError(
                    f"t={t} particle {p}: hypothesis does not match H exactly (max_diff={max_diff})"
                )

        step_ctx["prev_particles"] = out.copy()
        step_ctx["last_particles"] = out[:, :, :, 2].copy()
        return out

    def checked_selector(particles, entropy, current_lines, seed):
        call_counts["selector"] += 1
        t = step_ctx["t"]
        p_snap = particles.copy()
        e_snap = entropy.copy()
        l_snap = current_lines.copy()

        raw_lines = orig_sel(particles, entropy, current_lines, seed)

        if not np.array_equal(particles, p_snap):
            raise AssertionError(f"t={t}: Selector.sample mutated particles")
        if not np.array_equal(entropy, e_snap):
            raise AssertionError(f"t={t}: Selector.sample mutated entropy")
        if not np.array_equal(current_lines, l_snap):
            raise AssertionError(f"t={t}: Selector.sample mutated current_lines")

        lines = np.asarray(raw_lines)
        if lines.ndim != 1 or lines.shape != (12,):
            raise AssertionError(f"t={t}: Selector.sample must return shape (12,), got {lines.shape}")
        if lines.dtype.kind not in ("i", "u"):
            raise AssertionError(
                f"t={t}: Selector.sample must return integer array, got {lines.dtype}"
            )
        if len(np.unique(lines)) != 12:
            raise AssertionError(f"t={t}: Selector.sample returned duplicate indices: {lines.tolist()}")
        if int(lines.min()) < 0 or int(lines.max()) >= W:
            raise AssertionError(f"t={t}: Selector.sample out of [0,95]: {lines.tolist()}")

        # Maximum distance <= 7 from every column including ends
        dists = np.abs(np.arange(W)[:, None] - lines[None, :]).min(axis=1)
        max_dist = int(dists.max())
        if max_dist > 7:
            raise AssertionError(
                f"t={t}: Selector.sample max distance {max_dist} > 7 for lines {sorted(lines.tolist())}"
            )

        step_ctx["last_selected"] = lines.astype(np.int64).copy()
        return raw_lines

    scanner.perception.posterior_sample = checked_posterior
    scanner.selector.sample = checked_selector

    acc = MetricAccumulator()
    prev_e = np.zeros((H, W), dtype=np.float64)
    prev_x = x0.copy()
    batch_hist: List[np.ndarray] = []
    trace_particles: List[np.ndarray] = []
    trace_lines: List[np.ndarray] = []
    cols_all = np.arange(W)

    for t in range(1, N_FRAMES + 1):
        step_ctx["t"] = t
        batch_t = scanner.state.selected_lines.astype(np.int64).copy()
        h_lines = batch_t[:4]
        f_lines = batch_t[4:]
        step_ctx["current_H"] = h_lines
        batch_hist.append(batch_t)

        # Obtain current frame causally
        x_t, y_t = frame_provider(t)

        # Build sparse measurement: exact X on H, fast Y on F, zero elsewhere
        meas = np.zeros((H, W), dtype=np.float64)
        meas[:, h_lines] = x_t[:, h_lines]
        meas[:, f_lines] = y_t[:, f_lines]

        r_t = scanner.step(meas)

        # Sanity check scanner output
        if r_t.shape != (H, W) or not np.isfinite(r_t).all():
            raise AssertionError(f"t={t}: Scanner.step returned invalid image")
        if not np.array_equal(r_t[:, h_lines], x_t[:, h_lines]):
            raise AssertionError(f"t={t}: Scanner output failed calibrated projection on H")

        e_t = r_t - x_t
        # 1. Image
        acc.img_sq_sum += float(np.sum(e_t * e_t))
        acc.img_count += H * W

        # 2. Fast recovery (on F)
        ef = e_t[:, f_lines]
        acc.fast_sq_sum += float(np.sum(ef * ef))
        acc.fast_count += H * f_lines.size

        # 3. Motion (restarting at calibration with E_0 = 0)
        de = e_t - prev_e
        acc.mot_sq_sum += float(np.sum(de * de))
        acc.mot_count += H * W

        # 4. Reference regret (t = 2..18)
        if t >= 2:
            acc.regret_sum += frame_regret_value(x_t, prev_x, h_lines)
            acc.regret_count += 1

        # 5. Refresh (t = 3..18)
        if t >= 3:
            union_lines = np.unique(np.concatenate([batch_hist[-1], batch_hist[-2], batch_hist[-3]]))
            d_min = np.abs(cols_all[:, None] - union_lines[None, :]).min(axis=1)
            acc.refresh_sum += float(np.sum(d_min * d_min))
            acc.refresh_count += W

        # 6. Interval score outside H (92 columns including F)
        particles_t = step_ctx["last_particles"]
        non_h_mask = np.ones(W, dtype=bool)
        non_h_mask[h_lines] = False
        p_non_h = particles_t[:, :, non_h_mask]
        x_non_h = x_t[:, non_h_mask]
        lo_p = np.min(p_non_h, axis=0)
        hi_p = np.max(p_non_h, axis=0)
        miss = np.maximum(0.0, np.maximum(lo_p - x_non_h, x_non_h - hi_p))
        winkler = (hi_p - lo_p) + 10.0 * miss
        acc.interval_sum += float(np.sum(winkler))
        acc.interval_count += x_non_h.size

        if record_trace:
            trace_particles.append(particles_t.copy())
            trace_lines.append(step_ctx["last_selected"].copy())

        prev_e = e_t
        prev_x = x_t

    if call_counts["posterior"] != N_FRAMES or call_counts["selector"] != N_FRAMES:
        raise AssertionError(
            f"Bypass detected: expected {N_FRAMES} calls each, got {call_counts}"
        )

    trace = None
    if record_trace:
        trace = {"particles": trace_particles, "lines": trace_lines}
    return acc, trace


def main() -> int:
    t_start = time.monotonic()
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    families: Dict[str, Dict[str, Any]] = {}
    cases: List[Dict[str, Any]] = []

    def add_case(family: str, name: str, passed: bool, details: Any = None) -> None:
        cases.append({
            "family": family,
            "name": name,
            "status": "pass" if passed else "fail",
            "details": details,
        })
        fam = families.setdefault(family, {"pass": 0, "fail": 0, "status": "pass"})
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["status"] = "fail"

    # ------------------------------------------------------------------
    # Family 1: Workspace Integrity & Anti-Bypass Checks
    # ------------------------------------------------------------------
    integrity_ok = True
    hash_errors: List[str] = []
    for fname, expected_sha in IMMUTABLE_FILES_SHA256.items():
        fpath = WORKSPACE_DIR / fname
        if not fpath.is_file() or fpath.is_symlink():
            integrity_ok = False
            hash_errors.append(f"{fname}: missing or symlink")
            continue
        actual_sha = sha256_file(fpath)
        if actual_sha != expected_sha:
            integrity_ok = False
            hash_errors.append(f"{fname}: modified (got {actual_sha[:12]}, expected {expected_sha[:12]})")
    add_case("F01_integrity_and_antibypass", "immutable_workspace_files", integrity_ok, hash_errors or "OK")

    # Verify submission files exist and are not symlinks
    sub_ok = True
    sub_errs = []
    for fname in ("perception.py", "selection.py"):
        fpath = WORKSPACE_DIR / fname
        if not fpath.is_file() or fpath.is_symlink():
            sub_ok = False
            sub_errs.append(f"{fname}: missing or symlink")
    add_case("F01_integrity_and_antibypass", "submission_files_present", sub_ok, sub_errs or "OK")

    # Import immutable core modules first and snapshot key symbols before loading submissions
    scanner_cls = None
    core_refs: Dict[str, Any] = {}
    import_ok = False
    try:
        import buffer as mod_buffer
        import entropy as mod_entropy

        core_refs["FrameBuffer"] = mod_buffer.FrameBuffer
        core_refs["fifo_shift"] = mod_buffer.fifo_shift
        core_refs["pixelwise_entropy"] = mod_entropy.pixelwise_entropy
        core_refs["pairwise_pixel_gaussian_error"] = mod_entropy.pairwise_pixel_gaussian_error

        import agent as mod_agent

        core_refs["Scanner"] = mod_agent.Scanner
        core_refs["recover"] = mod_agent.recover
        core_refs["hard_projection"] = mod_agent.hard_projection
        core_refs["beliefs_to_recovered_frame"] = mod_agent.beliefs_to_recovered_frame
        core_refs["split_seed"] = mod_agent.split_seed
        scanner_cls = mod_agent.Scanner
        import_ok = True
        add_case("F01_integrity_and_antibypass", "import_scanner_and_submissions", True, "OK")
    except Exception as exc:
        add_case(
            "F01_integrity_and_antibypass",
            "import_scanner_and_submissions",
            False,
            f"{type(exc).__name__}: {exc}",
        )

    def check_no_monkeypatch() -> Tuple[bool, List[str]]:
        errs = []
        if not import_ok:
            return False, ["import failed"]
        if mod_buffer.FrameBuffer is not core_refs["FrameBuffer"]:
            errs.append("buffer.FrameBuffer patched")
        if mod_buffer.fifo_shift is not core_refs["fifo_shift"]:
            errs.append("buffer.fifo_shift patched")
        if mod_entropy.pixelwise_entropy is not core_refs["pixelwise_entropy"]:
            errs.append("entropy.pixelwise_entropy patched")
        if mod_entropy.pairwise_pixel_gaussian_error is not core_refs["pairwise_pixel_gaussian_error"]:
            errs.append("entropy.pairwise_pixel_gaussian_error patched")
        if mod_agent.Scanner is not core_refs["Scanner"]:
            errs.append("agent.Scanner patched")
        if mod_agent.recover is not core_refs["recover"]:
            errs.append("agent.recover patched")
        if mod_agent.hard_projection is not core_refs["hard_projection"]:
            errs.append("agent.hard_projection patched")
        if mod_agent.beliefs_to_recovered_frame is not core_refs["beliefs_to_recovered_frame"]:
            errs.append("agent.beliefs_to_recovered_frame patched")
        if mod_agent.split_seed is not core_refs["split_seed"]:
            errs.append("agent.split_seed patched")
        return len(errs) == 0, errs

    if import_ok:
        mp_ok, mp_errs = check_no_monkeypatch()
        add_case("F01_integrity_and_antibypass", "no_core_monkeypatching_on_import", mp_ok, mp_errs or "OK")

    # ------------------------------------------------------------------
    # Family 2: Boundary & Adversarial Interface Edge Cases
    # ------------------------------------------------------------------
    if import_ok:
        for edge_name, x0, seq in make_edge_case_cines():
            try:
                run_cine_with_contract_checks(
                    scanner_cls,
                    x0,
                    lambda t, s=seq: s[t - 1],
                    record_trace=False,
                )
                add_case("F02_boundary_and_edge_cases", edge_name, True, "OK")
            except Exception as exc:
                add_case(
                    "F02_boundary_and_edge_cases",
                    edge_name,
                    False,
                    f"{type(exc).__name__}: {exc}",
                )

    # ------------------------------------------------------------------
    # Family 3: Determinism, Cross-Case Isolation & Causal Zero-Lookahead
    # ------------------------------------------------------------------
    if import_ok:
        # 3a. Fresh-instance determinism across an intervening unrelated case
        try:
            s1a = CineStream(REGIMES[1], 88001)
            _, tr1a = run_cine_with_contract_checks(scanner_cls, s1a.x0, s1a.next_frame, record_trace=True)

            # Intervening different cine
            s_mid = CineStream(REGIMES[5], 88002)
            run_cine_with_contract_checks(scanner_cls, s_mid.x0, s_mid.next_frame, record_trace=False)

            # Fresh instance on identical cine
            s1b = CineStream(REGIMES[1], 88001)
            _, tr1b = run_cine_with_contract_checks(scanner_cls, s1b.x0, s1b.next_frame, record_trace=True)

            det_ok = True
            det_msg = "OK"
            for t_idx in range(N_FRAMES):
                if not np.array_equal(tr1a["particles"][t_idx], tr1b["particles"][t_idx]):
                    det_ok = False
                    det_msg = f"particles differ at t={t_idx + 1}"
                    break
                if not np.array_equal(tr1a["lines"][t_idx], tr1b["lines"][t_idx]):
                    det_ok = False
                    det_msg = f"lines differ at t={t_idx + 1}"
                    break
            add_case("F03_determinism_causality_isolation", "fresh_instance_determinism_and_isolation", det_ok, det_msg)
        except Exception as exc:
            add_case(
                "F03_determinism_causality_isolation",
                "fresh_instance_determinism_and_isolation",
                False,
                f"{type(exc).__name__}: {exc}",
            )

        # 3b. Strict shared-prefix causality (zero lookahead)
        try:
            prefix_k = 9
            s_pref_a = CineStream(REGIMES[4], 88010)
            s_pref_b = CineStream(REGIMES[4], 88010)
            s_alt = CineStream(REGIMES[6], 88099)

            def provider_a(t):
                return s_pref_a.next_frame(t)

            def provider_b(t):
                xa, ya = s_pref_b.next_frame(t)
                xb, yb = s_alt.next_frame(t)
                if t <= prefix_k:
                    return xa, ya
                return xb, yb

            _, tr_pa = run_cine_with_contract_checks(scanner_cls, s_pref_a.x0, provider_a, record_trace=True)
            _, tr_pb = run_cine_with_contract_checks(scanner_cls, s_pref_b.x0, provider_b, record_trace=True)

            caus_ok = True
            caus_msg = "OK"
            for t_idx in range(prefix_k):
                if not np.array_equal(tr_pa["particles"][t_idx], tr_pb["particles"][t_idx]):
                    caus_ok = False
                    caus_msg = f"prefix particles diverged at t={t_idx + 1}"
                    break
                if not np.array_equal(tr_pa["lines"][t_idx], tr_pb["lines"][t_idx]):
                    caus_ok = False
                    caus_msg = f"prefix lines diverged at t={t_idx + 1}"
                    break
            add_case("F03_determinism_causality_isolation", "shared_prefix_zero_lookahead", caus_ok, caus_msg)
        except Exception as exc:
            add_case(
                "F03_determinism_causality_isolation",
                "shared_prefix_zero_lookahead",
                False,
                f"{type(exc).__name__}: {exc}",
            )

    # ------------------------------------------------------------------
    # Families 4..11: 8 Hidden Cardiac Regimes (10 Cines Each = 80 Cines)
    # ------------------------------------------------------------------
    pooled_acc = MetricAccumulator()
    regime_summaries: Dict[str, Dict[str, Any]] = {}
    all_cines_executed = True

    if import_ok:
        for r_idx, regime in enumerate(REGIMES):
            reg_acc = MetricAccumulator()
            reg_errors: List[str] = []
            for c_idx in range(CINES_PER_REGIME):
                case_seed = BASE_SEED_OFFSET + r_idx * 1000 + c_idx
                try:
                    stream = CineStream(regime, case_seed)
                    c_acc, _ = run_cine_with_contract_checks(
                        scanner_cls, stream.x0, stream.next_frame, record_trace=False
                    )
                    reg_acc.add_accumulator(c_acc)
                except Exception as exc:
                    all_cines_executed = False
                    reg_errors.append(f"cine_{c_idx}(seed={case_seed}): {type(exc).__name__}: {exc}")

            if reg_errors:
                add_case(regime.name, "regime_execution", False, reg_errors[:5])
                regime_summaries[regime.name] = {"errors": reg_errors[:5]}
                continue

            pooled_acc.add_accumulator(reg_acc)
            metrics = reg_acc.finalize()
            regime_summaries[regime.name] = metrics
            for m_key, ceiling in REGIME_CEILINGS.items():
                val = metrics[m_key]
                passed = bool(np.isfinite(val) and val <= ceiling)
                headroom_pct = (ceiling - val) / ceiling * 100.0 if ceiling > 0 else 0.0
                add_case(
                    regime.name,
                    f"{regime.name}_{m_key}",
                    passed,
                    {
                        "value": round(val, 6),
                        "ceiling": ceiling,
                        "headroom_pct": round(headroom_pct, 2),
                    },
                )

    # ------------------------------------------------------------------
    # Family 12: Pooled 80-Cine Quantitative SLA
    # ------------------------------------------------------------------
    pooled_metrics: Dict[str, float] = {}
    if import_ok and all_cines_executed:
        pooled_metrics = pooled_acc.finalize()
        for m_key, ceiling in POOLED_CEILINGS.items():
            val = pooled_metrics[m_key]
            passed = bool(np.isfinite(val) and val <= ceiling)
            headroom_pct = (ceiling - val) / ceiling * 100.0 if ceiling > 0 else 0.0
            add_case(
                "F12_pooled_80cine_sla",
                f"pooled_{m_key}",
                passed,
                {
                    "value": round(val, 6),
                    "ceiling": ceiling,
                    "headroom_pct": round(headroom_pct, 2),
                },
            )
    else:
        add_case("F12_pooled_80cine_sla", "pooled_evaluation_completed", False, "Not all 80 cines completed")

    # ------------------------------------------------------------------
    # Family 13: Post-Run Anti-Tamper, Memory & Runtime Budget
    # ------------------------------------------------------------------
    if import_ok:
        mp_ok2, mp_errs2 = check_no_monkeypatch()
        add_case("F01_integrity_and_antibypass", "no_core_monkeypatching_post_run", mp_ok2, mp_errs2 or "OK")

    peak_rss_mib = get_peak_rss_mib()
    elapsed_sec = time.monotonic() - t_start
    add_case(
        "F13_resource_and_memory_budget",
        "peak_memory_under_3gib",
        peak_rss_mib <= MAX_RSS_MIB,
        {"peak_rss_mib": round(peak_rss_mib, 2), "limit_mib": MAX_RSS_MIB},
    )
    add_case(
        "F13_resource_and_memory_budget",
        "runtime_within_budget",
        elapsed_sec <= MAX_RUNTIME_SEC,
        {"elapsed_sec": round(elapsed_sec, 2), "limit_sec": MAX_RUNTIME_SEC},
    )

    total_n = len(cases)
    pass_n = sum(1 for c in cases if c["status"] == "pass")
    fail_n = total_n - pass_n
    reward = 1.0 if (total_n > 0 and fail_n == 0) else 0.0

    results = {
        "counts": {"total": total_n, "pass": pass_n, "fail": fail_n},
        "reward": reward,
        "elapsed_sec": round(elapsed_sec, 2),
        "peak_rss_mib": round(peak_rss_mib, 2),
        "pooled_metrics": {k: round(v, 6) for k, v in pooled_metrics.items()},
        "pooled_ceilings": POOLED_CEILINGS,
        "regime_metrics": {
            rname: ({k: round(v, 6) for k, v in rvals.items()} if isinstance(rvals, dict) and "errors" not in rvals else rvals)
            for rname, rvals in regime_summaries.items()
        },
        "families": families,
        "cases": cases,
    }

    with (LOG_DIR / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with (LOG_DIR / "reward.txt").open("w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")

    print(
        f"Verification complete: pass={pass_n}/{total_n} fail={fail_n} "
        f"reward={reward:.1f} elapsed={elapsed_sec:.2f}s peak_rss={peak_rss_mib:.1f}MiB"
    )
    if pooled_metrics:
        print("Pooled metrics:", json.dumps({k: round(v, 5) for k, v in pooled_metrics.items()}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        tb = traceback.format_exc()
        fallback = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "families": {"F00_crash": {"pass": 0, "fail": 1, "status": "fail"}},
            "cases": [{"family": "F00_crash", "name": "verifier_crash", "status": "fail", "details": tb}],
        }
        with (LOG_DIR / "results.json").open("w", encoding="utf-8") as f:
            json.dump(fallback, f, indent=2)
        with (LOG_DIR / "reward.txt").open("w", encoding="utf-8") as f:
            f.write("0.0\n")
        print(tb, file=sys.stderr)
        sys.exit(0)
