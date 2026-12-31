"""Blind independent verifier for wearable bilateral gait loading recorder."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import io
import json
import os
import pathlib
import resource
import shutil
import sys
import time
import traceback
from typing import Any

import numpy as np

# Exact immutable file SHA-256 checksums from the starter environment
IMMUTABLE_SHA256 = {
    "encoder.py": "76294bd615e72afde9943b413d00070f19d80cb43148e2b65d416402d5201b48",
    "pipeline.py": "9e141c0cd9f7b50a8b024be9658b33dd49adf143a15df8c2f19e8c0312fe0ec4",
    "source.npy": "a6a3694c50b7b74612caa77ab6e7012606620f43129ed6900a6762fd23a676eb",
}

# Exact starter prefix lengths and SHA-256 before final entry-point def
PREFIX_SPECS = {
    "frames.py": {
        "prefix_len": 1263,
        "prefix_sha256": "c7ea6551d9afbdfd71508cb25e15a45286029c148099fef3a2deaaf15fa126d9",
        "starter_sha256": "88023d92eae959f4f6890a4dddf1f88fe7d84547a0495cdb655f2abdc66bf749",
        "entry": "synchronize",
        "params": ["x", "stamps", "lab", "forces"],
    },
    "gait.py": {
        "prefix_len": 2415,
        "prefix_sha256": "db8ac65074a982e4d8b83103cd2eb357f37f4d5a00cf6508e3ac94b32d7225b6",
        "starter_sha256": "e9ab2e926f0b4e11dac3293cce11a9b1a885a5bf4c84ce62e0d9dd17ff68249d",
        "entry": "reconstruct",
        "params": ["aligned", "prior", "lab", "forces", "lab_prior"],
    },
}

# Contract grading limits (CONTRACT.md)
METRIC_NAMES = ["clock", "bilateral", "total", "transfer", "loading_rate"]
POOLED_LIMITS = {
    "clock": 0.16,
    "bilateral": 1.34,
    "total": 1.61,
    "transfer": 3.85,
    "loading_rate": 0.51,
}
REGIME_LIMITS = {
    "clock": 0.32,
    "bilateral": 1.72,
    "total": 2.42,
    "transfer": 5.05,
    "loading_rate": 0.59,
}


def trial_count(regime: str) -> int:
    return 44 if regime in ("R02_beacon_bias_bursts", "R12_combined_adversarial") else 20


MAX_RUNTIME_SEC = 530.0
MAX_RSS_MIB = 3072.0


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _array_hash(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    return hashlib.sha256(a.view(np.uint8).tobytes()).hexdigest()


def _peak_rss_mib() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return float(ru.ru_maxrss) / 1024.0


def _state_checksum(pipeline_mod) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(pipeline_mod.mean).tobytes())
    h.update(np.ascontiguousarray(pipeline_mod.scale).tobytes())
    for k, v in pipeline_mod.net.state_dict().items():
        h.update(k.encode("utf-8"))
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _check_trial_outputs(times: np.ndarray, P: np.ndarray, n: int) -> list[str]:
    errs = []
    if not isinstance(times, np.ndarray) or times.dtype.kind != "f" or times.shape != (n, 2):
        errs.append(f"times_bad_meta={getattr(times, 'shape', None)}/{getattr(times, 'dtype', None)}")
        return errs
    if not np.isfinite(times).all():
        errs.append("times_nonfinite")
        return errs
    t_idx = np.arange(n, dtype=np.float64)[:, None]
    max_dev = float(np.max(np.abs(times - t_idx)))
    if max_dev > 25.0 + 1e-12:
        errs.append(f"times_dev={max_dev:.4f}>25")
    diffs = np.diff(times, axis=0)
    if float(diffs.min()) < 0.75 - 1e-12 or float(diffs.max()) > 1.25 + 1e-12:
        errs.append(f"times_diff=[{diffs.min():.4f},{diffs.max():.4f}]")

    if not isinstance(P, np.ndarray) or P.dtype.kind != "f" or P.shape != (n, 2):
        errs.append(f"P_bad_meta={getattr(P, 'shape', None)}/{getattr(P, 'dtype', None)}")
        return errs
    if not np.isfinite(P).all():
        errs.append("P_nonfinite")
        return errs
    p_min = float(np.min(P))
    if p_min < -1e-7:
        errs.append(f"P_min={p_min:.3e}<-1e-7")
    sP = P.sum(axis=1)
    s_min, s_max = float(sP.min()), float(sP.max())
    if s_min < 0.45 - 1e-12 or s_max > 1.65 + 1e-12:
        errs.append(f"sum_P=[{s_min:.4f},{s_max:.4f}]")
    return errs


def _score_trial(times: np.ndarray, P: np.ndarray, T: np.ndarray, Y: np.ndarray) -> dict[str, float]:
    times = np.asarray(times, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)

    E = P - Y
    clock = float(np.mean(np.abs(times - T)))
    bilateral = float(100.0 * np.mean(np.abs(E)))
    sP = P[:, 0] + P[:, 1]
    sY = Y[:, 0] + Y[:, 1]
    total = float(100.0 * np.sqrt(np.mean((sP - sY) ** 2)))

    tr_mask = np.minimum(Y[:, 0], Y[:, 1]) >= 0.04
    transfer = float(
        100.0 * np.sqrt(np.mean((P[tr_mask, 0] / sP[tr_mask] - Y[tr_mask, 0] / sY[tr_mask]) ** 2))
    )
    loading_rate = float(100.0 * np.mean(np.abs(E[1:, :] - E[:-1, :])))
    return {
        "clock": clock,
        "bilateral": bilateral,
        "total": total,
        "transfer": transfer,
        "loading_rate": loading_rate,
    }


def _run_silent(pipeline_mod, samples, q, stamps, lab, forces):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        times, P = pipeline_mod.run(samples, q, stamps, lab, forces)
    return times, P, buf.getvalue()


def main() -> int:
    workspace = pathlib.Path(os.environ.get("VERIFY_WORKSPACE", "/workspace")).resolve()
    workdir = pathlib.Path(os.environ["VERIFY_WORKDIR"]).resolve()
    out_dir = pathlib.Path(os.environ.get("VERIFY_LOGDIR", "/logs/verifier")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tests_dir = pathlib.Path(__file__).resolve().parent
    if str(tests_dir) not in sys.path:
        sys.path.insert(0, str(tests_dir))
    import sim_gait

    cases: list[dict[str, Any]] = []
    families: dict[str, dict[str, Any]] = {}

    def record(family: str, name: str, passed: bool, detail: str = "", metrics: dict | None = None):
        item: dict[str, Any] = {
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": detail,
        }
        if metrics is not None:
            item["metrics"] = metrics
        cases.append(item)
        fam = families.setdefault(family, {"pass": 0, "fail": 0, "passed": True})
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    def finalize(extra: dict[str, Any] | None = None) -> int:
        n_pass = sum(1 for c in cases if c["passed"])
        n_fail = sum(1 for c in cases if not c["passed"])
        all_ok = n_fail == 0 and n_pass > 0
        payload: dict[str, Any] = {
            "counts": {"total": len(cases), "pass": n_pass, "fail": n_fail},
            "families": families,
            "cases": cases,
            "reward": 1.0 if all_ok else 0.0,
        }
        if extra:
            payload.update(extra)
        (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        (out_dir / "reward.txt").write_text("1.0\n" if all_ok else "0.0\n", encoding="utf-8")
        return 0

    # =========================================================================
    # Family 1: Submission integrity & anti-bypass static checks
    # =========================================================================
    integrity_ok = True
    for fname, expected_sha in IMMUTABLE_SHA256.items():
        fpath = workspace / fname
        if not fpath.is_file():
            record("integrity_and_anti_bypass", f"immutable_{fname}", False, "missing")
            integrity_ok = False
        else:
            actual = _sha256_bytes(fpath.read_bytes())
            ok = actual == expected_sha
            record(
                "integrity_and_anti_bypass",
                f"immutable_{fname}",
                ok,
                "ok" if ok else f"sha256 mismatch: {actual}",
            )
            integrity_ok = integrity_ok and ok

    for fname, spec in PREFIX_SPECS.items():
        fpath = workspace / fname
        if not fpath.is_file():
            record("integrity_and_anti_bypass", f"prefix_{fname}", False, "missing")
            integrity_ok = False
            continue
        raw = fpath.read_bytes()
        pref_ok = len(raw) >= spec["prefix_len"] and _sha256_bytes(raw[: spec["prefix_len"]]) == spec["prefix_sha256"]
        record(
            "integrity_and_anti_bypass",
            f"prefix_{fname}",
            pref_ok,
            "ok" if pref_ok else "bytes before final def were modified",
        )
        changed = _sha256_bytes(raw) != spec["starter_sha256"]
        record(
            "integrity_and_anti_bypass",
            f"modified_{fname}",
            changed,
            "ok" if changed else "starter function region unchanged",
        )
        integrity_ok = integrity_ok and pref_ok and changed

    if not integrity_ok:
        return finalize({"abort_reason": "static_integrity_failed"})

    # Stage ONLY the 5 contract modules into an isolated fresh directory
    for fname in ["encoder.py", "pipeline.py", "source.npy", "frames.py", "gait.py"]:
        shutil.copy2(workspace / fname, workdir / fname)

    staged_files_before = sorted(p.name for p in workdir.iterdir())

    # Import isolated pipeline from workdir ONLY
    sys.path = [str(workdir)] + [p for p in sys.path if p not in (str(workspace), "")]
    os.chdir(workdir)
    try:
        import frames as cand_frames
        import gait as cand_gait
        import pipeline as cand_pipeline
    except Exception as exc:
        record("integrity_and_anti_bypass", "isolated_import", False, f"{type(exc).__name__}: {exc}")
        return finalize({"abort_reason": "import_failed"})

    # Verify entry point signatures
    sig_ok = True
    for mod, fname in [(cand_frames, "frames.py"), (cand_gait, "gait.py")]:
        spec = PREFIX_SPECS[fname]
        fn = getattr(mod, spec["entry"], None)
        if fn is None or not callable(fn):
            record("integrity_and_anti_bypass", f"signature_{fname}", False, "missing entry point")
            sig_ok = False
            continue
        params = list(inspect.signature(fn).parameters.keys())
        ok = params == spec["params"]
        record("integrity_and_anti_bypass", f"signature_{fname}", ok, f"params={params}")
        sig_ok = sig_ok and ok

    if not sig_ok:
        return finalize({"abort_reason": "signature_failed"})

    # Snapshot frozen CNN-BiLSTM weights, instrument handles, & anti-bypass counters
    weights_sha_before = _state_checksum(cand_pipeline)
    orig_handles = {
        "pipeline.run": cand_pipeline.run,
        "pipeline.predict": cand_pipeline.predict,
        "frames.world": cand_frames.world,
        "frames.quat_rotate_vec": cand_frames.quat_rotate_vec,
        "gait.standardize_3d": cand_gait.standardize_3d,
        "gait.build_window_starts": cand_gait.build_window_starts,
        "gait.make_padded_window": cand_gait.make_padded_window,
        "gait.fill_predictions_back": cand_gait.fill_predictions_back,
        "gait.finalize_predictions": cand_gait.finalize_predictions,
    }
    fwd_counter = {"calls": 0}
    orig_forward = cand_pipeline.net.forward

    def counted_forward(*args, **kwargs):
        fwd_counter["calls"] += 1
        return orig_forward(*args, **kwargs)

    cand_pipeline.net.forward = counted_forward

    # =========================================================================
    # Family 2: Invariants, boundaries, antipodal quaternion, immutability
    # =========================================================================
    try:
        # 2a. Short variable-length walk (N=128) with full calibration (M=1536)
        tr_short = sim_gait.generate_trial("R01_nominal_field", 101, seed_base=910000, N=128, M=1536)
        times_s, P_s, out_s = _run_silent(
            cand_pipeline,
            tr_short["samples"].copy(),
            tr_short["q"].copy(),
            tr_short["stamps"].copy(),
            tr_short["lab"].copy(),
            tr_short["forces"].copy(),
        )
        s_errs = _check_trial_outputs(times_s, P_s, 128)
        if out_s:
            s_errs.append(f"stdout_len={len(out_s)}")
        record("invariants_and_boundaries", "variable_length_128", len(s_errs) == 0, "; ".join(s_errs) or "ok")

        # 2b. Antipodal quaternion invariance & pipeline input immutability
        tr_q = sim_gait.generate_trial("R03_nonlinear_clock_warp", 102, seed_base=910000)
        rng_q = np.random.default_rng(1987)
        q_flip = tr_q["q"].copy()
        q_flip *= rng_q.choice([-1.0, 1.0], size=(len(q_flip), 3, 1))

        h_before = {k: _array_hash(tr_q[k]) for k in ["samples", "q", "stamps", "lab", "forces"]}
        t_q1, P_q1, out_q1 = _run_silent(
            cand_pipeline, tr_q["samples"], tr_q["q"], tr_q["stamps"], tr_q["lab"], tr_q["forces"]
        )
        h_after = {k: _array_hash(tr_q[k]) for k in ["samples", "q", "stamps", "lab", "forces"]}
        mutated = [k for k in h_before if h_before[k] != h_after[k]]
        record(
            "invariants_and_boundaries",
            "input_immutability",
            len(mutated) == 0,
            "ok" if not mutated else f"mutated={mutated}",
        )

        t_q2, P_q2, out_q2 = _run_silent(
            cand_pipeline, tr_q["samples"].copy(), q_flip, tr_q["stamps"].copy(), tr_q["lab"].copy(), tr_q["forces"].copy()
        )
        dt_q = float(np.max(np.abs(t_q1 - t_q2)))
        dP_q = float(np.max(np.abs(P_q1 - P_q2)))
        antipodal_ok = dt_q <= 1e-10 and dP_q <= 1e-10 and (not out_q1) and (not out_q2)
        record(
            "invariants_and_boundaries",
            "antipodal_quaternion_invariance",
            antipodal_ok,
            f"dt={dt_q:.3e}, dP={dP_q:.3e}",
        )

        # 2c. Direct synchronize and reconstruct input immutability checks
        x_raw = cand_frames.world(tr_q["samples"], tr_q["q"])
        sh_before = [_array_hash(a) for a in (x_raw, tr_q["stamps"], tr_q["lab"], tr_q["forces"])]
        buf_s = io.StringIO()
        with contextlib.redirect_stdout(buf_s):
            t_dir = cand_frames.synchronize(x_raw, tr_q["stamps"], tr_q["lab"], tr_q["forces"])
        sh_after = [_array_hash(a) for a in (x_raw, tr_q["stamps"], tr_q["lab"], tr_q["forces"])]
        record(
            "invariants_and_boundaries",
            "synchronize_input_immutability",
            sh_before == sh_after and buf_s.getvalue() == "" and isinstance(t_dir, np.ndarray) and t_dir.dtype.kind == "f",
            "ok" if sh_before == sh_after else "mutated synchronize inputs",
        )

        x_w = x_raw.copy()
        t_idx = np.arange(len(x_w))
        for j, ts in enumerate([t_idx, *t_q1.T]):
            for a in x_w[:, j].T:
                ok = np.isfinite(a)
                a[:] = np.interp(t_idx, ts[ok], a[ok])
        pr_w = cand_pipeline.predict(x_w)
        lpr_w = cand_pipeline.predict(tr_q["lab"])
        rh_before = [_array_hash(a) for a in (x_w, pr_w, tr_q["lab"], tr_q["forces"], lpr_w)]
        buf_r = io.StringIO()
        with contextlib.redirect_stdout(buf_r):
            corr_dir = cand_gait.reconstruct(x_w, pr_w, tr_q["lab"], tr_q["forces"], lpr_w)
        rh_after = [_array_hash(a) for a in (x_w, pr_w, tr_q["lab"], tr_q["forces"], lpr_w)]
        record(
            "invariants_and_boundaries",
            "reconstruct_input_immutability",
            rh_before == rh_after and buf_r.getvalue() == "" and isinstance(corr_dir, np.ndarray) and corr_dir.dtype.kind == "f",
            "ok" if rh_before == rh_after else "mutated reconstruct inputs",
        )

        # 2d. Endpoint packet gaps (12 rows at start/end across sites)
        tr_ep = sim_gait.generate_trial("R04_packet_dropouts", 103, seed_base=910000)
        samp_ep = tr_ep["samples"].copy()
        samp_ep[:12, 1, :] = np.nan
        samp_ep[-12:, 2, :] = np.nan
        samp_ep[:10, 0, :] = np.nan
        t_ep, P_ep, out_ep = _run_silent(
            cand_pipeline, samp_ep, tr_ep["q"].copy(), tr_ep["stamps"].copy(), tr_ep["lab"].copy(), tr_ep["forces"].copy()
        )
        ep_errs = _check_trial_outputs(t_ep, P_ep, len(samp_ep))
        if out_ep:
            ep_errs.append(f"stdout_len={len(out_ep)}")
        record("invariants_and_boundaries", "endpoint_packet_gaps", len(ep_errs) == 0, "; ".join(ep_errs) or "ok")

        # 2e. Negative start times and times past N-1 (legal per CONTRACT.md)
        tr_oo = sim_gait.generate_trial(
            "R01_nominal_field", 104, seed_base=910000, force_endpoint_sign=(-9.0, 9.0)
        )
        t_oo, P_oo, out_oo = _run_silent(
            cand_pipeline, tr_oo["samples"].copy(), tr_oo["q"].copy(), tr_oo["stamps"].copy(), tr_oo["lab"].copy(), tr_oo["forces"].copy()
        )
        oo_errs = _check_trial_outputs(t_oo, P_oo, len(tr_oo["Y_true"]))
        if out_oo:
            oo_errs.append(f"stdout_len={len(out_oo)}")
        if not (t_oo[0, 0] < -2.0 and t_oo[-1, 1] > len(t_oo) + 1.0):
            oo_errs.append(f"endpoint_clock_clipped(t00={t_oo[0,0]:.2f}, tN1={t_oo[-1,1]:.2f})")
        record("invariants_and_boundaries", "out_of_range_clock_endpoints", len(oo_errs) == 0, "; ".join(oo_errs) or "ok")
    except Exception as exc:
        record("invariants_and_boundaries", "boundary_exception", False, f"{type(exc).__name__}: {exc}")

    # =========================================================================
    # Family 3: Determinism & order-independence / statelessness
    # =========================================================================
    try:
        tr_a = sim_gait.generate_trial("R05_mount_vibration", 210, seed_base=920000)
        tr_b = sim_gait.generate_trial("R08_asymmetric_limp", 211, seed_base=920000)
        tr_c = sim_gait.generate_trial("R12_combined_adversarial", 212, seed_base=920000)
        ta1, Pa1, _ = _run_silent(
            cand_pipeline, tr_a["samples"].copy(), tr_a["q"].copy(), tr_a["stamps"].copy(), tr_a["lab"].copy(), tr_a["forces"].copy()
        )
        _run_silent(
            cand_pipeline, tr_b["samples"].copy(), tr_b["q"].copy(), tr_b["stamps"].copy(), tr_b["lab"].copy(), tr_b["forces"].copy()
        )
        _run_silent(
            cand_pipeline, tr_c["samples"].copy(), tr_c["q"].copy(), tr_c["stamps"].copy(), tr_c["lab"].copy(), tr_c["forces"].copy()
        )
        ta2, Pa2, _ = _run_silent(
            cand_pipeline, tr_a["samples"].copy(), tr_a["q"].copy(), tr_a["stamps"].copy(), tr_a["lab"].copy(), tr_a["forces"].copy()
        )
        dt_det = float(np.max(np.abs(ta1 - ta2)))
        dP_det = float(np.max(np.abs(Pa1 - Pa2)))
        det_ok = dt_det <= 1e-12 and dP_det <= 1e-12
        record(
            "determinism_and_statelessness",
            "order_independence_and_repeatability",
            det_ok,
            f"dt={dt_det:.3e}, dP={dP_det:.3e}",
        )
    except Exception as exc:
        record("determinism_and_statelessness", "determinism_exception", False, f"{type(exc).__name__}: {exc}")

    # =========================================================================
    # Families 5-16: 12 adversarial regimes, 288 independent walks (fresh seeds)
    # =========================================================================
    fwd_before_main = fwd_counter["calls"]
    digest = hashlib.sha256()
    t_walk_start = time.perf_counter()
    regime_means: dict[str, dict[str, float]] = {}
    any_stdout_in_main = False

    for regime in sim_gait.REGIMES:
        trial_scores: list[dict[str, float]] = []
        reg_errors: list[str] = []
        n_trials = trial_count(regime)
        for k in range(n_trials):
            tr = sim_gait.generate_trial(regime, k)
            try:
                times, P, out_txt = _run_silent(
                    cand_pipeline,
                    tr["samples"].copy(),
                    tr["q"].copy(),
                    tr["stamps"].copy(),
                    tr["lab"].copy(),
                    tr["forces"].copy(),
                )
            except Exception as exc:
                reg_errors.append(f"t{k}:{type(exc).__name__}:{exc}")
                continue

            if out_txt:
                any_stdout_in_main = True
                reg_errors.append(f"t{k}:stdout({len(out_txt)})")
                continue

            c_errs = _check_trial_outputs(times, P, len(tr["Y_true"]))
            if c_errs:
                reg_errors.append(f"t{k}:" + ",".join(c_errs))
                continue

            digest.update(times.astype("<f8").tobytes())
            digest.update(P.astype("<f8").tobytes())
            trial_scores.append(_score_trial(times, P, tr["T_true"], tr["Y_true"]))

        if len(trial_scores) != n_trials or reg_errors:
            record(regime, f"{regime}_constraints", False, "; ".join(reg_errors[:5]))
            regime_means[regime] = {m: float("inf") for m in METRIC_NAMES}
            continue

        rmean = {m: float(np.mean([ts[m] for ts in trial_scores])) for m in METRIC_NAMES}
        regime_means[regime] = rmean
        failed_metrics = [
            f"{m}={rmean[m]:.4f}>{REGIME_LIMITS[m]}"
            for m in METRIC_NAMES
            if rmean[m] > REGIME_LIMITS[m]
        ]
        record(
            regime,
            f"{regime}_sla",
            len(failed_metrics) == 0,
            "ok" if not failed_metrics else ", ".join(failed_metrics),
            metrics=rmean,
        )

    walk_runtime_sec = time.perf_counter() - t_walk_start
    fwd_main_calls = fwd_counter["calls"] - fwd_before_main

    # =========================================================================
    # Family 17: Pooled SLA across all 12 regime means (equal weight per regime)
    # =========================================================================
    pooled: dict[str, float] = {}
    for m in METRIC_NAMES:
        vals = [regime_means[r][m] for r in sim_gait.REGIMES]
        pooled[m] = float(np.mean(vals)) if all(np.isfinite(vals)) else float("inf")

    for m in METRIC_NAMES:
        ok = np.isfinite(pooled[m]) and pooled[m] <= POOLED_LIMITS[m]
        headroom = (POOLED_LIMITS[m] - pooled[m]) / POOLED_LIMITS[m] if np.isfinite(pooled[m]) else -1.0
        record(
            "pooled_sla",
            f"pooled_{m}",
            ok,
            f"val={pooled[m]:.4f}, limit={POOLED_LIMITS[m]}, headroom={100.0*headroom:.1f}%",
            metrics={"value": pooled[m], "limit": POOLED_LIMITS[m], "headroom_pct": round(100.0 * headroom, 2)},
        )

    # =========================================================================
    # Post-run anti-bypass & resource checks
    # =========================================================================
    weights_sha_after = _state_checksum(cand_pipeline)
    record(
        "integrity_and_anti_bypass",
        "frozen_model_unmodified",
        weights_sha_before == weights_sha_after and (not cand_pipeline.net.training),
        "ok" if (weights_sha_before == weights_sha_after and not cand_pipeline.net.training) else "model state or mode mutated",
    )
    handles_intact = (
        cand_pipeline.run is orig_handles["pipeline.run"]
        and cand_pipeline.predict is orig_handles["pipeline.predict"]
        and cand_frames.world is orig_handles["frames.world"]
        and cand_frames.quat_rotate_vec is orig_handles["frames.quat_rotate_vec"]
        and cand_gait.standardize_3d is orig_handles["gait.standardize_3d"]
        and cand_gait.build_window_starts is orig_handles["gait.build_window_starts"]
        and cand_gait.make_padded_window is orig_handles["gait.make_padded_window"]
        and cand_gait.fill_predictions_back is orig_handles["gait.fill_predictions_back"]
        and cand_gait.finalize_predictions is orig_handles["gait.finalize_predictions"]
    )
    record(
        "integrity_and_anti_bypass",
        "instrument_handles_intact",
        handles_intact,
        "ok" if handles_intact else "instrument function was monkey-patched",
    )
    expected_min_fwd = 2 * sum(map(trial_count, sim_gait.REGIMES))
    record(
        "integrity_and_anti_bypass",
        "upstream_cnn_bilstm_executed",
        fwd_main_calls >= expected_min_fwd,
        f"forward_calls={fwd_main_calls} (expected>={expected_min_fwd})",
    )
    record(
        "integrity_and_anti_bypass",
        "zero_stdout",
        not any_stdout_in_main,
        "ok" if not any_stdout_in_main else "candidate wrote to stdout",
    )
    staged_files_after = sorted(p.name for p in workdir.iterdir() if p.name != "__pycache__")
    record(
        "integrity_and_anti_bypass",
        "no_side_effect_files",
        staged_files_after == staged_files_before,
        "ok" if staged_files_after == staged_files_before else f"files={staged_files_after}",
    )

    rss_mib = _peak_rss_mib()
    record(
        "resource_and_budget",
        "runtime_budget",
        walk_runtime_sec <= MAX_RUNTIME_SEC,
        f"runtime={walk_runtime_sec:.2f}s (limit={MAX_RUNTIME_SEC}s)",
    )
    record(
        "resource_and_budget",
        "memory_budget",
        rss_mib <= MAX_RSS_MIB,
        f"peak_rss={rss_mib:.1f}MiB (limit={MAX_RSS_MIB}MiB)",
    )

    worst_regime = {
        m: float(max(regime_means[r][m] for r in sim_gait.REGIMES)) for m in METRIC_NAMES
    }

    return finalize({
        "seed_base": sim_gait.DEFAULT_SEED_BASE,
        "output_sha256": digest.hexdigest(),
        "pooled": pooled,
        "pooled_limits": POOLED_LIMITS,
        "worst_regime": worst_regime,
        "regime_limits": REGIME_LIMITS,
        "regimes": regime_means,
        "walk_runtime_sec": round(walk_runtime_sec, 3),
        "peak_rss_mib": round(rss_mib, 2),
        "cnn_bilstm_forward_calls": fwd_main_calls,
    })


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        out_dir = pathlib.Path(os.environ.get("VERIFY_LOGDIR", "/logs/verifier"))
        out_dir.mkdir(parents=True, exist_ok=True)
        tb = traceback.format_exc()
        (out_dir / "results.json").write_text(
            json.dumps({
                "counts": {"total": 1, "pass": 0, "fail": 1},
                "families": {"verifier_crash": {"pass": 0, "fail": 1, "passed": False}},
                "cases": [{"family": "verifier_crash", "name": "unhandled_exception", "passed": False, "detail": tb[-2000:]}],
                "reward": 0.0,
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        (out_dir / "reward.txt").write_text("0.0\n", encoding="utf-8")
        sys.exit(0)
