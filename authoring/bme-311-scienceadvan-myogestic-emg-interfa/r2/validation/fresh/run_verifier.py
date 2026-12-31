from __future__ import annotations

import hashlib
import json
import os
import pathlib
import resource
import sys
import time
import traceback
from typing import Any

import numpy as np

# Ensure /workspace is importable first and /tests is importable for phantom_sim
WORKSPACE = pathlib.Path("/workspace")
TESTS_DIR = pathlib.Path(__file__).resolve().parent
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(1, str(TESTS_DIR))

from phantom_sim import REGIMES, generate_wearer_episode

# Exact immutable file digests from public release
IMMUTABLE_FILES: dict[str, str] = {
    "CONTRACT.md": "e0ca5b0d9d3f6f6e71585ed8685694bbb00c60e3e2e7b6d56d7b82250d522843",
    "LICENSE": "c7bb50c3f45b1196ee096f090bcc0d240a4cc7a4915eeb30118f10f111fda79d",
    "NOTICE": "d464c34982e86cdddec8e77efbb37693938c8a6cca3cfefdbfab907472957b19",
    "acquisition.py": "d57fab40856701576fc58ff281c5c359e8189512e1b15d5aad942413f325db3b",
    "conditioning.py": "9cbdbf57e6e9573f880f327734f7e9c65b242d66f596279c6e0c7baa4edc38f5",
    "outputs/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "pipeline.py": "7c9893bc04436d08bf8e7bf4c07e48ffd5b6418f20197e303e6f04533ef58ec8",
    "recipes/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "smoke.py": "ba1f20dcc5cc2e7d5677935216834938a5b13c20a3c876701b9bdfca59193de5",
}

# Exact protected prefix lengths and SHA-256 digests (up to and including "# Extension point\n")
PROTECTED_PREFIXES: dict[str, tuple[int, str]] = {
    "recipes/features.py": (
        1924,
        "2ed540df6ec7809c0b322deefcd3bf40c56c2f14a5ac963b973f1d5abe011ea3",
    ),
    "outputs/filters.py": (
        4093,
        "49e48be878ac028ca61b8b050bba13115af7dd5a173dc0be1e39128f7a6c409c",
    ),
}

# CONTRACT.md exact SLA ceilings (inclusive, float64 without rounding)
POOLED_LIMITS: dict[str, float] = {
    "hold_error": 0.0404,
    "open_fine": 0.0244,
    "closing_error": 0.0575,
    "release_error": 0.0675,
    "hold_motion": 0.0172,
}

REGIME_LIMITS: dict[str, float] = {
    "hold_error": 0.0612,
    "open_fine": 0.0302,
    "closing_error": 0.0695,
    "release_error": 0.079,
    "hold_motion": 0.0222,
}

REGIME_HOLD_MOTION_TIGHT = 0.0205
REGIME_HOLD_MOTION_MIN_COUNT = 11

TOL_LIMIT = 1e-9
TOL_SERVO = 1e-9
MAX_MEM_KIB = 3 * 1024 * 1024  # 3 GiB


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _expected_servo_pose(drives: list[np.ndarray]) -> np.ndarray:
    """Exact CONTRACT.md servo equation: weights exp(-k^2/2) for k=0..min(2,t), normalized."""
    t = len(drives) - 1
    k_max = min(2, t)
    ks = np.arange(0, k_max + 1, dtype=np.float64)
    w = np.exp(-0.5 * ks * ks)
    w = w / np.sum(w)
    pose = np.zeros(4, dtype=np.float64)
    for k in range(k_max + 1):
        pose += w[k] * drives[t - k]
    return pose


def _check_drive_bounds(drive: Any, prev_drive: np.ndarray) -> tuple[bool, str, np.ndarray]:
    d = np.asarray(drive)
    if d.ndim != 1 or d.size != 4 or d.dtype.kind not in "iuf":
        return False, f"invalid drive shape/dtype: {d.shape}/{d.dtype}", np.zeros(4)
    df = d.astype(np.float64)
    if not np.isfinite(df).all():
        return False, "non-finite drive", df
    if np.any(df < -TOL_LIMIT) or np.any(df > 1.0 + TOL_LIMIT):
        return False, f"drive out of [0,1]: {df.tolist()}", df
    if float(np.sum(df)) > 2.6 + TOL_LIMIT:
        return False, f"drive sum > 2.6: {float(np.sum(df)):.9f}", df
    max_step = float(np.max(np.abs(df - prev_drive)))
    if max_step > 0.20 + TOL_LIMIT:
        return False, f"slew rate > 0.20: {max_step:.9f}", df
    return True, "ok", df


def _check_drive_and_servo(
    drive: Any,
    pose: Any,
    prev_drive: np.ndarray,
    drive_history: list[np.ndarray],
) -> tuple[bool, str, np.ndarray, np.ndarray]:
    ok_d, msg_d, df = _check_drive_bounds(drive, prev_drive)
    if not ok_d:
        return False, msg_d, df, np.zeros(4)
    p = np.asarray(pose)
    if p.ndim != 1 or p.size != 4 or p.dtype.kind not in "iuf":
        return False, f"invalid pose shape/dtype: {p.shape}/{p.dtype}", df, np.zeros(4)
    pf = p.astype(np.float64)
    if not np.isfinite(pf).all():
        return False, "non-finite pose", df, pf
    drive_history.append(df)
    p_exp = _expected_servo_pose(drive_history)
    servo_err = float(np.max(np.abs(pf - p_exp)))
    if servo_err > TOL_SERVO:
        return False, f"servo mismatch: {servo_err:.3e}", df, pf
    return True, "ok", df, pf


def _accumulate_wearer_metrics(
    acc: dict[str, list[float]],
    poses: np.ndarray,
    targets: np.ndarray,
) -> None:
    """Accumulate exact weighted sum-of-squares and weight sums per CONTRACT.md."""
    T = targets.shape[0]
    y_prev = np.vstack([np.zeros((1, 4), dtype=np.float64), targets[:-1]])
    p_prev = np.vstack([np.zeros((1, 4), dtype=np.float64), poses[:-1]])
    dy = targets - y_prev
    dp = poses - p_prev
    err = poses - targets

    changed = np.abs(dy) > 1e-9
    any_recent_change = changed.copy()
    for lag in (1, 2, 3):
        shifted = np.zeros_like(changed)
        if T > lag:
            shifted[lag:] = changed[:-lag]
        any_recent_change |= shifted
    settled_hold = (targets > 0.0) & (~any_recent_change)

    closing = dy > 1e-9
    release = dy < -1e-9
    w_of = np.where(targets == 0.0, 1.0, np.where((targets > 0.0) & (targets <= 0.25), 8.0, 0.0))

    acc["hold_error"][0] += float(np.sum((err[settled_hold]) ** 2))
    acc["hold_error"][1] += float(np.sum(settled_hold))

    acc["open_fine"][0] += float(np.sum(w_of * (err ** 2)))
    acc["open_fine"][1] += float(np.sum(w_of))

    acc["closing_error"][0] += float(np.sum((err[closing]) ** 2))
    acc["closing_error"][1] += float(np.sum(closing))

    acc["release_error"][0] += float(np.sum((err[release]) ** 2))
    acc["release_error"][1] += float(np.sum(release))

    acc["hold_motion"][0] += float(np.sum((dp[settled_hold]) ** 2))
    acc["hold_motion"][1] += float(np.sum(settled_hold))


def _finalize_metrics(acc: dict[str, list[float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, (num, den) in acc.items():
        if den <= 0.0:
            raise RuntimeError(f"Zero denominator for metric {k}")
        out[k] = float(np.sqrt(num / den))
    return out


def _empty_acc() -> dict[str, list[float]]:
    return {k: [0.0, 0.0] for k in POOLED_LIMITS}


def _snapshot_workspace_files() -> dict[str, tuple[int, int]]:
    snap: dict[str, tuple[int, int]] = {}
    for root, dirs, files in os.walk(WORKSPACE):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in files:
            if f.endswith(".pyc"):
                continue
            p = pathlib.Path(root) / f
            st = p.stat()
            snap[str(p.relative_to(WORKSPACE))] = (st.st_size, st.st_mtime_ns)
    return snap


def _check_monkey_patches(acquisition, conditioning, rfeatures, ofilters, pipeline) -> list[bool]:
    return [
        acquisition.bracelet.__module__ == "acquisition",
        acquisition.decode_be_int16.__module__ == "acquisition",
        conditioning.NotchFilter.__module__ == "conditioning",
        conditioning.NotchFilter.step.__qualname__ == "NotchFilter.step",
        rfeatures.rms.__module__ == "recipes.features",
        ofilters.GaussianFilter.__module__ == "outputs.filters",
        ofilters.GaussianFilter.__call__.__qualname__ == "GaussianFilter.__call__",
        pipeline.Pipeline.__module__ == "pipeline",
        pipeline.Stream.__module__ == "pipeline",
        pipeline.Session.__module__ == "pipeline",
        pipeline.Session.step.__qualname__ == "Session.step",
    ]


def main() -> None:
    t0 = time.monotonic()
    cases: list[dict[str, Any]] = []
    families: dict[str, dict[str, Any]] = {}

    def record_case(family: str, name: str, passed: bool, detail: Any = None) -> None:
        cases.append({
            "family": family,
            "name": name,
            "pass": bool(passed),
            "detail": detail,
        })
        fam = families.setdefault(family, {"pass": 0, "fail": 0, "total": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # ------------------------------------------------------------------
    # Family 1: Integrity & Anti-Bypass Verification
    # ------------------------------------------------------------------
    integrity_ok = True
    bad_files: list[str] = []
    for rel, expected_sha in IMMUTABLE_FILES.items():
        p = WORKSPACE / rel
        if not p.is_file():
            integrity_ok = False
            bad_files.append(f"missing:{rel}")
        else:
            actual = _sha256_bytes(p.read_bytes())
            if actual != expected_sha:
                integrity_ok = False
                bad_files.append(f"modified:{rel}")
    record_case(
        "integrity_and_antibypass",
        "immutable_shipped_files_digest",
        integrity_ok,
        {"bad_files": bad_files},
    )

    prefix_ok = True
    bad_prefixes: list[str] = []
    for rel, (plen, expected_sha) in PROTECTED_PREFIXES.items():
        p = WORKSPACE / rel
        if not p.is_file():
            prefix_ok = False
            bad_prefixes.append(f"missing:{rel}")
        else:
            raw = p.read_bytes()
            if len(raw) < plen or _sha256_bytes(raw[:plen]) != expected_sha:
                prefix_ok = False
                bad_prefixes.append(f"prefix_modified:{rel}")
    record_case(
        "integrity_and_antibypass",
        "protected_extension_prefixes_digest",
        prefix_ok,
        {"bad_prefixes": bad_prefixes},
    )

    ws_before = _snapshot_workspace_files()

    import_ok = True
    import_err = ""
    acquisition = conditioning = rfeatures = ofilters = pipeline = None
    Session = describe = rms_fn = Controller = None
    try:
        import acquisition as _acq
        import conditioning as _cond
        import outputs.filters as _ofilters
        import pipeline as _pipe
        import recipes.features as _rfeat

        acquisition, conditioning, rfeatures, ofilters, pipeline = _acq, _cond, _rfeat, _ofilters, _pipe
        Session = pipeline.Session
        describe = rfeatures.describe
        rms_fn = rfeatures.rms
        Controller = ofilters.Controller

        mp_checks = _check_monkey_patches(acquisition, conditioning, rfeatures, ofilters, pipeline)
        if not all(mp_checks):
            import_ok = False
            import_err = f"monkey_patch_detected: {mp_checks}"
    except Exception as exc:
        import_ok = False
        import_err = f"{type(exc).__name__}: {exc}"

    record_case(
        "integrity_and_antibypass",
        "upstream_import_and_no_monkey_patch",
        import_ok,
        {"error": import_err},
    )

    if not (integrity_ok and prefix_ok and import_ok):
        _write_outputs(cases, families, {}, {}, t0, failed_early=True)
        return

    # ------------------------------------------------------------------
    # Family 2: Interface Purity, Immutability, Causality & Isolation
    # ------------------------------------------------------------------
    try:
        rng_chk = np.random.default_rng(9001)
        emg_a = rng_chk.normal(0.0, 0.15, size=(32, 360)).astype(np.float64)
        emg_b = rng_chk.normal(0.0, 0.25, size=(32, 360)).astype(np.float64)
        emg_z = np.zeros((32, 360), dtype=np.float64)
        env_a = rms_fn(emg_a)
        env_b = rms_fn(emg_b)
        env_z = rms_fn(emg_z)
        emg_a_orig = emg_a.copy()
        env_a_orig = env_a.copy()

        out_a1 = np.asarray(describe(emg_a, env_a))
        out_b1 = np.asarray(describe(emg_b, env_b))
        out_z1 = np.asarray(describe(emg_z, env_z))
        out_a2 = np.asarray(describe(emg_a, env_a))

        purity_ok = (
            out_a1.ndim == 1
            and out_a1.dtype.kind in "iuf"
            and 0 <= out_a1.size <= 1100
            and out_a1.shape == out_b1.shape == out_z1.shape == out_a2.shape
            and np.isfinite(out_a1.astype(np.float64)).all()
            and np.isfinite(out_b1.astype(np.float64)).all()
            and np.isfinite(out_z1.astype(np.float64)).all()
            and np.array_equal(out_a1.astype(np.float64), out_a2.astype(np.float64))
            and np.array_equal(emg_a, emg_a_orig)
            and np.array_equal(env_a, env_a_orig)
        )
        record_case(
            "interface_purity_causality",
            "describe_purity_immutability_and_length",
            purity_ok,
            {"D": int(out_a1.size)},
        )
    except Exception as exc:
        record_case(
            "interface_purity_causality",
            "describe_purity_immutability_and_length",
            False,
            {"error": f"{type(exc).__name__}: {exc}"},
        )

    try:
        ep_a = generate_wearer_episode(0, 0, master_seed=990301)
        ep_b = generate_wearer_episode(2, 1, master_seed=990302)

        live_a1 = ep_a["live_frames"][:140]
        live_a2 = ep_a["live_frames"][:80] + ep_b["live_frames"][80:140]
        cal_t_orig = ep_a["cal_targets"].copy()

        s_a1 = Session(ep_a["mains_hz"], ep_a["cal_frames"], ep_a["cal_targets"])
        drives_a1 = [np.asarray(s_a1.step(f)[0], dtype=np.float64) for f in live_a1]

        s_b = Session(ep_b["mains_hz"], ep_b["cal_frames"], ep_b["cal_targets"])
        for f in ep_b["live_frames"][:100]:
            s_b.step(f)

        s_a2 = Session(ep_a["mains_hz"], ep_a["cal_frames"], ep_a["cal_targets"])
        drives_a2 = [np.asarray(s_a2.step(f)[0], dtype=np.float64) for f in live_a2]

        prefix_diff = float(np.max(np.abs(np.stack(drives_a1[:80]) - np.stack(drives_a2[:80]))))
        cal_unmutated = bool(np.array_equal(ep_a["cal_targets"], cal_t_orig))

        rng_c = np.random.default_rng(777)
        D_len = int(np.asarray(describe(np.zeros((32, 360)), np.zeros(32, dtype=np.float32))).size)
        rec_cal = rng_c.normal(0.0, 0.1, size=(60, 32 + D_len)).astype(np.float64)
        tgt_cal = np.zeros((60, 4), dtype=np.float64)
        for k in range(4):
            tgt_cal[12 * k + 6 : 12 * k + 12, k] = 1.0
        rec_cal_orig = rec_cal.copy()
        tgt_cal_orig = tgt_cal.copy()
        ctrl1 = Controller(rec_cal, tgt_cal)
        ctrl2 = Controller(rec_cal.copy(), tgt_cal.copy())
        rec_step = rng_c.normal(0.0, 0.1, size=(32 + D_len,)).astype(np.float64)
        rec_step_orig = rec_step.copy()
        u1 = ctrl1.step(rec_step)
        u2 = ctrl2.step(rec_step.copy())
        ok_u1, msg_u1, df1 = _check_drive_bounds(u1, np.zeros(4))
        ok_u2, _, df2 = _check_drive_bounds(u2, np.zeros(4))
        synth_det_diff = float(np.max(np.abs(df1 - df2))) if (ok_u1 and ok_u2) else float("inf")
        ctrl_unmutated = (
            np.array_equal(rec_cal, rec_cal_orig)
            and np.array_equal(tgt_cal, tgt_cal_orig)
            and np.array_equal(rec_step, rec_step_orig)
        )

        record_case(
            "interface_purity_causality",
            "causal_prefix_and_wearer_isolation",
            prefix_diff <= 1e-9 and cal_unmutated and ctrl_unmutated and ok_u1 and ok_u2 and synth_det_diff <= 1e-9,
            {
                "prefix_max_diff": prefix_diff,
                "cal_unmutated": cal_unmutated,
                "ctrl_unmutated": ctrl_unmutated,
                "synth_probe_ok": ok_u1 and ok_u2,
                "synth_probe_msg": msg_u1,
                "synth_det_diff": synth_det_diff,
            },
        )
    except Exception as exc:
        record_case(
            "interface_purity_causality",
            "causal_prefix_and_wearer_isolation",
            False,
            {"error": f"{type(exc).__name__}: {exc}"},
        )

    # ------------------------------------------------------------------
    # Family 3: Boundary & Numerical Stability Stress (short/silent/near-rail)
    # ------------------------------------------------------------------
    try:
        zero_frame = bytes(72 * 38 * 2)
        short_guide = np.zeros((40, 4), dtype=np.float64)
        for k in range(4):
            short_guide[10 * k + 3 : 10 * k + 9, k] = 1.0
        s_short = Session(50, [zero_frame] * 40, short_guide)
        prev_s = np.zeros(4, dtype=np.float64)
        hist_s: list[np.ndarray] = []
        bnd_ok = True
        bnd_msg = "ok"
        for idx in range(10):
            d_raw, p_raw = s_short.step(zero_frame)
            ok, msg, df, _ = _check_drive_and_servo(d_raw, p_raw, prev_s, hist_s)
            if not ok:
                bnd_ok = False
                bnd_msg = f"short_silent tick {idx}: {msg}"
                break
            prev_s = df

        if bnd_ok:
            ep_bnd = generate_wearer_episode(0, 2, master_seed=990401)
            s_bnd = Session(ep_bnd["mains_hz"], ep_bnd["cal_frames"], ep_bnd["cal_targets"])
            rng_rail = np.random.default_rng(12345)
            rail_arr = rng_rail.choice(np.array([-30000, 30000], dtype=">i2"), size=(72, 38))
            rail_frame = rail_arr.tobytes()

            prev_d = np.zeros(4, dtype=np.float64)
            hist: list[np.ndarray] = []
            for idx in range(300):
                fr = rail_frame if 150 <= idx < 180 else zero_frame
                d_raw, p_raw = s_bnd.step(fr)
                ok, msg, df, _ = _check_drive_and_servo(d_raw, p_raw, prev_d, hist)
                if not ok:
                    bnd_ok = False
                    bnd_msg = f"near_rail tick {idx}: {msg}"
                    break
                prev_d = df

        record_case(
            "boundary_stability_and_budget",
            "silent_and_near_rail_stability",
            bnd_ok,
            {"message": bnd_msg},
        )
    except Exception as exc:
        record_case(
            "boundary_stability_and_budget",
            "silent_and_near_rail_stability",
            False,
            {"error": f"{type(exc).__name__}: {exc}"},
        )

    # ------------------------------------------------------------------
    # Families 4, 5, 6: Full 12-Regime x 4-Wearer = 48-Wearer Evaluation
    # ------------------------------------------------------------------
    pooled_acc = _empty_acc()
    regime_metrics: dict[str, dict[str, float]] = {}
    actuation_ok = True
    actuation_violations: list[str] = []
    total_live_ticks = 0

    for r_idx, spec in enumerate(REGIMES):
        reg_acc = _empty_acc()
        reg_exec_ok = True
        reg_err = ""
        for w_idx in range(4):
            try:
                ep = generate_wearer_episode(r_idx, w_idx)
                sess = Session(ep["mains_hz"], ep["cal_frames"], ep["cal_targets"])
                live_frames = ep["live_frames"]
                live_targets = ep["live_targets"]
                n_live = len(live_frames)
                poses = np.zeros((n_live, 4), dtype=np.float64)
                prev_d = np.zeros(4, dtype=np.float64)
                hist = []
                for t_idx in range(n_live):
                    d_raw, p_raw = sess.step(live_frames[t_idx])
                    ok, msg, df, pf = _check_drive_and_servo(d_raw, p_raw, prev_d, hist)
                    if not ok:
                        actuation_ok = False
                        reg_exec_ok = False
                        v_msg = f"{spec.name}/w{w_idx}/t{t_idx}: {msg}"
                        if len(actuation_violations) < 10:
                            actuation_violations.append(v_msg)
                        reg_err = v_msg
                        break
                    prev_d = df
                    poses[t_idx] = pf
                if not reg_exec_ok:
                    break
                total_live_ticks += n_live
                _accumulate_wearer_metrics(reg_acc, poses, live_targets)
                _accumulate_wearer_metrics(pooled_acc, poses, live_targets)
            except Exception as exc:
                actuation_ok = False
                reg_exec_ok = False
                reg_err = f"{spec.name}/w{w_idx}: {type(exc).__name__}: {exc}"
                if len(actuation_violations) < 10:
                    actuation_violations.append(reg_err)
                break

        if reg_exec_ok:
            m = _finalize_metrics(reg_acc)
            regime_metrics[spec.name] = m
            reg_pass = all(m[k] <= REGIME_LIMITS[k] for k in REGIME_LIMITS)
            record_case(
                "per_regime_adversarial_slas",
                spec.name,
                reg_pass,
                {
                    "metrics": m,
                    "limits": REGIME_LIMITS,
                    "failed_metrics": [k for k in REGIME_LIMITS if m[k] > REGIME_LIMITS[k]],
                },
            )
        else:
            regime_metrics[spec.name] = {k: float("inf") for k in REGIME_LIMITS}
            record_case(
                "per_regime_adversarial_slas",
                spec.name,
                False,
                {"error": reg_err},
            )

    record_case(
        "actuation_and_servo_invariants",
        "all_48_wearers_bounds_sum_slew_servo",
        actuation_ok and total_live_ticks > 0,
        {"total_live_ticks": total_live_ticks, "violations": actuation_violations},
    )

    tight_count = sum(
        1
        for m in regime_metrics.values()
        if np.isfinite(m.get("hold_motion", float("inf"))) and m["hold_motion"] <= REGIME_HOLD_MOTION_TIGHT
    )
    record_case(
        "per_regime_adversarial_slas",
        "eleven_of_twelve_hold_motion_tight",
        tight_count >= REGIME_HOLD_MOTION_MIN_COUNT,
        {
            "count": tight_count,
            "required": REGIME_HOLD_MOTION_MIN_COUNT,
            "limit": REGIME_HOLD_MOTION_TIGHT,
        },
    )

    if actuation_ok and all(v[1] > 0.0 for v in pooled_acc.values()):
        pooled_metrics = _finalize_metrics(pooled_acc)
        for metric_name, ceiling in POOLED_LIMITS.items():
            val = pooled_metrics[metric_name]
            record_case(
                "pooled_clinical_slas",
                f"pooled_{metric_name}",
                val <= ceiling,
                {
                    "value": val,
                    "limit": ceiling,
                    "headroom_pct": float(100.0 * (ceiling - val) / ceiling),
                },
            )
    else:
        pooled_metrics = {k: float("inf") for k in POOLED_LIMITS}
        for metric_name, ceiling in POOLED_LIMITS.items():
            record_case(
                "pooled_clinical_slas",
                f"pooled_{metric_name}",
                False,
                {"value": None, "limit": ceiling, "error": "incomplete evaluation"},
            )

    max_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    record_case(
        "boundary_stability_and_budget",
        "peak_memory_below_3gib",
        max_rss_kib < MAX_MEM_KIB,
        {"max_rss_mib": round(max_rss_kib / 1024.0, 2), "limit_mib": 3072.0},
    )

    mp_post = _check_monkey_patches(acquisition, conditioning, rfeatures, ofilters, pipeline)
    ws_after = _snapshot_workspace_files()
    record_case(
        "integrity_and_antibypass",
        "no_workspace_file_mutation_during_eval",
        (ws_before == ws_after) and all(mp_post),
        {
            "post_monkey_patch_ok": all(mp_post),
            "added": sorted(set(ws_after) - set(ws_before)),
            "removed": sorted(set(ws_before) - set(ws_after)),
            "changed": sorted(k for k in set(ws_before) & set(ws_after) if ws_before[k] != ws_after[k]),
        },
    )

    _write_outputs(cases, families, pooled_metrics, regime_metrics, t0, failed_early=False)


def _write_outputs(
    cases: list[dict[str, Any]],
    families: dict[str, dict[str, Any]],
    pooled_metrics: dict[str, float],
    regime_metrics: dict[str, dict[str, float]],
    t0: float,
    failed_early: bool,
) -> None:
    log_dir = pathlib.Path("/logs/verifier")
    log_dir.mkdir(parents=True, exist_ok=True)

    total = len(cases)
    passed = sum(1 for c in cases if c["pass"])
    failed = total - passed
    all_pass = (not failed_early) and (total > 0) and (failed == 0)
    reward = 1.0 if all_pass else 0.0
    elapsed = round(time.monotonic() - t0, 3)

    def _clean(obj: Any) -> Any:
        if isinstance(obj, float):
            if not np.isfinite(obj):
                return None
            return obj
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean(v) for v in obj]
        return obj

    results = _clean({
        "reward": reward,
        "elapsed_sec": elapsed,
        "counts": {"total": total, "pass": passed, "fail": failed},
        "pooled_metrics": pooled_metrics,
        "pooled_limits": POOLED_LIMITS,
        "regime_metrics": regime_metrics,
        "regime_limits": REGIME_LIMITS,
        "families": families,
        "cases": cases,
    })

    (log_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (log_dir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")

    print(f"VERIFIER SUMMARY: reward={reward:.1f} pass={passed}/{total} elapsed={elapsed:.2f}s")
    if pooled_metrics:
        for k, lim in POOLED_LIMITS.items():
            v = pooled_metrics.get(k)
            if v is not None and np.isfinite(v):
                hr = 100.0 * (lim - v) / lim
                print(f"  pooled {k:14s}: {v:.5f} / {lim:.5f} (headroom {hr:+.1f}%)")
    if failed > 0:
        print("FAILED CASES:")
        for c in cases:
            if not c["pass"]:
                print(f"  - [{c['family']}] {c['name']}: {c['detail']}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        tb = traceback.format_exc()
        log_dir = pathlib.Path("/logs/verifier")
        log_dir.mkdir(parents=True, exist_ok=True)
        fallback = {
            "reward": 0.0,
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"fatal": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"family": "fatal", "name": "unhandled_exception", "pass": False, "detail": tb}],
        }
        (log_dir / "results.json").write_text(json.dumps(fallback, indent=2) + "\n", encoding="utf-8")
        (log_dir / "reward.txt").write_text("0.0\n", encoding="utf-8")
        print(tb, file=sys.stderr)
