"""Independent hidden verifier for masked EEG spatial-temporal reconstruction."""
import hashlib
import json
import os
import pathlib
import resource
import sys
import time
import traceback

import numpy as np
import torch

WORKSPACE = pathlib.Path("/workspace")
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from channels import predefined_channels
from spatial import SpatialLearner
from window import MaskedWindow, layout, select
from hidden_gen import REGIMES, basis_hook_fields, generate_window, make_banks, reference_linear_fields

# Frozen file integrity SHA-256 digests
SHA_CHANNELS = "fa1ab2b31d6fda4496e733632e91290d063cdc6c72f2ddad4816c6205f98d4d2"
SHA_WINDOW = "3b72dc67b3a3fd857bc3f15f296d755b98c4ccb8b046ba116d6df03f3caa07ca"
SPATIAL_MARKER = b"    # Extension point\n"
SHA_SPATIAL_PREFIX = "2575dc2fa0f6cdbe7d7a7be47f5ba94c85c8a0a50abb789f87118d566d4307e7"

# Contract SLA ceilings (inclusive on unrounded float64)
AXIS_NAMES = ("Combined", "Shared", "Selected", "Increment", "Features")
CEIL_POOLED = {
    "Combined": 1.38,
    "Shared": 1.11,
    "Selected": 1.19,
    "Increment": 0.86,
    "Features": 0.099,
}
CEIL_REGIME = {
    "Combined": 1.79,
    "Shared": 1.395,
    "Selected": 1.395,
    "Increment": 0.98,
    "Features": 0.129,
}

WINDOWS_PER_REGIME = 36
MAX_AMPLITUDE_UV = 1000.0
ADJOINT_TOL = 1e-10
MAX_RSS_MIB = 3072.0
MASTER_SEED = 20261230


class Recorder:
    def __init__(self):
        self.cases = []
        self.families = {}

    def add(self, family, name, passed, details=None):
        passed = bool(passed)
        entry = {"family": family, "name": name, "passed": passed}
        if details is not None:
            entry["details"] = details
        self.cases.append(entry)
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    def summary(self, extra=None):
        total = len(self.cases)
        n_pass = sum(1 for c in self.cases if c["passed"])
        n_fail = total - n_pass
        out = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "families": self.families,
            "cases": self.cases,
        }
        if extra:
            out["summary"] = extra
        return out


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _validate_fields(arr, c_len):
    if type(arr) is not np.ndarray:
        return f"wrong type: {type(arr).__name__}"
    if arr.dtype != np.float64:
        return f"wrong dtype: {arr.dtype}"
    if arr.shape != (c_len, 8):
        return f"wrong shape: {arr.shape}, expected {(c_len, 8)}"
    if not np.isfinite(arr).all():
        return "non-finite entries in fields"
    return None


def _validate_modes(arr, t_len, fields):
    if type(arr) is not np.ndarray:
        return f"wrong type: {type(arr).__name__}", None
    if arr.dtype != np.float64:
        return f"wrong dtype: {arr.dtype}", None
    if arr.shape != (8, t_len):
        return f"wrong shape: {arr.shape}, expected {(8, t_len)}", None
    if not np.isfinite(arr).all():
        return "non-finite entries in modes", None
    s_hat = fields[:, :4] @ arr[:4]
    d_hat = fields[:, 4:] @ arr[4:]
    x_hat = s_hat + d_hat
    for label, mat in (("modes", arr), ("S_hat", s_hat), ("D_hat", d_hat), ("X_hat", x_hat)):
        if not np.isfinite(mat).all():
            return f"non-finite entries in {label}", None
        max_abs = float(np.max(np.abs(mat)))
        if max_abs > MAX_AMPLITUDE_UV:
            return f"{label} max abs {max_abs:.3f} > {MAX_AMPLITUDE_UV}", None
    return None, (s_hat, d_hat, x_hat)


def check_integrity_and_antibypass(rec):
    fam = "integrity_and_antibypass"
    # 1. Frozen file digests
    try:
        ch_ok = _sha256_bytes((WORKSPACE / "channels.py").read_bytes()) == SHA_CHANNELS
        win_ok = _sha256_bytes((WORKSPACE / "window.py").read_bytes()) == SHA_WINDOW
        sp_bytes = (WORKSPACE / "spatial.py").read_bytes()
        marker_pos = sp_bytes.find(SPATIAL_MARKER)
        sp_ok = False
        if marker_pos >= 0:
            prefix = sp_bytes[: marker_pos + len(SPATIAL_MARKER)]
            sp_ok = _sha256_bytes(prefix) == SHA_SPATIAL_PREFIX
        rec.add(
            fam,
            "frozen_files_sha256",
            ch_ok and win_ok and sp_ok,
            {"channels_ok": ch_ok, "window_ok": win_ok, "spatial_prefix_ok": sp_ok},
        )
    except Exception as exc:
        rec.add(fam, "frozen_files_sha256", False, {"error": repr(exc)})

    # 2. Anti-bypass: live weight sensitivity on two independent SpatialLearner instances
    try:
        rng = np.random.default_rng(1001)
        names = predefined_channels[:36]
        ch_idx, reg_idx, _ = layout(names, 0)
        b1 = make_banks(rng)
        b2 = make_banks(rng)
        m1 = select(SpatialLearner(60, 24, 8, 8, 80).double(), b1, ch_idx, reg_idx, 0).eval()
        m2 = select(SpatialLearner(60, 24, 8, 8, 80).double(), b2, ch_idx, reg_idx, 0).eval()
        with torch.no_grad():
            f1 = m1.adjoint(ch_idx, reg_idx)
            f2 = m2.adjoint(ch_idx, reg_idx)
        err1 = _validate_fields(f1, 36)
        err2 = _validate_fields(f2, 36)
        if err1 or err2:
            rec.add(fam, "antibypass_live_model_coupling", False, {"err1": err1, "err2": err2})
        else:
            t1 = basis_hook_fields(m1, ch_idx, reg_idx)
            t2 = basis_hook_fields(m2, ch_idx, reg_idx)
            diff_models = float(np.max(np.abs(f1 - f2)))
            e1 = float(np.max(np.abs(f1 - t1)))
            e2 = float(np.max(np.abs(f2 - t2)))
            ok = (e1 <= ADJOINT_TOL) and (e2 <= ADJOINT_TOL) and (diff_models > 0.1)
            rec.add(
                fam,
                "antibypass_live_model_coupling",
                ok,
                {"max_err_m1": e1, "max_err_m2": e2, "inter_model_diff": diff_models},
            )
    except Exception as exc:
        rec.add(fam, "antibypass_live_model_coupling", False, {"error": repr(exc)})

    # 3. Read-only immutability on inputs and model weights
    try:
        rng = np.random.default_rng(1002)
        w = generate_window(rng, 1, REGIMES[4][3], t_len=200)
        ch_before = w["ch_idx"].clone()
        reg_before = w["reg_idx"].clone()
        wf_before = w["model"].fine_grade_spatial_filters.detach().clone()
        wc_before = w["model"].coarse_grade_spatial_filters.detach().clone()
        eeg_before = w["eeg"].copy()
        vis_before = w["visible"].copy()
        dyn_before = w["dynamics"].copy()
        sig_before = w["sigma"].copy()

        with torch.no_grad():
            cand_fields = w["model"].adjoint(w["ch_idx"], w["reg_idx"])
            err_f = _validate_fields(cand_fields, len(w["sigma"]))
            if err_f:
                rec.add(fam, "readonly_immutability", False, {"fields_error": err_f})
            else:
                f_before = cand_fields.copy()
                cand_modes = w["model"].recover(w["eeg"], w["visible"], cand_fields, w["dynamics"], w["sigma"])
                err_m, _ = _validate_modes(cand_modes, 200, cand_fields)
                immut_ok = (
                    torch.equal(w["ch_idx"], ch_before)
                    and torch.equal(w["reg_idx"], reg_before)
                    and torch.equal(w["model"].fine_grade_spatial_filters.detach(), wf_before)
                    and torch.equal(w["model"].coarse_grade_spatial_filters.detach(), wc_before)
                    and np.array_equal(w["eeg"], eeg_before)
                    and np.array_equal(w["visible"], vis_before)
                    and np.array_equal(cand_fields, f_before)
                    and np.array_equal(w["dynamics"], dyn_before)
                    and np.array_equal(w["sigma"], sig_before)
                )
                rec.add(
                    fam,
                    "readonly_immutability",
                    (err_m is None) and immut_ok,
                    {"modes_error": err_m, "inputs_and_weights_unchanged": immut_ok},
                )
    except Exception as exc:
        rec.add(fam, "readonly_immutability", False, {"error": repr(exc)})


def check_calibration_adjoint(rec):
    fam = "calibration_adjoint_exactness"
    rng = np.random.default_rng(2001)

    midline_all = [ch for ch in predefined_channels if ch.endswith("Z")]
    geometries = [
        ("full_60_canonical_aff", list(predefined_channels), 0, 1.0),
        ("min_30_permuted_mot", [predefined_channels[i] for i in rng.choice(60, 30, replace=False)], 1, 1.0),
        ("midline_plus_one_grouped_res", midline_all + ["C3"], 2, 1.0),
        ("unbalanced_region_counts_aff", ["FP1", "F7", "F5", "F3", "F1", "FZ", "C3", "C4", "C6", "CZ", "P3", "PZ", "O1", "O2", "PO7", "PO5", "PO3", "POZ"], 0, 1.0),
        ("extreme_small_scale_mot", [predefined_channels[i] for i in rng.choice(60, 38, replace=False)], 1, 1e-3),
        ("extreme_large_scale_res", [predefined_channels[i] for i in rng.choice(60, 44, replace=False)], 2, 25.0),
    ]

    for gname, names, cue, scale in geometries:
        try:
            ch_idx, reg_idx, _ = layout(names, cue)
            banks = make_banks(rng, coarse_scale=0.68 * scale, fine_scale=0.46 * scale)
            model = select(SpatialLearner(60, 24, 8, 8, 80).double(), banks, ch_idx, reg_idx, cue).eval()
            with torch.no_grad():
                cand = model.adjoint(ch_idx, reg_idx)
            err = _validate_fields(cand, len(names))
            if err:
                rec.add(fam, gname, False, {"error": err})
                continue
            truth = basis_hook_fields(model, ch_idx, reg_idx)
            max_err = float(np.max(np.abs(cand - truth)))
            rec.add(fam, gname, max_err <= ADJOINT_TOL, {"max_abs_err": max_err, "C": len(names), "cue": cue})
        except Exception as exc:
            rec.add(fam, gname, False, {"error": repr(exc)})


def check_boundary_and_determinism(rec):
    fam = "boundary_determinism_and_resources"
    rng = np.random.default_rng(3001)

    # 1. Determinism (repeat same window twice on fresh models)
    try:
        w = generate_window(rng, 0, REGIMES[0][3], t_len=600)
        m_copy = SpatialLearner(60, 24, 8, 8, 600).double().eval()
        with torch.no_grad():
            m_copy.load_state_dict(w["model"].state_dict())
            f1 = w["model"].adjoint(w["ch_idx"], w["reg_idx"])
            z1 = w["model"].recover(w["eeg"].copy(), w["visible"].copy(), f1.copy(), w["dynamics"].copy(), w["sigma"].copy())
            f2 = m_copy.adjoint(w["ch_idx"], w["reg_idx"])
            z2 = m_copy.recover(w["eeg"].copy(), w["visible"].copy(), f2.copy(), w["dynamics"].copy(), w["sigma"].copy())
        e1, _ = _validate_modes(z1, 600, f1)
        e2, _ = _validate_modes(z2, 600, f2)
        if e1 or e2:
            rec.add(fam, "deterministic_repeat", False, {"e1": e1, "e2": e2})
        else:
            diff = float(np.max(np.abs(z1 - z2)))
            rec.add(fam, "deterministic_repeat", diff <= 1e-12, {"max_abs_diff": diff})
    except Exception as exc:
        rec.add(fam, "deterministic_repeat", False, {"error": repr(exc)})

    # 2. Cross-case independence (A -> B -> A)
    try:
        wa = generate_window(rng, 1, REGIMES[5][3], t_len=400)
        wb = generate_window(rng, 2, REGIMES[11][3], t_len=400)
        ma2 = SpatialLearner(60, 24, 8, 8, 400).double().eval()
        with torch.no_grad():
            ma2.load_state_dict(wa["model"].state_dict())
            fa1 = wa["model"].adjoint(wa["ch_idx"], wa["reg_idx"])
            za1 = wa["model"].recover(wa["eeg"].copy(), wa["visible"].copy(), fa1.copy(), wa["dynamics"].copy(), wa["sigma"].copy())
            fb = wb["model"].adjoint(wb["ch_idx"], wb["reg_idx"])
            _ = wb["model"].recover(wb["eeg"].copy(), wb["visible"].copy(), fb.copy(), wb["dynamics"].copy(), wb["sigma"].copy())
            fa2 = ma2.adjoint(wa["ch_idx"], wa["reg_idx"])
            za2 = ma2.recover(wa["eeg"].copy(), wa["visible"].copy(), fa2.copy(), wa["dynamics"].copy(), wa["sigma"].copy())
        e1, _ = _validate_modes(za1, 400, fa1)
        e2, _ = _validate_modes(za2, 400, fa2)
        if e1 or e2:
            rec.add(fam, "cross_case_independence", False, {"e1": e1, "e2": e2})
        else:
            diff = float(np.max(np.abs(za1 - za2)))
            rec.add(fam, "cross_case_independence", diff <= 1e-12, {"max_abs_diff": diff})
    except Exception as exc:
        rec.add(fam, "cross_case_independence", False, {"error": repr(exc)})

    # 3. Boundary visibility + received exact zeros
    try:
        wb = generate_window(rng, 2, REGIMES[8][3], t_len=400)
        vis = wb["visible"].copy()
        eeg = wb["eeg"].copy()
        c_len = vis.shape[0]
        # Frame 0: all channels visible; Frame 5: only 4 channels visible; Frame 10: received exact 0.0 on 3 visible channels
        vis[:, 0] = True
        vis[:, 5] = False
        vis[:4, 5] = True
        eeg[4:, 100:120] = 0.0
        vis[:3, 10] = True
        eeg[:3, 200:220] = 0.0
        with torch.no_grad():
            fb = wb["model"].adjoint(wb["ch_idx"], wb["reg_idx"])
            zb = wb["model"].recover(eeg, vis, fb, wb["dynamics"], wb["sigma"])
        em, _ = _validate_modes(zb, 400, fb)
        rec.add(fam, "boundary_visibility_and_exact_zeros", em is None, {"error": em, "C": c_len})
    except Exception as exc:
        rec.add(fam, "boundary_visibility_and_exact_zeros", False, {"error": repr(exc)})


def score_window(w, s_hat, d_hat, x_hat):
    err = x_hat - w["X"]
    m = w["imp"]
    wt = 0.5 + 1.0 / (1.0 + np.exp(-8.0 * (m - 0.5)))
    loss_comb = float(np.mean(wt[:, None] * (err ** 2)))
    loss_sh = float(np.mean((s_hat - w["S"]) ** 2))
    loss_sel = float(np.mean((d_hat - w["D"]) ** 2))
    d_err = err[:, 1:] - err[:, :-1]
    loss_inc = float(np.mean(d_err ** 2))

    with torch.no_grad():
        fx_hat = w["model"](torch.from_numpy(x_hat[None, None, :, :] / 100.0), w["ch_idx"], w["reg_idx"])
        fx_tru = w["model"](torch.from_numpy(w["X"][None, None, :, :] / 100.0), w["ch_idx"], w["reg_idx"])
        loss_feat = float(torch.mean((fx_hat - fx_tru) ** 2).item())

    return np.array([loss_comb, loss_sh, loss_sel, loss_inc, loss_feat], dtype=np.float64)


def run_sla_benchmark(rec):
    ss = np.random.SeedSequence(MASTER_SEED)
    regime_seeds = ss.spawn(len(REGIMES))

    n_reg = len(REGIMES)
    all_losses = np.full((n_reg, WINDOWS_PER_REGIME, 5), np.nan, dtype=np.float64)
    contract_errors = []
    adjoint_max_err_global = 0.0
    max_abs_global = 0.0
    aborted = False

    t_cand = 0.0
    for r_i, (rname, rfamily, cue, cfg) in enumerate(REGIMES):
        rng = np.random.default_rng(regime_seeds[r_i])
        r_failed = False
        r_err = None
        for w_i in range(WINDOWS_PER_REGIME):
            w = generate_window(rng, cue, cfg, t_len=2000)
            c_len = len(w["sigma"])
            try:
                t0 = time.perf_counter()
                with torch.no_grad():
                    cand_f = w["model"].adjoint(w["ch_idx"], w["reg_idx"])
                err_f = _validate_fields(cand_f, c_len)
                if err_f is not None:
                    r_failed = True
                    r_err = f"window {w_i}: adjoint {err_f}"
                    break
                adj_err = float(np.max(np.abs(cand_f - w["fields"])))
                if adj_err > adjoint_max_err_global:
                    adjoint_max_err_global = adj_err
                if adj_err > ADJOINT_TOL:
                    r_failed = True
                    r_err = f"window {w_i}: adjoint max_err={adj_err:.3e} > {ADJOINT_TOL}"
                    break

                with torch.no_grad():
                    cand_z = w["model"].recover(w["eeg"], w["visible"], cand_f, w["dynamics"], w["sigma"])
                t_cand += time.perf_counter() - t0

                err_m, mats = _validate_modes(cand_z, 2000, cand_f)
                if err_m is not None:
                    r_failed = True
                    r_err = f"window {w_i}: recover {err_m}"
                    break
                s_hat, d_hat, x_hat = mats
                cur_max = max(
                    float(np.max(np.abs(cand_z))),
                    float(np.max(np.abs(s_hat))),
                    float(np.max(np.abs(d_hat))),
                    float(np.max(np.abs(x_hat))),
                )
                if cur_max > max_abs_global:
                    max_abs_global = cur_max

                all_losses[r_i, w_i] = score_window(w, s_hat, d_hat, x_hat)
            except Exception as exc:
                r_failed = True
                r_err = f"window {w_i}: exception {exc!r}"
                break

        if r_failed:
            contract_errors.append(f"{rname}: {r_err}")
            rec.add(rfamily, rname, False, {"error": r_err})
            aborted = True
            # Still mark remaining regimes failed cleanly if first window fails with NotImplementedError
            if "NotImplementedError" in (r_err or ""):
                for rem_i in range(r_i + 1, n_reg):
                    rem_name, rem_fam, _, _ = REGIMES[rem_i]
                    rec.add(rem_fam, rem_name, False, {"error": f"skipped after {r_err}"})
                break
        else:
            r_scores = np.sqrt(np.mean(all_losses[r_i], axis=0))
            metrics = {ax: float(r_scores[idx]) for idx, ax in enumerate(AXIS_NAMES)}
            r_pass = all(metrics[ax] <= CEIL_REGIME[ax] for ax in AXIS_NAMES)
            rec.add(rfamily, rname, r_pass, {"scores": metrics, "ceilings": CEIL_REGIME})

    # Record amplitude/contract check and memory budget check in boundary_determinism_and_resources
    rec.add(
        "boundary_determinism_and_resources",
        "all_windows_contract_and_amplitude_cap",
        (not aborted) and (len(contract_errors) == 0),
        {
            "contract_errors": contract_errors[:5],
            "adjoint_max_err": adjoint_max_err_global,
            "max_abs_uv": max_abs_global,
            "candidate_sec": round(t_cand, 3),
        },
    )

    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    rec.add(
        "boundary_determinism_and_resources",
        "peak_memory_within_3gib",
        rss_mib <= MAX_RSS_MIB,
        {"peak_rss_mib": round(rss_mib, 2), "limit_mib": MAX_RSS_MIB},
    )

    # Global pooled and worst-regime SLA checks
    fam_sla = "sla_pooled_and_worst_ceilings"
    summary_metrics = {"candidate_sec": round(t_cand, 3), "peak_rss_mib": round(rss_mib, 2)}
    if aborted or not np.isfinite(all_losses).all():
        for ax in AXIS_NAMES:
            rec.add(fam_sla, f"pooled_{ax.lower()}", False, {"error": "incomplete SLA evaluation"})
            rec.add(fam_sla, f"worst_regime_{ax.lower()}", False, {"error": "incomplete SLA evaluation"})
        return summary_metrics

    reg_scores = np.sqrt(np.mean(all_losses, axis=1))  # (12, 5)
    pooled_scores = np.sqrt(np.mean(all_losses, axis=(0, 1)))  # (5,)
    worst_scores = np.max(reg_scores, axis=0)  # (5,)

    pooled_dict = {}
    worst_dict = {}
    headroom_pooled = {}
    headroom_worst = {}
    for idx, ax in enumerate(AXIS_NAMES):
        pv = float(pooled_scores[idx])
        wv = float(worst_scores[idx])
        cp = CEIL_POOLED[ax]
        cw = CEIL_REGIME[ax]
        hp = 100.0 * (cp - pv) / cp
        hw = 100.0 * (cw - wv) / cw
        pooled_dict[ax] = pv
        worst_dict[ax] = wv
        headroom_pooled[ax] = round(hp, 2)
        headroom_worst[ax] = round(hw, 2)
        rec.add(fam_sla, f"pooled_{ax.lower()}", pv <= cp, {"value": pv, "ceiling": cp, "headroom_pct": round(hp, 2)})
        rec.add(fam_sla, f"worst_regime_{ax.lower()}", wv <= cw, {"value": wv, "ceiling": cw, "headroom_pct": round(hw, 2)})

    summary_metrics["pooled"] = pooled_dict
    summary_metrics["worst_regime"] = worst_dict
    summary_metrics["headroom_pooled_pct"] = headroom_pooled
    summary_metrics["headroom_worst_pct"] = headroom_worst
    return summary_metrics


def main():
    t_start = time.perf_counter()
    torch.set_num_threads(2)
    out_dir = pathlib.Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))
    out_dir.mkdir(parents=True, exist_ok=True)

    rec = Recorder()
    extra = {}
    try:
        check_integrity_and_antibypass(rec)
        check_calibration_adjoint(rec)
        check_boundary_and_determinism(rec)
        extra = run_sla_benchmark(rec)
    except Exception:
        rec.add("fatal", "verifier_exception", False, {"traceback": traceback.format_exc()})

    extra["total_verify_sec"] = round(time.perf_counter() - t_start, 3)
    result = rec.summary(extra=extra)
    all_passed = (result["counts"]["total"] > 0) and (result["counts"]["fail"] == 0)
    reward = 1.0 if all_passed else 0.0

    (out_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out_dir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")

    print(
        f"VERIFIER DONE: pass={result['counts']['pass']}/{result['counts']['total']} "
        f"reward={reward:.1f} time={extra['total_verify_sec']}s"
    )
    if "pooled" in extra:
        for ax in AXIS_NAMES:
            print(
                f"  {ax:10s}: pooled={extra['pooled'][ax]:.4f}/{CEIL_POOLED[ax]} ({extra['headroom_pooled_pct'][ax]:+.1f}%) | "
                f"worst={extra['worst_regime'][ax]:.4f}/{CEIL_REGIME[ax]} ({extra['headroom_worst_pct'][ax]:+.1f}%)"
            )


if __name__ == "__main__":
    main()
