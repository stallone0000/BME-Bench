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
from window import layout, select, brain_region_aware_reconstruction_loss
from hidden_gen import REGIMES, basis_hook_fields, generate_window, make_banks

# Frozen file integrity SHA-256 digests
SHA_CHANNELS = "fa1ab2b31d6fda4496e733632e91290d063cdc6c72f2ddad4816c6205f98d4d2"
SHA_WINDOW = "3b72dc67b3a3fd857bc3f15f296d755b98c4ccb8b046ba116d6df03f3caa07ca"
SPATIAL_MARKER = b"    # Extension point\n"
SHA_SPATIAL_PREFIX = "2575dc2fa0f6cdbe7d7a7be47f5ba94c85c8a0a50abb789f87118d566d4307e7"

# Contract SLA ceilings (inclusive on unrounded float64)
AXIS_NAMES = ("Combined", "Shared", "Selected", "Increment", "Features", "Seam")
CEIL_POOLED = dict(zip(AXIS_NAMES, [2.68,1.36,1.26,1.035,.178,2.32]))
CEIL_REGIME = dict(zip(AXIS_NAMES, [3.19,1.535,1.46,1.105,.198,2.49]))
WINDOWS_PER_REGIME = 28
MAX_AMPLITUDE_UV = 1000.0
ADJOINT_TOL = 1e-10
MAX_RSS_MIB = 3072.0
MASTER_SEED = 31409037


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


def stream(w, count=100, boundary=False):
    # Give the callback independent buffers without a view into future frames.
    model = w['model']
    ids, regions = w['ch_idx'], w['reg_idx']
    saved = [v.clone() for v in (ids, regions, *model.state_dict().values())]
    fields = model.adjoint(ids, regions)
    error = _validate_fields(fields, len(ids))
    if error:
        raise ValueError(error)
    adjerr = float(np.max(np.abs(fields - w['fields'])))
    if adjerr > ADJOINT_TOL:
        raise ValueError(f"calibration error {adjerr}")
    committed = []
    for j in range(count):
        sl = slice(20*j,20*j+20)
        args = [w['eeg'][:,sl].copy(), w['visible'][:,j:j+1].copy(),
                fields.copy(), w['dynamics'][:,:,sl].copy(), w['sigma'].copy()]
        if boundary and j == 3:
            args[0][args[1][:,0],0] = 0.
        backup = [a.copy() for a in args]
        for a in args:
            a.flags.writeable = False
        z = model.recover(*args)
        err, _ = _validate_modes(z,20,w['fields'])
        if err:
            raise ValueError(f"frame {j}: {err}")
        committed.append(z.copy())
        if any(not np.array_equal(x,y) for x,y in zip(args,backup)):
            raise ValueError("changed input")
    current = [ids, regions, *model.state_dict().values()]
    if len(current)!=len(saved) or not all(torch.equal(x,y) for x,y in zip(current,saved)):
        raise ValueError("changed calibration")
    return np.concatenate(committed,axis=1), adjerr


def check_boundary_and_determinism(rec):
    from copy import deepcopy
    rng = np.random.default_rng(3001)
    w = generate_window(rng,0,REGIMES[1][3])
    same = deepcopy(w)
    first, _ = stream(w,10,True)
    stream(generate_window(rng,2,REGIMES[-1][3]),6)
    # Alter the unseen suffix. Fresh instances must have identical prefixes.
    same["eeg"][:,200:] = 0
    second, _ = stream(same,10,True)
    delta = float(abs(first-second).max())
    rec.add("stream", "prefix_replay_with_received_zero", delta<=1.e-9,
            {"max_difference":delta})


def score_window(w, s_hat, d_hat, x_hat):
    err = x_hat - w["X"]
    loss_comb = float(brain_region_aware_reconstruction_loss(
        torch.from_numpy(w["imp"]),torch.from_numpy(x_hat[None]),
        torch.from_numpy(w["X"][None]),8.0))
    loss_sh = float(np.mean((s_hat - w["S"]).reshape(-1,200).mean(1) ** 2))
    loss_sel = float(np.mean((d_hat - w["D"]).reshape(-1,200).mean(1) ** 2))
    d_err = err[:, 1:] - err[:, :-1]
    loss_inc = float(np.mean(d_err ** 2))

    with torch.no_grad():
        fx_hat = w["model"](torch.from_numpy(np.stack([x_hat,s_hat,d_hat])[:,None] / 100.0), w["ch_idx"], w["reg_idx"])
        fx_tru = w["model"](torch.from_numpy(np.stack([w["X"],w["S"],w["D"]])[:,None] / 100.0), w["ch_idx"], w["reg_idx"])
        loss_feat = float(torch.mean((fx_hat - fx_tru) ** 2).item())

    seam = float(np.mean(d_err[:,19::20]**2))
    return np.array([loss_comb, loss_sh, loss_sel, loss_inc, loss_feat, seam], dtype=np.float64)


def run_sla_benchmark(rec):
    ss = np.random.SeedSequence(MASTER_SEED)
    regime_seeds = ss.spawn(len(REGIMES))

    n_reg = len(REGIMES)
    all_losses = np.full((n_reg, WINDOWS_PER_REGIME, len(AXIS_NAMES)), np.nan, dtype=np.float64)
    contract_errors = []
    completed = [0]*n_reg
    limits = np.array([CEIL_REGIME[name] for name in AXIS_NAMES])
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
            try:
                t0 = time.perf_counter()
                cand_z, adj_err = stream(w)
                adjoint_max_err_global = max(adjoint_max_err_global, adj_err)
                t_cand += time.perf_counter() - t0

                err_m, mats = _validate_modes(cand_z, 2000, w["fields"])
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
                completed[r_i] += 1
                # All losses are nonnegative. Stop only when even a perfect
                # remaining suffix would fail every axis in this regime.
                if w_i+1 < WINDOWS_PER_REGIME:
                    prefix = all_losses[r_i,:w_i+1].sum(axis=0)
                    if np.all(np.sqrt(prefix / WINDOWS_PER_REGIME) > limits):
                        all_losses[r_i,w_i+1:] = 0.
                        break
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
            rec.add(rfamily, rname, r_pass, {"scores": metrics, "ceilings": CEIL_REGIME,
                     "sessions": completed[r_i], "lower_bounds": completed[r_i]<WINDOWS_PER_REGIME})

    # Record amplitude/contract check and memory budget check in boundary_determinism_and_resources
    rec.add(
        "boundary_determinism_and_resources",
        "all_returned_frames_contract_and_amplitude_cap",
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
    summary_metrics["sessions_completed"] = completed
    summary_metrics["lower_bounds"] = not aborted and min(completed)<WINDOWS_PER_REGIME
    if aborted or not np.isfinite(all_losses).all():
        for ax in AXIS_NAMES:
            rec.add(fam_sla, f"pooled_{ax.lower()}", False, {"error": "incomplete SLA evaluation"})
            rec.add(fam_sla, f"worst_regime_{ax.lower()}", False, {"error": "incomplete SLA evaluation"})
        return summary_metrics

    reg_scores = np.sqrt(np.mean(all_losses, axis=1))
    pooled_scores = np.sqrt(np.mean(all_losses, axis=(0, 1)))
    worst_scores = np.max(reg_scores, axis=0)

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
    torch.manual_seed(4721)
    torch.set_grad_enabled(False)
    torch.set_num_threads(2)
    out_dir = pathlib.Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))
    out_dir.mkdir(parents=True, exist_ok=True)

    rec = Recorder()
    extra = {}
    try:
        check_integrity_and_antibypass(rec)
        check_calibration_adjoint(rec)
        try:
            check_boundary_and_determinism(rec)
        except Exception as exc:
            rec.add("stream","prefix_replay_with_received_zero",False,{"error":repr(exc)})
        extra = run_sla_benchmark(rec)
    except Exception:
        rec.add("fatal", "verifier_exception", False, {"traceback": traceback.format_exc()})

    extra["seed"] = MASTER_SEED
    extra["sessions_per_regime"] = WINDOWS_PER_REGIME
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
    if extra.get("lower_bounds"):
        print("Scores are lower bounds. All six limits already exceeded in truncated regimes.")
    if "pooled" in extra:
        for ax in AXIS_NAMES:
            print(
                f"  {ax:10s}: pooled={extra['pooled'][ax]:.4f}/{CEIL_POOLED[ax]} ({extra['headroom_pooled_pct'][ax]:+.1f}%) | "
                f"worst={extra['worst_regime'][ax]:.4f}/{CEIL_REGIME[ax]} ({extra['headroom_worst_pct'][ax]:+.1f}%)"
            )


if __name__ == "__main__":
    main()
