"""Independent hidden verifier for differential EEG telemetry recovery."""

import hashlib
import inspect
import json
import os
import pathlib
import resource
import sys
import time
import traceback

import numpy as np
import torch

from crlb import READOUT_NAMES, evaluate_recovery
from hidden_suite import (
    RECORDING_SPECS,
    build_recording,
    reference_pullback,
    reference_transfer,
)

WORKSPACE = pathlib.Path(os.environ.get("VERIFIER_WORKSPACE", "/workspace"))
LOG_DIR = pathlib.Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))

PROTECTED = {
    "stripes.py": (5068, "5bc3a5ea01a6a19f86946905be0fbbfc03a0c44072941bd847b8ac3e96390f84"),
    "instrument.py": (3541, "83f2544790f90f21e06f4ed13f4446b2127ffe7465138924fc11e94d35862cee"),
    "bench.py": (622, "bcc5d8e064b6c1ed6eff1d29b6e74955aba9144eeb104711c5e252c5b3e966fb"),
}

CALIB_TOL = 0.00003
INDIV_RATIO_MAX = 1.29
MEAN_RATIO_MAX = 1.22
MAX_RSS_MIB = 3072.0
MAX_TIME_SEC = 600.0


def _peak_rss_mib() -> float:
    """Return peak resident set size in MiB."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _snapshot_model(model: torch.nn.Module):
    snap = {}
    for k, v in model.state_dict().items():
        snap[k] = v.detach().clone()
    return snap


def _verify_model_intact(model: torch.nn.Module, snap: dict) -> list:
    errs = []
    for name, mod in model.named_modules():
        if mod.training:
            errs.append(f"module {name or '<root>'} left in train mode")
            break
    for name, p in model.named_parameters():
        if p.requires_grad:
            errs.append(f"parameter {name} has requires_grad=True")
            break
    sd = model.state_dict()
    if set(sd.keys()) != set(snap.keys()):
        errs.append("model state_dict keys modified")
    else:
        for k, v0 in snap.items():
            if not torch.equal(sd[k], v0):
                errs.append(f"model tensor {k} modified")
                break
    return errs


def _rel_frob_err(cand: torch.Tensor, ref: torch.Tensor) -> float:
    ref_n = float(torch.linalg.norm(ref.double()).item())
    if ref_n <= 0.0 or not np.isfinite(ref_n):
        return float("inf")
    diff_n = float(torch.linalg.norm((cand.double() - ref.double())).item())
    return diff_n / ref_n


def _check_tensor(t, shape, dtype, label: str):
    if not isinstance(t, torch.Tensor):
        return f"{label} is not a torch.Tensor"
    if tuple(t.shape) != tuple(shape):
        return f"{label} shape {tuple(t.shape)} != {tuple(shape)}"
    if t.dtype != dtype:
        return f"{label} dtype {t.dtype} != {dtype}"
    if t.device.type != "cpu":
        return f"{label} device {t.device.type} != cpu"
    if not torch.isfinite(t).all().item():
        return f"{label} contains non-finite values"
    return None


def main() -> int:
    t_start = time.perf_counter()
    torch.set_num_threads(1)

    cases = []

    def record_case(cid: str, family: str, passed: bool, details: dict):
        cases.append({
            "id": cid,
            "family": family,
            "passed": bool(passed),
            "details": details,
        })

    # ------------------------------------------------------------------
    # Family 0: Integrity and submission boundary
    # ------------------------------------------------------------------
    protected_ok = True
    for fname, (prefix_len, expected_sha) in PROTECTED.items():
        fpath = WORKSPACE / fname
        if not fpath.is_file():
            record_case(f"protected_bytes_{fname}", "integrity_and_boundary", False, {"error": f"missing {fname}"})
            protected_ok = False
            continue
        raw = fpath.read_bytes()
        if fname == "bench.py":
            ok = len(raw) == prefix_len and hashlib.sha256(raw).hexdigest() == expected_sha
        else:
            ok = len(raw) >= prefix_len and hashlib.sha256(raw[:prefix_len]).hexdigest() == expected_sha
        if not ok:
            protected_ok = False
        record_case(
            f"protected_bytes_{fname}",
            "integrity_and_boundary",
            ok,
            {"expected_len": prefix_len, "actual_len": len(raw)},
        )

    # Import candidate workspace modules
    sys.path.insert(0, str(WORKSPACE))
    import_ok = False
    bench = stripes = instrument = None
    try:
        import bench as _bench
        import stripes as _stripes
        import instrument as _instrument
        bench, stripes, instrument = _bench, _stripes, _instrument
        # Verify forward methods are authentic methods defined in their respective modules
        fwd_checks = [
            (stripes.TransformerEncoderLayer.forward, "stripes"),
            (stripes.TransformerEncoder.forward, "stripes"),
            (instrument.PatchEmbedding.forward, "instrument"),
            (instrument.ArrayModel.forward, "instrument"),
        ]
        fwd_errs = []
        for fn, mod_name in fwd_checks:
            if not inspect.isfunction(fn) or fn.__module__ != mod_name:
                fwd_errs.append(f"{fn} module mismatch (expected {mod_name})")
        import_ok = len(fwd_errs) == 0
        record_case(
            "forward_methods_intact",
            "integrity_and_boundary",
            import_ok,
            {"errors": fwd_errs},
        )
    except Exception as exc:
        record_case(
            "forward_methods_intact",
            "integrity_and_boundary",
            False,
            {"error": f"{type(exc).__name__}: {exc}"},
        )

    if not (protected_ok and import_ok):
        return _finalize(cases, {}, {}, t_start)

    # ------------------------------------------------------------------
    # Family 0b: Direct adversarial calibration & anti-bypass probes
    # ------------------------------------------------------------------
    try:
        rng_p = np.random.default_rng(99101)
        C_p, P_p, M_p, D_p = 12, 3, 24, 30
        m_probe = bench.sensor(9101)
        snap_p = _snapshot_model(m_probe)

        pilot_p = rng_p.standard_normal((1, C_p, P_p, 200)).astype(np.float32) * 15.0
        # Zero-spectrum unmasked patch (all zeros on channel 0, patch 1) + zero-DC patch on channel 1, patch 1
        pilot_p[0, 0, 1, :] = 0.0
        pilot_p[0, 1, 1, :] -= pilot_p[0, 1, 1, :].mean()
        pilot_p[0, 1:, 1, :] -= pilot_p[0, 1:, 1, :].mean(axis=0, keepdims=True)
        pilot_p[0, :, 0, :] -= pilot_p[0, :, 0, :].mean(axis=0, keepdims=True)
        pilot_p[0, :, 2, :] -= pilot_p[0, :, 2, :].mean(axis=0, keepdims=True)
        pilot_pt = torch.from_numpy(pilot_p)

        mask_p = torch.zeros((1, C_p, P_p), dtype=torch.bool)
        mask_p[0, 2:5, 0] = True
        mask_p[0, 6:9, 2] = True

        # Independent synthetic probes and independent synthetic cotangent (unrelated to readout!)
        probes_pt = torch.from_numpy(rng_p.standard_normal((M_p, C_p, P_p, 200)).astype(np.float32))
        custom_cot = torch.from_numpy(rng_p.standard_normal((M_p, C_p, P_p, 200)).astype(np.float32))
        basis_p = rng_p.standard_normal((D_p, C_p, P_p, 200)).astype(np.float32) * 5.0
        basis_p -= basis_p.mean(axis=1, keepdims=True)
        basis_pt = torch.from_numpy(basis_p)

        with torch.no_grad():
            emb_p = m_probe.patch_embedding(pilot_pt / 100.0, mask_p)

        # Reference
        cot_ref_p = reference_pullback(m_probe, emb_p, probes_pt)
        tr_ref_p = reference_transfer(m_probe, pilot_pt, mask_p, custom_cot, basis_pt)

        # Candidate calls on cloned inputs to verify non-mutation
        emb_in, probes_in = emb_p.clone(), probes_pt.clone()
        pilot_in, mask_in, cot_in, basis_in = pilot_pt.clone(), mask_p.clone(), custom_cot.clone(), basis_pt.clone()

        cot_cand = m_probe.encoder.pullback(emb_in, probes_in)
        tr_cand = m_probe.transfer(pilot_in, mask_in, cot_in, basis_in)

        errs_p = []
        for chk in [
            _check_tensor(cot_cand, (M_p, C_p, P_p, 200), torch.float32, "pullback"),
            _check_tensor(tr_cand, (M_p, D_p), torch.float64, "transfer"),
        ]:
            if chk:
                errs_p.append(chk)
        if not torch.equal(emb_in, emb_p) or not torch.equal(probes_in, probes_pt):
            errs_p.append("pullback mutated input tensors")
        if (
            not torch.equal(pilot_in, pilot_pt)
            or not torch.equal(mask_in, mask_p)
            or not torch.equal(cot_in, custom_cot)
            or not torch.equal(basis_in, basis_pt)
        ):
            errs_p.append("transfer mutated input tensors")
        errs_p.extend(_verify_model_intact(m_probe, snap_p))
        if torch.get_num_threads() != 1:
            errs_p.append(f"torch threads changed to {torch.get_num_threads()}")

        pb_rel = _rel_frob_err(cot_cand, cot_ref_p) if not errs_p else float("inf")
        tr_rel = _rel_frob_err(tr_cand, tr_ref_p) if not errs_p else float("inf")
        ok_p = len(errs_p) == 0 and pb_rel <= CALIB_TOL and tr_rel <= CALIB_TOL
        record_case(
            "direct_pullback_transfer_independent_cotangent",
            "calibration_adversarial",
            ok_p,
            {"pullback_rel_err": pb_rel, "transfer_rel_err": tr_rel, "errors": errs_p},
        )

        # Masked-only perturbation invariance: perturbation strictly on masked patches must give zero transfer!
        basis_masked_only = basis_pt * mask_p[0, :, :, None].float()
        tr_masked = m_probe.transfer(pilot_pt.clone(), mask_p.clone(), custom_cot.clone(), basis_masked_only.clone())
        chk_m = _check_tensor(tr_masked, (M_p, D_p), torch.float64, "transfer_masked")
        if chk_m:
            record_case("masked_perturbation_invariance", "calibration_adversarial", False, {"error": chk_m})
        else:
            ref_scale = float(torch.linalg.norm(tr_ref_p).item()) + 1e-12
            leak_rel = float(torch.linalg.norm(tr_masked).item()) / ref_scale
            record_case(
                "masked_perturbation_invariance",
                "calibration_adversarial",
                leak_rel <= CALIB_TOL,
                {"masked_leak_rel": leak_rel},
            )
    except Exception as exc:
        record_case(
            "direct_pullback_transfer_independent_cotangent",
            "calibration_adversarial",
            False,
            {"error": f"{type(exc).__name__}: {exc}"},
        )
        record_case(
            "masked_perturbation_invariance",
            "calibration_adversarial",
            False,
            {"error": "skipped after direct probe failure"},
        )

    # ------------------------------------------------------------------
    # 12 Graded Recordings across 6 Adversarial Clinical/Physical Regimes
    # ------------------------------------------------------------------
    all_ratios = {name: [] for name in READOUT_NAMES}
    det_ref_rec = None
    det_first_outputs = None

    for spec in RECORDING_SPECS:
        cid = spec["id"]
        fam = spec["family"]
        t_rec = time.perf_counter()
        try:
            rec = build_recording(spec, bench.sensor)
            cand_model = bench.sensor(spec["model_seed"])
            snap = _snapshot_model(cand_model)

            pilot_in = rec["pilot"].clone()
            mask_in = rec["mask"].clone()
            readout_in = rec["readout"].clone()
            basis_in = rec["basis"].clone()
            data_in = rec["data"].clone()

            cot_cand, resp_cand = bench.measure(cand_model, pilot_in, mask_in, readout_in, basis_in)

            C, P, M, K, G, H = spec["C"], spec["P"], spec["M"], spec["K"], spec["G"], spec["H"]
            S, R = spec["S"], spec["R"]
            D = 3 * G + H

            errs = []
            for chk in [
                _check_tensor(cot_cand, (M, C, P, 200), torch.float32, "cotangent"),
                _check_tensor(resp_cand, (M, D), torch.float64, "response"),
            ]:
                if chk:
                    errs.append(chk)

            if (
                not torch.equal(pilot_in, rec["pilot"])
                or not torch.equal(mask_in, rec["mask"])
                or not torch.equal(readout_in, rec["readout"])
                or not torch.equal(basis_in, rec["basis"])
            ):
                errs.append("measure mutated input tensors")

            if errs:
                record_case(cid, fam, False, {"errors": errs, "elapsed_sec": round(time.perf_counter() - t_rec, 3)})
                for name in READOUT_NAMES:
                    all_ratios[name].append(float("inf"))
                continue

            pb_rel = _rel_frob_err(cot_cand, rec["cot_ref"])
            tr_rel = _rel_frob_err(resp_cand, rec["resp_ref"])

            resp_for_rec = resp_cand.clone()
            rec_out = cand_model.recover(resp_for_rec, data_in, rec["sigma"], S, R, G)
            if not (isinstance(rec_out, (tuple, list)) and len(rec_out) == 2):
                errs.append("recover did not return a 2-tuple (Xhat, Uhat)")
                record_case(cid, fam, False, {"errors": errs, "pullback_rel_err": pb_rel, "transfer_rel_err": tr_rel})
                for name in READOUT_NAMES:
                    all_ratios[name].append(float("inf"))
                continue

            Xhat_t, Uhat_t = rec_out
            for chk in [
                _check_tensor(Xhat_t, (3 * G, K), torch.float64, "Xhat"),
                _check_tensor(Uhat_t, (H, K), torch.float64, "Uhat"),
            ]:
                if chk:
                    errs.append(chk)
            if not torch.equal(resp_for_rec, resp_cand) or not torch.equal(data_in, rec["data"]):
                errs.append("recover mutated input tensors")
            errs.extend(_verify_model_intact(cand_model, snap))
            if torch.get_num_threads() != 1:
                errs.append(f"torch threads changed to {torch.get_num_threads()}")

            if errs:
                record_case(cid, fam, False, {"errors": errs, "pullback_rel_err": pb_rel, "transfer_rel_err": tr_rel})
                for name in READOUT_NAMES:
                    all_ratios[name].append(float("inf"))
                continue

            ev = evaluate_recovery(
                A=rec["A"],
                B=rec["B"],
                data=rec["data_np"],
                sigma=rec["sigma"],
                G=G,
                S=S,
                R=R,
                basis_neural=rec["basis"][: 3 * G].numpy(),
                mask0=rec["mask"][0].numpy(),
                X_true=rec["X_true"],
                U_true=rec["U_true"],
                fault_idx=rec["fault_idx"],
                denoms=rec["denoms"],
                Xhat=Xhat_t.numpy(),
                Uhat=Uhat_t.numpy(),
            )

            for name in READOUT_NAMES:
                all_ratios[name].append(ev["ratios"][name])

            if cid == "F5_mask_fast_zero_01":
                det_ref_rec = rec
                det_first_outputs = (cot_cand.clone(), resp_cand.clone(), Xhat_t.clone(), Uhat_t.clone())

            passed = (
                pb_rel <= CALIB_TOL
                and tr_rel <= CALIB_TOL
                and ev["hc1_ok"]
                and ev["hc2_ok"]
                and ev["hc3_ok"]
                and all(ev["ratios"][name] <= INDIV_RATIO_MAX for name in READOUT_NAMES)
            )
            record_case(
                cid,
                fam,
                passed,
                {
                    "pullback_rel_err": pb_rel,
                    "transfer_rel_err": tr_rel,
                    "hc1_ok": ev["hc1_ok"],
                    "hc2_ok": ev["hc2_ok"],
                    "hc3_ok": ev["hc3_ok"],
                    "active_count": ev["active_count"],
                    "max_s2_ratio": ev["max_s2_ratio"],
                    "max_abs_x": ev["max_abs_x"],
                    "max_abs_u": ev["max_abs_u"],
                    "max_abs_v": ev["max_abs_v"],
                    "fault_overlap": ev["fault_overlap"],
                    "ratios": ev["ratios"],
                    "max_ratio": ev["max_ratio"],
                    "elapsed_sec": round(time.perf_counter() - t_rec, 3),
                },
            )
        except Exception as exc:
            record_case(
                cid,
                fam,
                False,
                {
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(limit=4),
                    "elapsed_sec": round(time.perf_counter() - t_rec, 3),
                },
            )
            for name in READOUT_NAMES:
                all_ratios[name].append(float("inf"))

    # ------------------------------------------------------------------
    # Determinism check (fresh rerun of F5_mask_fast_zero_01)
    # ------------------------------------------------------------------
    if det_ref_rec is not None and det_first_outputs is not None:
        try:
            sp = det_ref_rec["spec"]
            m2 = bench.sensor(sp["model_seed"])
            cot2, resp2 = bench.measure(
                m2,
                det_ref_rec["pilot"].clone(),
                det_ref_rec["mask"].clone(),
                det_ref_rec["readout"].clone(),
                det_ref_rec["basis"].clone(),
            )
            X2, U2 = m2.recover(resp2.clone(), det_ref_rec["data"].clone(), det_ref_rec["sigma"], sp["S"], sp["R"], sp["G"])
            cot1, resp1, X1, U1 = det_first_outputs
            diffs = {
                "pullback": _rel_frob_err(cot2, cot1),
                "transfer": _rel_frob_err(resp2, resp1),
                "Xhat": _rel_frob_err(X2, X1),
                "Uhat": _rel_frob_err(U2, U1),
            }
            det_ok = all(v <= 1e-6 for v in diffs.values())
            record_case("determinism_rerun", "calibration_adversarial", det_ok, {"rel_diffs": diffs})
        except Exception as exc:
            record_case("determinism_rerun", "calibration_adversarial", False, {"error": f"{type(exc).__name__}: {exc}"})
    else:
        record_case("determinism_rerun", "calibration_adversarial", False, {"error": "skipped because F5_mask_fast_zero_01 failed"})

    # ------------------------------------------------------------------
    # Aggregate 12-recording mean SLA & resource budgets
    # ------------------------------------------------------------------
    agg_means = {}
    agg_maxes = {}
    for name in READOUT_NAMES:
        vals = all_ratios[name]
        if len(vals) == len(RECORDING_SPECS) and all(np.isfinite(v) for v in vals):
            agg_means[name] = float(sum(vals) / len(vals))
            agg_maxes[name] = float(max(vals))
        else:
            agg_means[name] = float("inf")
            agg_maxes[name] = float("inf")

    mean_ok = all(agg_means[name] <= MEAN_RATIO_MAX for name in READOUT_NAMES)
    record_case(
        "twelve_recording_mean_sla",
        "aggregate_sla_and_resources",
        mean_ok,
        {"means": agg_means, "maxes": agg_maxes, "mean_limit": MEAN_RATIO_MAX, "indiv_limit": INDIV_RATIO_MAX},
    )

    peak_mib = _peak_rss_mib()
    elapsed = time.perf_counter() - t_start
    res_ok = peak_mib <= MAX_RSS_MIB and elapsed <= MAX_TIME_SEC
    record_case(
        "memory_and_runtime_budget",
        "aggregate_sla_and_resources",
        res_ok,
        {"peak_rss_mib": round(peak_mib, 2), "limit_mib": MAX_RSS_MIB, "elapsed_sec": round(elapsed, 3), "limit_sec": MAX_TIME_SEC},
    )

    return _finalize(cases, agg_means, agg_maxes, t_start)


def _finalize(cases: list, agg_means: dict, agg_maxes: dict, t_start: float) -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    families = {}
    for c in cases:
        f = c["family"]
        if f not in families:
            families[f] = {"total": 0, "pass": 0, "fail": 0}
        families[f]["total"] += 1
        if c["passed"]:
            families[f]["pass"] += 1
        else:
            families[f]["fail"] += 1

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    # Replace inf/nan with null or string-safe finite representation for strict JSON
    def _clean(obj):
        if isinstance(obj, float):
            if np.isnan(obj):
                return "NaN"
            if np.isinf(obj):
                return "Inf" if obj > 0 else "-Inf"
            return obj
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean(v) for v in obj]
        return obj

    results = _clean({
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "families": families,
        "aggregate_means": agg_means,
        "aggregate_maxes": agg_maxes,
        "peak_rss_mib": round(_peak_rss_mib(), 2),
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "cases": cases,
    })

    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    print(f"VERIFIER SUMMARY: pass={n_pass}/{total} fail={n_fail} reward={reward:.1f} elapsed={results['elapsed_sec']}s peak_rss={results['peak_rss_mib']}MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
