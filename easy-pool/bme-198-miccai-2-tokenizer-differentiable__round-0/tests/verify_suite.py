"""Independent blind verifier for Compact CT Memory (bme-198-miccai-2-tokenizer-differentiable)."""

import json
import os
import pathlib
import resource
import sys
import time
import traceback

import torch

TESTS_DIR = pathlib.Path(__file__).resolve().parent
WORKSPACE_DIR = pathlib.Path("/workspace")
LOG_DIR = pathlib.Path("/logs/verifier")

sys.path.insert(0, str(TESTS_DIR))
sys.path.insert(0, str(WORKSPACE_DIR))

from reference_ops import (
    EXTENSION_MARKER,
    FROZEN_FILE_SHA256,
    FROZEN_PREFIX_SHA256,
    ref_dense_target,
    ref_pack,
    ref_response_autograd,
    ref_response_fast,
    sha256_bytes,
)
from clinical_phantoms import build_all_scans, build_boundary_scan_minimal

# Official CONTRACT.md limits (unrounded, inclusive <=)
LIMITS_POOLED = {
    "log_evidence": 0.00585,
    "location": 0.00730,
    "attenuation_windows": 0.00494,
    "query_sensitivity": 0.00645,
}
LIMITS_WORST = {
    "log_evidence": 0.00685,
    "location": 0.00803,
    "attenuation_windows": 0.00580,
    "query_sensitivity": 0.00728,
}

GRAD_ATOL = 2e-9
GRAD_RTOL = 2e-8
MAX_RAM_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB per CONTRACT.md
MAX_THREADS = 2


def get_peak_rss_bytes():
    """Return process peak RSS in bytes from /proc/self/status (VmHWM) or getrusage."""
    try:
        for line in pathlib.Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                kb = int(line.split()[1])
                return kb * 1024
    except Exception:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def check_tensor_contract(t, expected_shape, name, lo=None, hi=None):
    if not isinstance(t, torch.Tensor):
        return False, f"{name} is not a torch.Tensor (got {type(t).__name__})"
    if t.dtype != torch.float64:
        return False, f"{name} dtype is {t.dtype}, expected torch.float64"
    if t.device.type != "cpu":
        return False, f"{name} device is {t.device}, expected cpu"
    if t.is_sparse or t.layout != torch.strided:
        return False, f"{name} must be dense strided tensor"
    if tuple(t.shape) != tuple(expected_shape):
        return False, f"{name} shape is {tuple(t.shape)}, expected {tuple(expected_shape)}"
    if not torch.isfinite(t).all().item():
        return False, f"{name} contains non-finite values"
    if lo is not None and t.min().item() < lo:
        return False, f"{name} min={t.min().item():.6g} < {lo}"
    if hi is not None and t.max().item() > hi:
        return False, f"{name} max={t.max().item():.6g} > {hi}"
    return True, "ok"


def within_tol(cand, ref, atol=GRAD_ATOL, rtol=GRAD_RTOL):
    if cand is None:
        return False, float("inf"), "missing tensor/gradient"
    if not isinstance(cand, torch.Tensor):
        return False, float("inf"), f"not a tensor: {type(cand).__name__}"
    if cand.dtype != torch.float64 or cand.device.type != "cpu" or cand.layout != torch.strided:
        return False, float("inf"), f"wrong dtype/device/layout: {cand.dtype}/{cand.device}/{cand.layout}"
    if tuple(cand.shape) != tuple(ref.shape):
        return False, float("inf"), f"shape mismatch: {tuple(cand.shape)} vs {tuple(ref.shape)}"
    if not torch.isfinite(cand).all().item():
        return False, float("inf"), "non-finite entries"
    diff = (cand - ref).abs()
    bound = atol + rtol * ref.abs()
    excess = (diff - bound).max().item()
    max_rel = (diff / (atol + rtol * ref.abs())).max().item()
    if excess > 0.0:
        return False, max_rel, f"max_ratio={max_rel:.4g} (max_abs={diff.max().item():.4g})"
    return True, max_rel, "ok"


class ResultRecorder:
    def __init__(self):
        self.cases = []
        self.families = {}

    def record(self, family, case_id, passed, details=None):
        entry = {
            "family": family,
            "case": case_id,
            "passed": bool(passed),
            "details": details or {},
        }
        self.cases.append(entry)
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
        return bool(passed)

    def counts(self):
        total = len(self.cases)
        passed = sum(1 for c in self.cases if c["passed"])
        return {"total": total, "pass": passed, "fail": total - passed}


def check_autograd_case(candidate_response, x_in, q_in, g_in, f_in, m_in, seed):
    """Run independent second-order autograd check matching CONTRACT.md exactly."""
    gen = torch.Generator().manual_seed(seed)
    M = q_in.shape[0]
    cz = torch.randn((M,), generator=gen, dtype=torch.float64)
    cy = torch.randn((M, 8), generator=gen, dtype=torch.float64)
    cj = torch.randn((M, 8, 4), generator=gen, dtype=torch.float64)

    # Candidate forward + reverse pass
    x_c = x_in.detach().clone().requires_grad_(True)
    q_c = q_in.detach().clone().requires_grad_(True)
    g_c = g_in.detach().clone().requires_grad_(True)
    f_c = f_in.detach().clone().requires_grad_(True)
    m_c = m_in.detach().clone().requires_grad_(True)

    vals_c, prior_c = ref_pack(x_c, f_c, m_c, g_c)
    vals_snap = vals_c.detach().clone()
    q_snap = q_c.detach().clone()
    prior_snap = prior_c.detach().clone()

    out_c = candidate_response(vals_c, q_c, prior_c)
    if not (isinstance(out_c, tuple) and len(out_c) == 3):
        return False, {"error": f"response must return a 3-tuple, got {type(out_c).__name__}"}
    z_c, y_c, j_c = out_c

    # Check input immutability on response()
    if (
        not torch.equal(vals_c.detach(), vals_snap)
        or not torch.equal(q_c.detach(), q_snap)
        or not torch.equal(prior_c.detach(), prior_snap)
    ):
        return False, {"error": "response() mutated input tensors"}

    for nm, t, sh in (("z", z_c, (M,)), ("y", y_c, (M, 8)), ("j", j_c, (M, 8, 4))):
        ok, msg = check_tensor_contract(t, sh, nm)
        if not ok:
            return False, {"error": msg}

    scalar_c = (z_c * cz).sum() + (y_c * cy).sum() + (j_c * cj).sum()
    grads_c = torch.autograd.grad(
        scalar_c,
        (x_c, q_c, g_c, f_c, m_c),
        allow_unused=True,
    )

    # Independent reference forward + reverse pass
    x_r = x_in.detach().clone().requires_grad_(True)
    q_r = q_in.detach().clone().requires_grad_(True)
    g_r = g_in.detach().clone().requires_grad_(True)
    f_r = f_in.detach().clone().requires_grad_(True)
    m_r = m_in.detach().clone().requires_grad_(True)

    vals_r, prior_r = ref_pack(x_r, f_r, m_r, g_r)
    z_r, y_r, j_r = ref_response_autograd(vals_r, q_r, prior_r)
    scalar_r = (z_r * cz).sum() + (y_r * cy).sum() + (j_r * cj).sum()
    grads_r = torch.autograd.grad(
        scalar_r,
        (x_r, q_r, g_r, f_r, m_r),
        allow_unused=False,
    )

    checks = [
        ("z", z_c.detach(), z_r.detach()),
        ("y", y_c.detach(), y_r.detach()),
        ("j", j_c.detach(), j_r.detach()),
        ("grad_x", grads_c[0], grads_r[0]),
        ("grad_questions", grads_c[1], grads_r[1]),
        ("grad_gates", grads_c[2], grads_r[2]),
        ("grad_field", grads_c[3], grads_r[3]),
        ("grad_masses", grads_c[4], grads_r[4]),
    ]

    ratios = {}
    for label, cand_t, ref_t in checks:
        ok, ratio, msg = within_tol(cand_t, ref_t)
        ratios[label] = ratio
        if not ok:
            return False, {"failed_item": label, "message": msg, "max_ratios": ratios}

    # Check mathematical invariants on j: upper-left 4x4 block symmetric PSD
    j44 = j_c.detach()[:, :4, :4]
    sym_err = (j44 - j44.transpose(-1, -2)).abs().max().item()
    min_eig = torch.linalg.eigvalsh(0.5 * (j44 + j44.transpose(-1, -2))).min().item()
    if sym_err > 1e-10 or min_eig < -1e-10:
        return False, {"error": f"j[:,:4,:4] violated PSD/symmetry: sym_err={sym_err:.3e}, min_eig={min_eig:.3e}"}

    return True, {"max_ratio": max(ratios.values()), "sym_err": sym_err, "min_eig": min_eig}


def main():
    t_start = time.monotonic()
    torch.set_num_threads(MAX_THREADS)
    rec = ResultRecorder()
    summary = {}

    # ------------------------------------------------------------------
    # Family 1: Prefix integrity, frozen upstream files, & anti-bypass
    # ------------------------------------------------------------------
    fam1 = "integrity_anti_bypass"
    codec_dir = WORKSPACE_DIR / "codec"
    for fname, expected_hash in FROZEN_FILE_SHA256.items():
        fpath = codec_dir / fname
        if not fpath.is_file():
            rec.record(fam1, f"frozen_file_{fname}", False, {"error": "missing file"})
        else:
            actual = sha256_bytes(fpath.read_bytes())
            rec.record(
                fam1,
                f"frozen_file_{fname}",
                actual == expected_hash,
                {"expected": expected_hash, "actual": actual},
            )

    for fname, (pref_len, expected_hash) in FROZEN_PREFIX_SHA256.items():
        fpath = codec_dir / fname
        if not fpath.is_file():
            rec.record(fam1, f"frozen_prefix_{fname}", False, {"error": "missing file"})
            continue
        raw = fpath.read_bytes()
        has_marker = len(raw) >= pref_len and raw[:pref_len].endswith(EXTENSION_MARKER)
        actual = sha256_bytes(raw[:pref_len]) if len(raw) >= pref_len else ""
        # Require clean line break right after marker (if any bytes follow)
        clean_eol = (len(raw) == pref_len) or (raw[pref_len : pref_len + 1] in (b"\n", b"\r"))
        ok = has_marker and clean_eol and (actual == expected_hash)
        rec.record(
            fam1,
            f"frozen_prefix_{fname}",
            ok,
            {"expected": expected_hash, "actual": actual, "has_marker": has_marker, "clean_eol": clean_eol},
        )

    # Import candidate modules cleanly
    svr_mod = None
    tta_mod = None
    try:
        import codec.reader as ws_reader
        import codec.rma as ws_rma
        import codec.svr as svr_mod
        import codec.tta as tta_mod

        # Anti-bypass check: ensure upstream classes/functions were not monkey-patched on import
        intact = (
            hasattr(svr_mod, "calibrate")
            and callable(svr_mod.calibrate)
            and hasattr(tta_mod, "response")
            and callable(tta_mod.response)
            and ws_reader.pack.__module__ == "codec.reader"
            and ws_reader.read.__module__ == "codec.reader"
            and ws_rma.RelativeMultiheadAttention.__module__ == "codec.rma"
            and svr_mod.DifferentiableTokenSelection.__module__ == "codec.svr"
            and svr_mod.DynamicMultiScalePooling.__module__ == "codec.svr"
            and tta_mod.MultiHeadCrossAttention.__module__ == "codec.tta"
        )
        rec.record(fam1, "module_import_and_no_monkeypatch", intact, {})
    except Exception as exc:
        rec.record(fam1, "module_import_and_no_monkeypatch", False, {"error": str(exc)})

    if svr_mod is None or tta_mod is None or rec.families[fam1]["fail"] > 0:
        # Still try to run response/calibrate checks? If import failed, stop cleanly.
        if svr_mod is None or tta_mod is None:
            finalize(rec, summary, t_start)
            return

    # ------------------------------------------------------------------
    # Build all 12 scans across 6 clinical regimes using frozen ref_patches
    # ------------------------------------------------------------------
    scans = build_all_scans()
    calibrated = {}  # scan_name -> (field, masses)
    scan_errors = []

    # ------------------------------------------------------------------
    # Run all 12 scans through candidate svr.calibrate & evaluate per regime
    # ------------------------------------------------------------------
    for scan in scans:
        name = scan["name"]
        regime = scan["regime"]
        x = scan["x"]
        questions = scan["questions"]
        gates = scan["gates"]
        L = scan["L"]

        x_orig = x.clone()
        q_orig = questions.clone()
        g_orig = gates.clone()

        t0 = time.monotonic()
        try:
            out = svr_mod.calibrate(x, questions, gates, 24)
            dt = time.monotonic() - t0
            if not (isinstance(out, tuple) and len(out) == 2):
                rec.record(regime, f"{name}_calibrate", False, {"error": "calibrate did not return 2-tuple"})
                continue
            field, masses = out
            # Check immutability
            if not (torch.equal(x, x_orig) and torch.equal(questions, q_orig) and torch.equal(gates, g_orig)):
                rec.record(regime, f"{name}_calibrate", False, {"error": "calibrate mutated input tensors"})
                continue
            ok_f, msg_f = check_tensor_contract(field, (24, L), "field", -60.0, 60.0)
            ok_m, msg_m = check_tensor_contract(masses, (42,), "masses", -20.0, 20.0)
            if not (ok_f and ok_m):
                rec.record(regime, f"{name}_calibrate", False, {"field": msg_f, "masses": msg_m})
                continue

            field_det = field.detach().clone()
            masses_det = masses.detach().clone()
            calibrated[name] = (field_det, masses_det)

            # Evaluate compact response using independent frozen operators
            zt, yt, jt = ref_dense_target(x, questions)
            vals, prior = ref_pack(x, field_det, masses_det, gates)
            zc, yc, jc = ref_response_fast(vals, questions, prior)

            ez = (zc - zt).pow(2).mean().sqrt().item()
            eloc = (yc[:, :3] - yt[:, :3]).pow(2).mean().sqrt().item()
            eatt = (yc[:, 3:] - yt[:, 3:]).pow(2).mean().sqrt().item()
            ej = (jc - jt).pow(2).mean().sqrt().item()

            scan_err = {
                "scan": name,
                "regime": regime,
                "L": L,
                "M": scan["M"],
                "elapsed_sec": round(dt, 4),
                "log_evidence": ez,
                "location": eloc,
                "attenuation_windows": eatt,
                "query_sensitivity": ej,
            }
            scan_errors.append(scan_err)

            pass_worst = (
                ez <= LIMITS_WORST["log_evidence"]
                and eloc <= LIMITS_WORST["location"]
                and eatt <= LIMITS_WORST["attenuation_windows"]
                and ej <= LIMITS_WORST["query_sensitivity"]
            )
            rec.record(regime, f"{name}_sla", pass_worst, scan_err)
        except Exception as exc:
            rec.record(
                regime,
                f"{name}_calibrate",
                False,
                {"error": str(exc), "traceback": traceback.format_exc()[-800:]},
            )

    # ------------------------------------------------------------------
    # Family 2: Interface boundary, stateless determinism, threads & RAM
    # ------------------------------------------------------------------
    fam2 = "interface_determinism_resources"

    # Stateless determinism: re-run Scan 0 after running all 12 scans
    try:
        s0 = scans[0]
        if s0["name"] in calibrated:
            f_prev, m_prev = calibrated[s0["name"]]
            f_rep, m_rep = svr_mod.calibrate(s0["x"].clone(), s0["questions"].clone(), s0["gates"].clone(), 24)
            df = (f_rep.detach() - f_prev).abs().max().item()
            dm = (m_rep.detach() - m_prev).abs().max().item()
            rec.record(
                fam2,
                "stateless_determinism_repeat_scan0",
                df <= 1e-12 and dm <= 1e-12,
                {"max_diff_field": df, "max_diff_masses": dm},
            )
        else:
            rec.record(fam2, "stateless_determinism_repeat_scan0", False, {"error": "scan0 failed earlier"})
    except Exception as exc:
        rec.record(fam2, "stateless_determinism_repeat_scan0", False, {"error": str(exc)})

    # Minimal valid boundary scan: T=6, H=16, W=16, M=1
    try:
        xb, qb, gb = build_boundary_scan_minimal()
        fb, mb = svr_mod.calibrate(xb.clone(), qb.clone(), gb.clone(), 24)
        ok_f, msg_f = check_tensor_contract(fb, (24, 96), "field", -60.0, 60.0)
        ok_m, msg_m = check_tensor_contract(mb, (42,), "masses", -20.0, 20.0)
        rec.record(fam2, "boundary_minimal_scan_M1", ok_f and ok_m, {"field": msg_f, "masses": msg_m})
    except Exception as exc:
        rec.record(fam2, "boundary_minimal_scan_M1", False, {"error": str(exc)})

    # Thread & peak memory compliance
    cur_threads = torch.get_num_threads()
    rec.record(fam2, "cpu_thread_budget", cur_threads <= MAX_THREADS, {"torch_num_threads": cur_threads, "limit": MAX_THREADS})

    # ------------------------------------------------------------------
    # Family 3: Exact differentiable readout & 2nd-order autograd checks
    # ------------------------------------------------------------------
    fam3 = "differentiable_readout_autograd"

    # (a) Autograd on calibrated outputs from 4 diverse regimes
    for idx, scan_idx in enumerate((0, 3, 8, 11)):
        sc = scans[scan_idx]
        nm = sc["name"]
        if nm not in calibrated:
            rec.record(fam3, f"autograd_{nm}", False, {"error": "scan not calibrated"})
            continue
        f_cal, m_cal = calibrated[nm]
        try:
            ok, info = check_autograd_case(
                tta_mod.response, sc["x"], sc["questions"], sc["gates"], f_cal, m_cal, seed=7000 + idx
            )
            rec.record(fam3, f"autograd_{nm}", ok, info)
        except Exception as exc:
            rec.record(fam3, f"autograd_{nm}", False, {"error": str(exc), "traceback": traceback.format_exc()[-800:]})

    # (b) Unnormalized / independently scaled gates (catches accidental prior renormalization!)
    try:
        sc = scans[1]
        gen = torch.Generator().manual_seed(7101)
        f_test = (torch.randn((24, sc["L"]), generator=gen, dtype=torch.float64) * 3.0).clamp(-60.0, 60.0)
        m_test = (torch.randn((42,), generator=gen, dtype=torch.float64) * 2.0).clamp(-20.0, 20.0)
        # Deliberately non-unit-sum positive gates (testing independent gate leaf differentiation)
        g_unnorm = sc["gates"] * torch.tensor([1.7, 0.8, 1.3], dtype=torch.float64)
        ok, info = check_autograd_case(tta_mod.response, sc["x"], sc["questions"], g_unnorm, f_test, m_test, seed=7102)
        rec.record(fam3, "autograd_unnormalized_gates", ok, info)
    except Exception as exc:
        rec.record(fam3, "autograd_unnormalized_gates", False, {"error": str(exc)})

    # (c) Boundary M=1 + extreme |q|=5.0 + extreme field/mass logits (logsumexp numerical stability)
    try:
        xb, qb, gb = build_boundary_scan_minimal()
        gen = torch.Generator().manual_seed(7201)
        f_ext = (torch.randn((24, 96), generator=gen, dtype=torch.float64) * 25.0).clamp(-60.0, 60.0)
        m_ext = (torch.randn((42,), generator=gen, dtype=torch.float64) * 10.0).clamp(-20.0, 20.0)
        ok, info = check_autograd_case(tta_mod.response, xb, qb, gb, f_ext, m_ext, seed=7202)
        rec.record(fam3, "autograd_boundary_M1_extreme", ok, info)
    except Exception as exc:
        rec.record(fam3, "autograd_boundary_M1_extreme", False, {"error": str(exc)})

    # (d) Boundary M=128 max questions + extreme |q|=5.0 stability
    try:
        sc = scans[0]
        gen = torch.Generator().manual_seed(7301)
        q128 = (torch.randn((128, 4), generator=gen, dtype=torch.float64) * 3.0).clamp(-5.0, 5.0)
        q128[0] = torch.tensor([5.0, -5.0, 5.0, -5.0], dtype=torch.float64)
        g128 = torch.softmax(torch.randn((128, 3), generator=gen, dtype=torch.float64), dim=-1)
        f128 = (torch.randn((24, sc["L"]), generator=gen, dtype=torch.float64) * 12.0).clamp(-60.0, 60.0)
        m128 = (torch.randn((42,), generator=gen, dtype=torch.float64) * 8.0).clamp(-20.0, 20.0)
        ok, info = check_autograd_case(tta_mod.response, sc["x"], q128, g128, f128, m128, seed=7302)
        rec.record(fam3, "autograd_boundary_M128_stability", ok, info)
    except Exception as exc:
        rec.record(fam3, "autograd_boundary_M128_stability", False, {"error": str(exc)})

    # (e) Tied / degenerate zero logits & identical questions symmetry test
    try:
        sc = scans[0]
        q_tied = torch.tensor([[1.0, -0.5, 0.25, 1.5]] * 4, dtype=torch.float64)
        g_tied = torch.full((4, 3), 1.0 / 3.0, dtype=torch.float64)
        f_zero = torch.zeros((24, sc["L"]), dtype=torch.float64)
        m_zero = torch.zeros((42,), dtype=torch.float64)
        ok, info = check_autograd_case(tta_mod.response, sc["x"], q_tied, g_tied, f_zero, m_zero, seed=7402)
        rec.record(fam3, "autograd_tied_zero_logits", ok, info)
    except Exception as exc:
        rec.record(fam3, "autograd_tied_zero_logits", False, {"error": str(exc)})

    # ------------------------------------------------------------------
    # Family 10: Global pooled & worst SLA checks across all 12 scans
    # ------------------------------------------------------------------
    fam_sla = "global_pooled_and_worst_slas"
    if len(scan_errors) == 12:
        pooled = {}
        worst = {}
        headroom_pooled_pct = {}
        headroom_worst_pct = {}
        for metric in ("log_evidence", "location", "attenuation_windows", "query_sensitivity"):
            vals = [e[metric] for e in scan_errors]
            p_val = sum(vals) / 12.0
            w_val = max(vals)
            pooled[metric] = p_val
            worst[metric] = w_val
            headroom_pooled_pct[metric] = (1.0 - p_val / LIMITS_POOLED[metric]) * 100.0
            headroom_worst_pct[metric] = (1.0 - w_val / LIMITS_WORST[metric]) * 100.0

            rec.record(
                fam_sla,
                f"pooled_{metric}",
                p_val <= LIMITS_POOLED[metric],
                {"value": p_val, "limit": LIMITS_POOLED[metric], "headroom_pct": round(headroom_pooled_pct[metric], 2)},
            )
            rec.record(
                fam_sla,
                f"worst_{metric}",
                w_val <= LIMITS_WORST[metric],
                {"value": w_val, "limit": LIMITS_WORST[metric], "headroom_pct": round(headroom_worst_pct[metric], 2)},
            )
        summary["pooled"] = pooled
        summary["worst"] = worst
        summary["headroom_pooled_pct"] = headroom_pooled_pct
        summary["headroom_worst_pct"] = headroom_worst_pct
        summary["scans"] = scan_errors
    else:
        for metric in ("log_evidence", "location", "attenuation_windows", "query_sensitivity"):
            rec.record(fam_sla, f"pooled_{metric}", False, {"error": f"only {len(scan_errors)}/12 scans completed"})
            rec.record(fam_sla, f"worst_{metric}", False, {"error": f"only {len(scan_errors)}/12 scans completed"})

    # Final peak RSS check (after full suite execution)
    peak_rss = get_peak_rss_bytes()
    rec.record(
        fam2,
        "peak_memory_budget",
        peak_rss <= MAX_RAM_BYTES,
        {"peak_rss_mib": round(peak_rss / (1024 * 1024), 2), "limit_mib": 3072.0},
    )

    finalize(rec, summary, t_start)


def finalize(rec, summary, t_start):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    elapsed = round(time.monotonic() - t_start, 3)
    counts = rec.counts()
    reward = 1.0 if (counts["total"] > 0 and counts["fail"] == 0) else 0.0
    summary["elapsed_sec"] = elapsed
    summary["peak_rss_mib"] = round(get_peak_rss_bytes() / (1024 * 1024), 2)
    summary["reward"] = reward

    payload = {
        "counts": counts,
        "families": rec.families,
        "cases": rec.cases,
        "summary": summary,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text(f"{reward}\n")

    print(f"VERIFIER SUMMARY: pass={counts['pass']}/{counts['total']} fail={counts['fail']} reward={reward} elapsed={elapsed}s peak_rss={summary['peak_rss_mib']}MiB")
    if "pooled" in summary:
        for m in ("log_evidence", "location", "attenuation_windows", "query_sensitivity"):
            print(
                f"  {m:20s}: pooled={summary['pooled'][m]:.5f} (lim {LIMITS_POOLED[m]:.5f}, {summary['headroom_pooled_pct'][m]:+.1f}%) | "
                f"worst={summary['worst'][m]:.5f} (lim {LIMITS_WORST[m]:.5f}, {summary['headroom_worst_pct'][m]:+.1f}%)"
            )


if __name__ == "__main__":
    main()
