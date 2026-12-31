"""Round two verifier harness for the compact multiphase CT memory codec."""
import json
import os
import resource
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TORCH_NUM_THREADS", "2")

import numpy as np
import torch

torch.set_num_threads(2)

TESTS_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

sys.path.insert(0, str(TESTS_DIR))
sys.path.insert(0, str(WORKSPACE_DIR))

from hidden_reference import (
    CONSERVATION_TOL,
    INTERLEAVE_TOL,
    PSD_ASYM_TOL,
    PSD_EIG_TOL,
    QUALITY_LIMITS,
    check_close_contract,
    check_psd_matrix_batch,
    check_tensor_contract,
    check_workspace_file_integrity,
    compute_study_quality_metrics,
    ref_dense_target,
    ref_patches,
    ref_response,
    ref_series_pack,
)
from hidden_phantoms import (
    REGIME_SPECS,
    build_min_size_interface_case,
    build_readout_autograd_cases,
    build_scored_study,
)

RSS_LIMIT_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB


def get_peak_rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


class VerifierRecorder:
    def __init__(self):
        self.cases = []
        self.families = {}

    def record(self, family: str, name: str, passed: bool, detail: str = "", metrics=None):
        entry = {
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": detail,
        }
        if metrics is not None:
            entry["metrics"] = metrics
        self.cases.append(entry)
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    def summary(self):
        total = len(self.cases)
        passed = sum(1 for c in self.cases if c["passed"])
        failed = total - passed
        return {
            "counts": {"total": total, "pass": passed, "fail": failed},
            "families": self.families,
            "cases": self.cases,
        }


def run_all():
    t_start = time.perf_counter()
    rec = VerifierRecorder()
    extra_metrics = {}

    # 1. File integrity & upstream anti-bypass checks
    file_errs = check_workspace_file_integrity(WORKSPACE_DIR)
    rec.record(
        "upstream_integrity",
        "immutable_files_and_prefixes",
        len(file_errs) == 0,
        "; ".join(file_errs) if file_errs else "all immutable files and extension prefixes intact",
    )

    # Import candidate modules cleanly and snapshot fixed operator identities
    try:
        import codec.rma as rma_mod
        import codec.reader as reader_mod
        import codec.svr as svr_mod
        import codec.tta as tta_mod

        calibrate_fn = svr_mod.calibrate
        response_fn = tta_mod.response
        snapshot_ids = {
            "patches": reader_mod.patches.__code__,
            "pack": reader_mod.pack.__code__,
            "read": reader_mod.read.__code__,
            "series_pack": reader_mod.series_pack.__code__,
            "peak_hold": reader_mod.peak_hold.__code__,
            "rma_fwd": rma_mod.RelativeMultiheadAttention.forward.__code__,
            "stal_fwd": svr_mod.SpatioTemporalAttentionLayer.forward.__code__,
            "stss_fwd": svr_mod.SpatioTemporalSignificanceScoring.forward.__code__,
            "dts_fwd": svr_mod.DifferentiableTokenSelection.forward.__code__,
            "dmsp_fwd": svr_mod.DynamicMultiScalePooling.forward.__code__,
            "mhca_fwd": tta_mod.MultiHeadCrossAttention.forward.__code__,
        }
        rec.record("upstream_integrity", "module_import", True, "imported codec.svr.calibrate and codec.tta.response")
    except Exception as exc:
        rec.record("upstream_integrity", "module_import", False, f"import error: {exc}\n{traceback.format_exc()}")
        return rec, extra_metrics, time.perf_counter() - t_start

    # Anti-shadowing check: ensure upstream classes were not redefined below extension marker
    try:
        shadow_errs = []
        svr_lines = (WORKSPACE_DIR / "codec" / "svr.py").read_text(encoding="utf-8").splitlines()
        tta_lines = (WORKSPACE_DIR / "codec" / "tta.py").read_text(encoding="utf-8").splitlines()
        svr_marker_line = next(i + 1 for i, ln in enumerate(svr_lines) if ln == "# === Extension point ===")
        tta_marker_line = next(i + 1 for i, ln in enumerate(tta_lines) if ln == "# === Extension point ===")
        for cls_name, cls_obj, mod_name, max_line in [
            ("RelativeMultiheadAttention", rma_mod.RelativeMultiheadAttention, "codec.rma", None),
            ("SpatioTemporalAttentionLayer", svr_mod.SpatioTemporalAttentionLayer, "codec.svr", svr_marker_line),
            ("SpatioTemporalSignificanceScoring", svr_mod.SpatioTemporalSignificanceScoring, "codec.svr", svr_marker_line),
            ("DifferentiableTokenSelection", svr_mod.DifferentiableTokenSelection, "codec.svr", svr_marker_line),
            ("DynamicMultiScalePooling", svr_mod.DynamicMultiScalePooling, "codec.svr", svr_marker_line),
            ("MultiHeadCrossAttention", tta_mod.MultiHeadCrossAttention, "codec.tta", tta_marker_line),
        ]:
            if getattr(cls_obj, "__module__", None) != mod_name:
                shadow_errs.append(f"{cls_name} __module__={getattr(cls_obj, '__module__', None)} != {mod_name}")
            fwd_line = cls_obj.forward.__code__.co_firstlineno
            if max_line is not None and fwd_line >= max_line:
                shadow_errs.append(f"{cls_name}.forward redefined at line {fwd_line} >= marker line {max_line}")
        rec.record(
            "upstream_integrity",
            "no_class_shadowing",
            len(shadow_errs) == 0,
            "; ".join(shadow_errs) if shadow_errs else "all upstream operator classes originate above extension markers",
        )
    except Exception as exc:
        rec.record("upstream_integrity", "no_class_shadowing", False, f"exception: {exc}")

    # Cross-check untouched codec.reader.patches, series_pack, and read against independent references
    try:
        torch.manual_seed(1234)
        hu_chk = torch.randn(6, 16, 16, dtype=torch.float64) * 200.0
        sp_chk = (2.5, 220.0 / 15.0, 260.0 / 15.0)
        p_ws = reader_mod.patches(hu_chk, sp_chk)
        p_ref = ref_patches(hu_chk, sp_chk)
        diff_p = (p_ws - p_ref).abs().max().item()
        rec.record(
            "upstream_integrity",
            "reader_patches_parity",
            diff_p <= 1e-12,
            f"max_abs_diff={diff_p:.3e}",
            {"max_abs_diff": diff_p},
        )
        x_chk = p_ref.repeat(1, 4, 1, 1)
        f_chk = torch.randn(24, 4 * 96, dtype=torch.float64)
        m_chk = torch.randn(42, dtype=torch.float64)
        g_chk = torch.softmax(torch.randn(4, 3, dtype=torch.float64), dim=-1)
        q_chk = torch.randn(4, 4, dtype=torch.float64)
        with torch.no_grad():
            v_ws, pr_ws = reader_mod.series_pack(x_chk, f_chk, m_chk, g_chk)
            v_rf, pr_rf, _, _ = ref_series_pack(x_chk, f_chk, m_chk, g_chk)
            z_ws, y_ws, _ = reader_mod.read(v_ws[:1], q_chk, pr_ws)
            z_rf, y_rf, _ = ref_response(v_rf[:1], q_chk, pr_rf)
        diff_sp = max(
            (v_ws - v_rf).abs().max().item(),
            (pr_ws - pr_rf).abs().max().item(),
            (z_ws - z_rf).abs().max().item(),
            (y_ws - y_rf).abs().max().item(),
        )
        rec.record(
            "upstream_integrity",
            "reader_pack_read_parity",
            diff_sp <= 1e-12,
            f"max_abs_diff={diff_sp:.3e}",
            {"max_abs_diff": diff_sp},
        )
    except Exception as exc:
        rec.record("upstream_integrity", "reader_patches_parity", False, f"exception: {exc}")

    # 2. Minimum-size identical-phase interface case
    try:
        min_case = build_min_size_interface_case()
        x_in = min_case["x"].clone()
        q_in = min_case["questions"].clone()
        g_in = min_case["gates"].clone()
        out = calibrate_fn(x_in, q_in, g_in, min_case["slots"])
        errs = []
        if type(out) is not tuple or len(out) != 2:
            errs.append(f"calibrate must return ordinary tuple of len 2, got {type(out).__name__}")
        else:
            field, masses = out
            P_min = min_case["T"] * (min_case["H"] // 4) * (min_case["W"] // 4)
            errs.extend(check_tensor_contract(field, (24, 4 * P_min), "field", lo=-60.0, hi=60.0))
            errs.extend(check_tensor_contract(masses, (42,), "masses", lo=-20.0, hi=20.0))
            if not (torch.equal(x_in, min_case["x"]) and torch.equal(q_in, min_case["questions"]) and torch.equal(g_in, min_case["gates"])):
                errs.append("calibrate mutated input tensors")
            if not errs:
                v_em, prior, _, _ = ref_series_pack(x_in, field, masses, g_in)
                v0 = v_em[:1].clone()
                q0 = q_in.clone()
                pr0 = prior.clone()
                r_out = response_fn(v0, q0, pr0)
                if type(r_out) is not tuple or len(r_out) != 3:
                    errs.append(f"response must return ordinary tuple of len 3, got {type(r_out).__name__}")
                else:
                    z, y, j = r_out
                    errs.extend(check_tensor_contract(z, (1,), "z"))
                    errs.extend(check_tensor_contract(y, (1, 8), "y"))
                    errs.extend(check_tensor_contract(j, (1, 8, 4), "j"))
                    if not (torch.equal(v0, v_em[:1]) and torch.equal(q0, q_in) and torch.equal(pr0, prior)):
                        errs.append("response mutated input tensors")
                    if not errs:
                        asym, min_eig = check_psd_matrix_batch(j)
                        if asym > PSD_ASYM_TOL or min_eig < PSD_EIG_TOL:
                            errs.append(f"PSD violation: asym={asym:.3e}, min_eig={min_eig:.3e}")
        rec.record(
            "interface_and_determinism",
            "min_size_interface_case",
            len(errs) == 0,
            "; ".join(errs) if errs else "min-size identical-phase interface & readout passed",
        )
    except Exception as exc:
        rec.record("interface_and_determinism", "min_size_interface_case", False, f"exception: {exc}\n{traceback.format_exc()}")

    # 3. Differentiable readout & reverse-autograd suite (7 adversarial cases)
    readout_cases = build_readout_autograd_cases()
    for rcase in readout_cases:
        cname = rcase["name"]
        try:
            # Candidate forward + backward through fixed codec.reader.series_pack + codec.tta.response
            x_c = rcase["x"].detach().clone().requires_grad_(True)
            q_c = rcase["questions"].detach().clone().requires_grad_(True)
            g_c = rcase["gates"].detach().clone().requires_grad_(True)
            f_c = rcase["field"].detach().clone().requires_grad_(True)
            m_c = rcase["masses"].detach().clone().requires_grad_(True)

            v_c, pr_c = reader_mod.series_pack(x_c, f_c, m_c, g_c)
            cz, cy, cj = rcase["cz"], rcase["cy"], rcase["cj"]
            zc_list, yc_list, jc_list = [], [], []
            errs = []
            M = q_c.shape[0]
            for p in range(4):
                vp_in = v_c[p : p + 1]
                saved_v, saved_prior = vp_in.detach().clone(), pr_c.detach().clone()
                out_p = response_fn(vp_in, q_c, pr_c)
                if not torch.equal(vp_in,saved_v) or not torch.equal(pr_c,saved_prior):
                    errs.append("readout input mutation")
                if type(out_p) is not tuple or len(out_p) != 3:
                    errs.append(f"phase {p}: expected tuple of len 3, got {type(out_p).__name__}")
                    break
                zp, yp, jp = out_p
                errs.extend(check_tensor_contract(zp, (M,), f"z[p={p}]"))
                errs.extend(check_tensor_contract(yp, (M, 8), f"y[p={p}]"))
                errs.extend(check_tensor_contract(jp, (M, 8, 4), f"j[p={p}]"))
                if errs:
                    break
                asym, min_eig = check_psd_matrix_batch(jp.detach())
                if asym > PSD_ASYM_TOL or min_eig < PSD_EIG_TOL:
                    errs.append(f"phase {p}: PSD fail asym={asym:.3e}, min_eig={min_eig:.3e}")
                # Check agreement with reader.read on detached values
                with torch.no_grad():
                    zr_rd, yr_rd, _ = reader_mod.read(vp_in.detach(), q_c.detach(), pr_c.detach())
                    ok_zr, _, max_zr = check_close_contract(zp.detach(), zr_rd)
                    ok_yr, _, max_yr = check_close_contract(yp.detach(), yr_rd)
                    if not ok_zr:
                        errs.append(f"phase {p}: z vs reader.read diff={max_zr:.3e}")
                    if not ok_yr:
                        errs.append(f"phase {p}: y vs reader.read diff={max_yr:.3e}")
                zc_list.append(zp)
                yc_list.append(yp)
                jc_list.append(jp)

            if not errs:
                zc_all = torch.stack(zc_list, dim=0)
                yc_all = torch.stack(yc_list, dim=0)
                jc_all = torch.stack(jc_list, dim=0)
                loss_c = (cz * zc_all).sum() + (cy * yc_all).sum() + (cj * jc_all).sum()
                loss_c.backward()

                # Independent reference forward + backward through ref_series_pack + ref_response
                x_r = rcase["x"].detach().clone().requires_grad_(True)
                q_r = rcase["questions"].detach().clone().requires_grad_(True)
                g_r = rcase["gates"].detach().clone().requires_grad_(True)
                f_r = rcase["field"].detach().clone().requires_grad_(True)
                m_r = rcase["masses"].detach().clone().requires_grad_(True)
                v_r, pr_r, _, _ = ref_series_pack(x_r, f_r, m_r, g_r)
                zr_list, yr_list, jr_list = [], [], []
                for p in range(4):
                    zp, yp, jp = ref_response(v_r[p : p + 1], q_r, pr_r)
                    zr_list.append(zp)
                    yr_list.append(yp)
                    jr_list.append(jp)
                zr_all = torch.stack(zr_list, dim=0)
                yr_all = torch.stack(yr_list, dim=0)
                jr_all = torch.stack(jr_list, dim=0)
                loss_r = (cz * zr_all).sum() + (cy * yr_all).sum() + (cj * jr_all).sum()
                loss_r.backward()

                # Compare 3 forward outputs and all 5 leaf gradients
                checks = [
                    ("z", zc_all.detach(), zr_all.detach()),
                    ("y", yc_all.detach(), yr_all.detach()),
                    ("j", jc_all.detach(), jr_all.detach()),
                    ("grad_x", x_c.grad, x_r.grad),
                    ("grad_questions", q_c.grad, q_r.grad),
                    ("grad_gates", g_c.grad, g_r.grad),
                    ("grad_field", f_c.grad, f_r.grad),
                    ("grad_masses", m_c.grad, m_r.grad),
                ]
                worst_ratio = 0.0
                for label, act, ref in checks:
                    if act is None:
                        errs.append(f"{label}: missing gradient (None)")
                        continue
                    if not torch.isfinite(act).all().item():
                        errs.append(f"{label}: non-finite values")
                        continue
                    ok, ratio, max_abs = check_close_contract(act, ref)
                    worst_ratio = max(worst_ratio, ratio)
                    if not ok:
                        errs.append(f"{label}: failed tol (max_ratio={ratio:.3f}, max_abs={max_abs:.3e})")

                # Also verify input preservation on detached values
                if not (
                    torch.equal(x_c.detach(), rcase["x"])
                    and torch.equal(q_c.detach(), rcase["questions"])
                    and torch.equal(g_c.detach(), rcase["gates"])
                    and torch.equal(f_c.detach(), rcase["field"])
                    and torch.equal(m_c.detach(), rcase["masses"])
                ):
                    errs.append("input leaf tensor mutated in-place during readout/backward")

                rec.record(
                    "differentiable_readout",
                    cname,
                    len(errs) == 0,
                    "; ".join(errs) if errs else f"outputs and all 5 gradients match (worst_tol_ratio={worst_ratio:.3e})",
                    {"worst_tol_ratio": worst_ratio},
                )
            else:
                rec.record("differentiable_readout", cname, False, "; ".join(errs))
        except Exception as exc:
            rec.record("differentiable_readout", cname, False, f"exception: {exc}\n{traceback.format_exc()}")

    # 4. Scored 12 studies across 6 clinical regimes + conservation + interleaved repeat
    studies = [build_scored_study(reg, var, seed) for reg, var, seed in REGIME_SPECS]
    study_results = {}
    regime_errors = {}
    all_study_metrics = []
    first_study_out = None

    for idx, study in enumerate(studies):
        print("Scoring",study["id"],round(time.perf_counter()-t_start,2),flush=True)
        sid = study["id"]
        reg = study["regime"]
        dims = study["dims"]
        try:
            x_in = study["x"].clone()
            q_in = study["questions"].clone()
            g_in = study["gates"].clone()
            t0 = time.perf_counter()
            out = calibrate_fn(x_in, q_in, g_in, study["slots"])
            dt = time.perf_counter() - t0

            errs = []
            if type(out) is not tuple or len(out) != 2:
                errs.append(f"calibrate returned {type(out).__name__}, expected tuple(2)")
            else:
                field, masses = out
                errs.extend(check_tensor_contract(field, (24, 4 * dims["P"]), "field", lo=-60.0, hi=60.0))
                errs.extend(check_tensor_contract(masses, (42,), "masses", lo=-20.0, hi=20.0))
                if not (
                    torch.equal(x_in, study["x"])
                    and torch.equal(q_in, study["questions"])
                    and torch.equal(g_in, study["gates"])
                ):
                    errs.append("calibrate mutated input tensors")

            if errs:
                rec.record("conservation", f"{sid}_conservation", False, "; ".join(errs))
                rec.record(f"regime_{reg}", sid, False, "; ".join(errs))
                continue

            if idx == 0:
                first_study_out = (field.detach().clone(), masses.detach().clone())

            # Evaluate metrics & conservation using independent fixed reference operators
            with torch.no_grad():
                metrics, cons_errs, emitted, prior = compute_study_quality_metrics(
                    study["x"], study["questions"], study["gates"], field, masses
                )
                # Also verify candidate tta.response agrees on phase 1 of this scored study
                inputs = emitted[1:2], study["questions"], prior
                copies = tuple(t.clone() for t in inputs)
                result = response_fn(*copies)
                if type(result) is not tuple or len(result)!=3:
                    raise ValueError("expected ordinary triple")
                if any(not torch.equal(src,dst) for src,dst in zip(inputs,copies)):
                    errs.append("readout input mutation")
                zp_c, yp_c, jp_c = result
                M = dims["M"]
                for val,shape,label in zip(result,[(M,),(M,8),(M,8,4)],("z","y","j")):
                    errs.extend(check_tensor_contract(val,shape,label))
                if not errs:
                    asym, eig = check_psd_matrix_batch(jp_c)
                    if asym > PSD_ASYM_TOL or eig < PSD_EIG_TOL:
                        errs.append("scored PSD violation")
                    zp_r, yp_r, jp_r = ref_response(emitted[1:2], study["questions"], prior)
                    ok_z, _, _ = check_close_contract(zp_c, zp_r)
                    ok_y, _, _ = check_close_contract(yp_c, yp_r)
                    ok_j, _, _ = check_close_contract(jp_c, jp_r)
                    if not (ok_z and ok_y and ok_j):
                        errs.append("tta.response disagreed with reference on scored study phase 1")

            max_cons = max(cons_errs.values())
            cons_ok = max_cons <= CONSERVATION_TOL
            rec.record(
                "conservation",
                f"{sid}_conservation",
                cons_ok,
                f"max_cons_err={max_cons:.3e} (tol={CONSERVATION_TOL:.1e})",
                {"max_cons_err": max_cons, "details": cons_errs},
            )

            worst_fails = []
            for mkey, lims in QUALITY_LIMITS.items():
                if metrics[mkey] > lims["worst"]:
                    worst_fails.append(f"{mkey}={metrics[mkey]:.5f}>{lims['worst']:.5f}")
            if errs:
                worst_fails.extend(errs)

            study_ok = len(worst_fails) == 0
            rec.record(
                f"regime_{reg}",
                sid,
                study_ok,
                "; ".join(worst_fails) if worst_fails else f"all 5 worst limits met in {dt:.2f}s",
                {"elapsed_sec": round(dt, 4), "dims": dims, **metrics},
            )
            study_results[sid] = metrics
            all_study_metrics.append(metrics)
            regime_errors.setdefault(reg, []).append(metrics)
        except Exception as exc:
            rec.record("conservation", f"{sid}_conservation", False, f"exception: {exc}")
            rec.record(f"regime_{reg}", sid, False, f"exception: {exc}\n{traceback.format_exc()}")

    # 5. Interleaved repeat determinism check (Study 0 already ran, then 11 other studies ran, now rerun Study 0 with scrambled global RNG!)
    try:
        if first_study_out is None:
            rec.record("interface_and_determinism", "interleaved_repeat", False, "initial study 0 failed")
        else:
            torch.manual_seed(987654321)
            np.random.seed(987654321)
            s0 = studies[0]
            args = (s0["x"],s0["questions"],s0["gates"])
            copies = tuple(t.clone() for t in args)
            out2 = calibrate_fn(*copies, s0["slots"])
            if any(not torch.equal(src,dst) for src,dst in zip(args,copies)):
                raise ValueError("mutation on repeat")
            if type(out2) is not tuple or len(out2) != 2:
                rec.record("interface_and_determinism", "interleaved_repeat", False, "invalid tuple on repeat")
            else:
                f2, m2 = out2
                if (check_tensor_contract(f2,first_study_out[0].shape,"field",-60.,60.)
                    or check_tensor_contract(m2,(42,),"masses",-20.,20.)):
                    raise ValueError("invalid repeat outputs")
                df = (f2 - first_study_out[0]).abs().max().item()
                dm = (m2 - first_study_out[1]).abs().max().item()
                ok = df <= INTERLEAVE_TOL and dm <= INTERLEAVE_TOL
                rec.record(
                    "interface_and_determinism",
                    "interleaved_repeat",
                    ok,
                    f"max_field_diff={df:.3e}, max_masses_diff={dm:.3e} (tol={INTERLEAVE_TOL:.1e})",
                    {"max_field_diff": df, "max_masses_diff": dm},
                )
    except Exception as exc:
        rec.record("interface_and_determinism", "interleaved_repeat", False, f"exception: {exc}")

    # 6. Pooled quality limits across all 12 studies (requires all 12 studies evaluated)
    pooled_summary = {}
    worst_summary = {}
    if len(all_study_metrics) == 12:
        for mkey, lims in QUALITY_LIMITS.items():
            vals = [m[mkey] for m in all_study_metrics]
            pooled_val = float(sum(vals) / 12.0)
            worst_val = float(max(vals))
            pooled_summary[mkey] = pooled_val
            worst_summary[mkey] = worst_val
            pooled_ok = pooled_val <= lims["pooled"]
            rec.record(
                "pooled_quality",
                f"pooled_{mkey}",
                pooled_ok,
                f"pooled={pooled_val:.5f} <= {lims['pooled']:.5f} (headroom={(1.0 - pooled_val/lims['pooled'])*100:.1f}%)",
                {"pooled": pooled_val, "limit": lims["pooled"], "worst": worst_val, "worst_limit": lims["worst"]},
            )
    else:
        for mkey in QUALITY_LIMITS:
            rec.record("pooled_quality", f"pooled_{mkey}", False, f"only {len(all_study_metrics)}/12 studies completed")

    # 7. Post-execution anti-monkeypatch check & resource budget (<= 3 GiB RSS)
    try:
        post_ids = {
            "patches": reader_mod.patches.__code__,
            "pack": reader_mod.pack.__code__,
            "read": reader_mod.read.__code__,
            "series_pack": reader_mod.series_pack.__code__,
            "peak_hold": reader_mod.peak_hold.__code__,
            "rma_fwd": rma_mod.RelativeMultiheadAttention.forward.__code__,
            "stal_fwd": svr_mod.SpatioTemporalAttentionLayer.forward.__code__,
            "stss_fwd": svr_mod.SpatioTemporalSignificanceScoring.forward.__code__,
            "dts_fwd": svr_mod.DifferentiableTokenSelection.forward.__code__,
            "dmsp_fwd": svr_mod.DynamicMultiScalePooling.forward.__code__,
            "mhca_fwd": tta_mod.MultiHeadCrossAttention.forward.__code__,
        }
        tampered = [k for k in snapshot_ids if snapshot_ids[k] is not post_ids[k]]
        rec.record(
            "upstream_integrity",
            "no_runtime_monkeypatch",
            len(tampered) == 0,
            f"tampered operators: {tampered}" if tampered else "fixed operators unmodified at runtime",
        )
    except Exception as exc:
        rec.record("upstream_integrity", "no_runtime_monkeypatch", False, f"exception: {exc}")

    peak_rss = get_peak_rss_bytes()
    rec.record(
        "resource_budget",
        "peak_rss_under_3gib",
        peak_rss <= RSS_LIMIT_BYTES,
        f"peak_rss={peak_rss / (1024**2):.1f} MiB (limit=3072.0 MiB)",
        {"peak_rss_bytes": peak_rss, "limit_bytes": RSS_LIMIT_BYTES},
    )

    elapsed = time.perf_counter() - t_start
    extra_metrics = {
        "elapsed_sec": round(elapsed, 3),
        "peak_rss_mib": round(peak_rss / (1024**2), 2),
        "pooled": pooled_summary,
        "worst": worst_summary,
        "limits": QUALITY_LIMITS,
    }
    return rec, extra_metrics, elapsed


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    rec, extra_metrics, elapsed = run_all()
    payload = rec.summary()
    payload["summary_metrics"] = extra_metrics

    reward = 1.0 if (payload["counts"]["total"] > 0 and payload["counts"]["fail"] == 0) else 0.0
    payload["reward"] = reward

    (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")

    print(
        f"VERIFIER DONE: reward={reward:.1f} pass={payload['counts']['pass']}/{payload['counts']['total']} "
        f"elapsed={elapsed:.2f}s peak_rss={extra_metrics.get('peak_rss_mib', 0):.1f}MiB"
    )
    if extra_metrics.get("pooled"):
        for k, lims in QUALITY_LIMITS.items():
            p = extra_metrics["pooled"][k]
            w = extra_metrics["worst"][k]
            print(
                f"  {k:20s}: pooled={p:.5f}/{lims['pooled']:.5f} "
                f"({(1 - p/lims['pooled'])*100:+.1f}%) | "
                f"worst={w:.5f}/{lims['worst']:.5f} ({(1 - w/lims['worst'])*100:+.1f}%)"
            )
    if payload["counts"]["fail"] > 0:
        print("FAILED CASES:")
        for c in payload["cases"]:
            if not c["passed"]:
                print(f"  [{c['family']}] {c['name']}: {c['detail']}")


if __name__ == "__main__":
    main()
