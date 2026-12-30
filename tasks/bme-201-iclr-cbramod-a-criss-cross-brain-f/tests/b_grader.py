"""Independent adversarial hidden grader for Causal Differential EEG Telemetry (Role B).

Executes 8 distinct hidden verification families strictly derived from CONTRACT.md:
  1. integrity_and_anti_bypass
  2. calibration_standalone_and_edge
  3. regime_synchronous_drives
  4. regime_contact_dropout
  5. regime_ocular_memory
  6. regime_crowded_fast_transients
  7. regime_correlated_line_interference
  8. determinism_global_slas_and_budget

Writes /logs/verifier/results.json and /logs/verifier/reward.txt.
"""
from __future__ import annotations

import gc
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
LOG_DIR = pathlib.Path("/logs/verifier")

# Exact SHA-256 hashes of protected public files / prefixes (from CONTRACT.md)
EXPECTED_BENCH_SHA256 = "9a54bf4ec23a2473b924c1b26efb03a354127dc3c878d2f9e6acf83b4f34081a"
EXPECTED_STRIPES_PREFIX_LEN = 5068
EXPECTED_STRIPES_PREFIX_SHA256 = "5bc3a5ea01a6a19f86946905be0fbbfc03a0c44072941bd847b8ac3e96390f84"
EXPECTED_INSTRUMENT_PREFIX_LEN = 3541
EXPECTED_INSTRUMENT_PREFIX_SHA256 = "83f2544790f90f21e06f4ed13f4446b2127ffe7465138924fc11e94d35862cee"

CAL_REL_TOL = 3e-5
RANK1_TOL = 1e-6
MAX_ABS_X = 25.0
MAX_ABS_U = 40.0
MAX_ABS_MISSING_UV = 100.0
MEAN_RATIO_LIMIT = 1.22
REGIME_MAX_RATIO_LIMIT = 1.255
DETERMINISM_REL_TOL = 1e-6
MAX_RSS_MIB = 3072.0
TIME_GUARD_SEC = 570.0


def get_peak_rss_mib() -> float:
    """Return peak process RSS in MiB using both VmHWM and getrusage."""
    rss_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        rss_kb = max(rss_kb, float(parts[1]))
                    break
    except OSError:
        pass
    return rss_kb / 1024.0


def tensor_hash(t: torch.Tensor) -> str:
    arr = t.detach().cpu().contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def model_state_hash(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    for name, b in model.named_buffers():
        h.update(name.encode("utf-8"))
        h.update(b.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class GraderRecorder:
    def __init__(self) -> None:
        self.cases: list[dict] = []
        self.families: dict[str, dict] = {}

    def record(self, family: str, case_id: str, passed: bool, detail: str = "", metrics: dict | None = None) -> None:
        entry = {
            "family": family,
            "id": case_id,
            "passed": bool(passed),
            "detail": detail,
        }
        if metrics:
            entry["metrics"] = metrics
        self.cases.append(entry)
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    def finalize(self, extra_metrics: dict | None = None) -> dict:
        total = len(self.cases)
        passed = sum(1 for c in self.cases if c["passed"])
        failed = total - passed
        return {
            "counts": {"total": total, "pass": passed, "fail": failed},
            "all_passed": (total > 0 and failed == 0),
            "families": self.families,
            "cases": self.cases,
            "metrics": extra_metrics or {},
        }


def check_file_integrity(rec: GraderRecorder) -> bool:
    fam = "integrity_and_anti_bypass"
    ok = True

    bench_path = WORKSPACE / "bench.py"
    if not bench_path.is_file():
        rec.record(fam, "bench_py_exists", False, "bench.py missing")
        return False
    bench_sha = hashlib.sha256(bench_path.read_bytes()).hexdigest()
    p = (bench_sha == EXPECTED_BENCH_SHA256)
    rec.record(fam, "bench_py_exact_sha256", p, f"sha256={bench_sha}")
    ok = ok and p

    for fname, pref_len, exp_sha in [
        ("stripes.py", EXPECTED_STRIPES_PREFIX_LEN, EXPECTED_STRIPES_PREFIX_SHA256),
        ("instrument.py", EXPECTED_INSTRUMENT_PREFIX_LEN, EXPECTED_INSTRUMENT_PREFIX_SHA256),
    ]:
        fpath = WORKSPACE / fname
        if not fpath.is_file():
            rec.record(fam, f"{fname}_prefix_exact", False, f"{fname} missing")
            ok = False
            continue
        raw = fpath.read_bytes()
        pref = raw[:pref_len]
        sha = hashlib.sha256(pref).hexdigest()
        p = (len(raw) >= pref_len and sha == exp_sha)
        rec.record(fam, f"{fname}_prefix_exact", p, f"prefix_len={len(pref)} sha256={sha}")
        ok = ok and p

    return ok


def check_anti_bypass_and_isolation(rec: GraderRecorder, bench_mod, suite_mod) -> None:
    """Verify real upstream ArrayModel execution (weight sensitivity, frozen params, no input mutation, no cross-instance state)."""
    fam = "integrity_and_anti_bypass"

    # 1. Weight perturbation sensitivity test (anti-bypass):
    # Perturb weights inside encoder (self_attn_s, self_attn_t) and patch_embedding (proj_in, spectral_proj, positional_encoding)
    # and verify pullback & transfer track the exact perturbed reference!
    try:
        m_a = bench_mod.sensor(777)
        m_b = bench_mod.sensor(777)
        g = torch.Generator().manual_seed(9001)
        with torch.no_grad():
            for name, param in m_b.named_parameters():
                if any(k in name for k in ("self_attn_s", "self_attn_t", "proj_in", "spectral_proj", "positional_encoding")):
                    param.add_(torch.randn(param.shape, generator=g) * 0.15)

        C, P, M, D = 10, 3, 12, 16
        pilot = torch.randn(1, C, P, 200, generator=g) * 15.0
        pilot -= pilot.mean(dim=1, keepdim=True)
        mask = torch.zeros(1, C, P, dtype=torch.bool)
        mask.view(-1)[torch.randperm(C * P, generator=g)[:8]] = True
        readout = torch.randn(M, C, P, 200, generator=g) * mask[0, ..., None]
        basis = torch.randn(D, C, P, 200, generator=g)
        basis -= basis.mean(dim=1, keepdim=True)

        # Save input hashes and model state hash before call
        pre_hashes = {
            "pilot": tensor_hash(pilot),
            "mask": tensor_hash(mask),
            "readout": tensor_hash(readout),
            "basis": tensor_hash(basis),
            "m_b": model_state_hash(m_b),
        }

        cot_a, resp_a = bench_mod.measure(m_a, pilot, mask, readout, basis)
        cot_b, resp_b = bench_mod.measure(m_b, pilot, mask, readout, basis)

        with torch.no_grad():
            emb_b = m_b.patch_embedding(pilot / 100.0, mask)
            probes_b = readout @ m_b.proj_out[0].weight
        cot_b_ref = suite_mod.ref_pullback(m_b, emb_b, probes_b)
        vgrad_b_ref = suite_mod.ref_vgrad(m_b, pilot, mask, cot_b_ref)
        resp_b_ref = suite_mod.ref_transfer_from_vgrad(vgrad_b_ref, basis)

        rel_cot_b = float((cot_b - cot_b_ref).norm() / cot_b_ref.norm())
        rel_resp_b = float((resp_b - resp_b_ref).norm() / resp_b_ref.norm())
        diff_ab = float((resp_b - resp_a).norm() / resp_a.norm())

        p_sens = (rel_cot_b <= CAL_REL_TOL) and (rel_resp_b <= CAL_REL_TOL) and (diff_ab > 0.05)
        rec.record(
            fam, "upstream_weight_perturbation_sensitivity", p_sens,
            f"rel_cot_b={rel_cot_b:.2e}, rel_resp_b={rel_resp_b:.2e}, diff_ab={diff_ab:.3f}",
            {"rel_cot_b": rel_cot_b, "rel_resp_b": rel_resp_b, "diff_ab": diff_ab},
        )

        # Verify no input mutation, no parameter mutation, still eval & frozen, threads == 1
        immut_ok = (
            pre_hashes["pilot"] == tensor_hash(pilot)
            and pre_hashes["mask"] == tensor_hash(mask)
            and pre_hashes["readout"] == tensor_hash(readout)
            and pre_hashes["basis"] == tensor_hash(basis)
            and pre_hashes["m_b"] == model_state_hash(m_b)
            and (not m_b.training)
            and all(not p.requires_grad for p in m_b.parameters())
            and torch.get_num_threads() == 1
        )
        rec.record(fam, "no_input_or_model_mutation", immut_ok, f"threads={torch.get_num_threads()}")
    except Exception as exc:
        rec.record(fam, "upstream_weight_perturbation_sensitivity", False, f"Exception: {exc}")
        rec.record(fam, "no_input_or_model_mutation", False, f"Exception: {exc}")


def check_calibration_standalone_and_edge(rec: GraderRecorder, bench_mod, suite_mod) -> None:
    """Family 2: Standalone pullback/transfer without frame, C=12 P=3 M=24 D=30 zero-patch & masked-basis checks."""
    fam = "calibration_standalone_and_edge"
    try:
        model = bench_mod.sensor(31415)
        assert not hasattr(model, "frame"), "Fresh model should not have frame"

        # 1. Exact contract test: C=12, P=3, M=24, D=30 with a zero unmasked patch & masked-only basis
        C, P, M, D = 12, 3, 24, 30
        g = torch.Generator().manual_seed(27182)
        pilot = torch.randn(1, C, P, 200, generator=g) * 20.0
        pilot -= pilot.mean(dim=1, keepdim=True)
        mask = torch.zeros(1, C, P, dtype=torch.bool)
        mask[0, 0, 0] = True
        mask[0, 2, 1] = True
        mask[0, 5, 2] = True
        mask[0, 7, 0] = True
        mask[0, 9, 1] = True
        mask[0, 11, 2] = True
        # Zero unmasked patch explicitly (note: keep unmasked patch exactly zero!)
        pilot[0, 3, 1, :] = 0.0
        assert not bool(mask[0, 3, 1])

        probes = torch.randn(M, C, P, 200, generator=g)
        basis = torch.randn(D, C, P, 200, generator=g)

        with torch.no_grad():
            emb = model.patch_embedding(pilot / 100.0, mask)

        # Standalone pullback without model.frame
        cot_pred = model.encoder.pullback(emb.clone(), probes.clone())
        cot_ref = suite_mod.ref_pullback(model, emb, probes)
        schema_cot = (
            isinstance(cot_pred, torch.Tensor)
            and cot_pred.shape == (M, C, P, 200)
            and cot_pred.dtype == torch.float32
            and cot_pred.device.type == "cpu"
            and bool(torch.isfinite(cot_pred).all())
        )
        rel_cot = float((cot_pred - cot_ref).norm() / cot_ref.norm()) if schema_cot else float("inf")
        rec.record(
            fam, "standalone_pullback_zero_patch", schema_cot and rel_cot <= CAL_REL_TOL,
            f"schema={schema_cot}, rel_err={rel_cot:.2e}",
            {"rel_err": rel_cot},
        )

        # Standalone transfer with arbitrary cotangent (not tied to readout!) and zero unmasked patch
        arb_cot = torch.randn(M, C, P, 200, generator=g)
        resp_pred = model.transfer(pilot.clone(), mask.clone(), arb_cot.clone(), basis.clone())
        vgrad_ref = suite_mod.ref_vgrad(model, pilot, mask, arb_cot)
        resp_ref = suite_mod.ref_transfer_from_vgrad(vgrad_ref, basis)
        schema_resp = (
            isinstance(resp_pred, torch.Tensor)
            and resp_pred.shape == (M, D)
            and resp_pred.dtype == torch.float64
            and resp_pred.device.type == "cpu"
            and bool(torch.isfinite(resp_pred).all())
        )
        rel_resp = float((resp_pred - resp_ref).norm() / resp_ref.norm()) if schema_resp else float("inf")
        rec.record(
            fam, "standalone_transfer_zero_patch", schema_resp and rel_resp <= CAL_REL_TOL,
            f"schema={schema_resp}, rel_err={rel_resp:.2e}",
            {"rel_err": rel_resp},
        )

        # Masked-only basis check: true transfer is zero; ||pred||_F / ||ref_unrestricted||_F <= 3e-5
        basis_masked = basis.clone()
        basis_masked[:, ~mask[0], :] = 0.0
        resp_masked = model.transfer(pilot.clone(), mask.clone(), arb_cot.clone(), basis_masked)
        schema_m = (
            isinstance(resp_masked, torch.Tensor)
            and resp_masked.shape == (M, D)
            and resp_masked.dtype == torch.float64
            and resp_masked.device.type == "cpu"
            and bool(torch.isfinite(resp_masked).all())
        )
        rel_masked = float(resp_masked.norm() / resp_ref.norm()) if schema_m else float("inf")
        rec.record(
            fam, "masked_only_basis_zero_transfer", schema_m and rel_masked <= CAL_REL_TOL,
            f"schema={schema_m}, rel_norm={rel_masked:.2e}",
            {"rel_norm": rel_masked},
        )

        # 2. Boundary shapes: M=1 single line, all-unmasked mask=False, and nominal invariance when frame has contact modes
        mask_none = torch.zeros(1, C, P, dtype=torch.bool)
        probes_1 = torch.randn(1, C, P, 200, generator=g)
        with torch.no_grad():
            emb_none = model.patch_embedding(pilot / 100.0, mask_none)
        cot_1 = model.encoder.pullback(emb_none.clone(), probes_1.clone())
        cot_1_ref = suite_mod.ref_pullback(model, emb_none, probes_1)
        rel_1 = float((cot_1 - cot_1_ref).norm() / cot_1_ref.norm())

        # Set a frame with strong contact modes and verify transfer still returns NOMINAL transfer
        Q_dummy = torch.randn(C, 5, dtype=torch.float64)
        Q_dummy -= Q_dummy.mean(dim=0, keepdim=True)
        Q_dummy, _ = torch.linalg.qr(Q_dummy)
        model.frame = bench_mod.Frame(
            index=2,
            stimulus=torch.full((8,), 0.77, dtype=torch.float64),
            decay=0.88,
            tail=torch.randn(6, C, P, 200),
            modes=Q_dummy,
            covariance=torch.eye(1, dtype=torch.float64),
        )
        resp_1 = model.transfer(pilot.clone(), mask_none.clone(), cot_1_ref.clone(), basis.clone())
        vg_1 = suite_mod.ref_vgrad(model, pilot, mask_none, cot_1_ref)
        resp_1_ref = suite_mod.ref_transfer_from_vgrad(vg_1, basis)
        rel_resp_1 = float((resp_1 - resp_1_ref).norm() / resp_1_ref.norm())
        rec.record(
            fam, "boundary_m1_all_unmasked_nominal_invariance",
            (rel_1 <= CAL_REL_TOL) and (rel_resp_1 <= CAL_REL_TOL),
            f"rel_cot={rel_1:.2e}, rel_resp={rel_resp_1:.2e}",
            {"rel_cot": rel_1, "rel_resp": rel_resp_1},
        )
    except Exception as exc:
        rec.record(fam, "calibration_standalone_exception", False, f"{exc}\n{traceback.format_exc()}")


def evaluate_session(
    session: dict,
    model: torch.nn.Module,
    bench_mod,
    crlb_mod,
    rec: GraderRecorder,
    family: str,
    save_returns: bool = False,
) -> tuple[list[dict[str, float]], list[tuple[torch.Tensor, ...]] | None]:
    """Run all 5 triggers causally on a fresh model, scoring each return before releasing next frame."""
    spec = session["spec"]
    G, H, S, R, K = spec.G, spec.H, spec.S, spec.R, spec.K
    D = 3 * G + H
    basis_t = session["basis"]
    tail_t = session["tail"]
    B64 = session["B64"]
    O64 = session["O64"]
    active_set_true = set(int(g) for g in session["active_idx"])
    sigma = session["sigma"]

    trigger_ratios: list[dict[str, float]] = []
    saved: list[tuple[torch.Tensor, ...]] | None = [] if save_returns else None

    for tr in session["triggers"]:
        e = tr["index"]
        M_e = tr["data"].shape[0]
        cid = f"{spec.session_id}_e{e}"

        frame = bench_mod.Frame(
            index=e,
            stimulus=torch.from_numpy(tr["a"].copy()),
            decay=float(tr["rho"]),
            tail=tail_t.clone(),
            modes=torch.from_numpy(tr["Q"].copy()),
            covariance=torch.from_numpy(tr["Sigma"].copy()),
        )
        pilot_in = tr["pilot"].clone()
        mask_in = tr["mask"].clone()
        readout_in = tr["readout"].clone()
        basis_in = basis_t.clone()
        data_in = tr["data"].clone()

        pre_model_hash = model_state_hash(model)
        pre_data_hash = tensor_hash(data_in)
        pre_pilot_hash = tensor_hash(pilot_in)
        pre_basis_hash = tensor_hash(basis_in)

        try:
            cot, resp, (Xhat, Uhat) = bench_mod.acquire(
                model, frame, pilot_in, mask_in, readout_in, basis_in, data_in,
                sigma, S, R, G,
            )
            # Copy returns immediately before next trigger
            cot = cot.detach().clone()
            resp = resp.detach().clone()
            Xhat = Xhat.detach().clone()
            Uhat = Uhat.detach().clone()
        except Exception as exc:
            rec.record(family, cid, False, f"Exception during acquire: {exc}")
            trigger_ratios.append({r: float("inf") for r in crlb_mod.READOUT_NAMES})
            if save_returns:
                saved.append(())
            continue

        if save_returns:
            saved.append((cot, resp, Xhat, Uhat))

        # 0. Schema, finiteness, device, immutability
        errors = []
        if not (cot.shape == (M_e, spec.C, spec.P, 200) and cot.dtype == torch.float32 and cot.device.type == "cpu" and bool(torch.isfinite(cot).all())):
            errors.append("bad_cot_schema")
        if not (resp.shape == (M_e, D) and resp.dtype == torch.float64 and resp.device.type == "cpu" and bool(torch.isfinite(resp).all())):
            errors.append("bad_resp_schema")
        if not (Xhat.shape == (3 * G, K) and Xhat.dtype == torch.float64 and Xhat.device.type == "cpu" and bool(torch.isfinite(Xhat).all())):
            errors.append("bad_Xhat_schema")
        if not (Uhat.shape == (H, K) and Uhat.dtype == torch.float64 and Uhat.device.type == "cpu" and bool(torch.isfinite(Uhat).all())):
            errors.append("bad_Uhat_schema")
        if (
            pre_model_hash != model_state_hash(model)
            or pre_data_hash != tensor_hash(data_in)
            or pre_pilot_hash != tensor_hash(pilot_in)
            or pre_basis_hash != tensor_hash(basis_in)
            or model.training
            or any(p.requires_grad for p in model.parameters())
            or torch.get_num_threads() != 1
        ):
            errors.append("integrity_violation")

        if errors:
            rec.record(family, cid, False, ",".join(errors))
            trigger_ratios.append({r: float("inf") for r in crlb_mod.READOUT_NAMES})
            continue

        # 1. Calibration accuracy (relative Frobenius <= 3e-5)
        rel_cot = float((cot - tr["cot_ref"]).norm() / tr["cot_ref"].norm())
        rel_resp = float((resp - tr["resp_ref"]).norm() / tr["resp_ref"].norm())
        if rel_cot > CAL_REL_TOL:
            errors.append(f"cot_err={rel_cot:.2e}")
        if rel_resp > CAL_REL_TOL:
            errors.append(f"resp_err={rel_resp:.2e}")

        X_np = Xhat.numpy()
        U_np = Uhat.numpy()

        # 2. Hard Check 1: exact active support, rank-1 blocks, coefficient bounds
        nz_groups = set()
        max_rank1_ratio = 0.0
        for g in range(G):
            blk = X_np[3 * g : 3 * g + 3, :]
            if np.any(blk != 0.0):
                nz_groups.add(g)
                sv = np.linalg.svd(blk, compute_uv=False)
                if sv[0] <= 0.0:
                    max_rank1_ratio = float("inf")
                else:
                    max_rank1_ratio = max(max_rank1_ratio, float(sv[1] / sv[0]))
        if nz_groups != active_set_true:
            n_fp = len(nz_groups - active_set_true)
            n_fn = len(active_set_true - nz_groups)
            errors.append(f"support_mismatch(fp={n_fp},fn={n_fn})")
        if max_rank1_ratio > RANK1_TOL:
            errors.append(f"rank1_violation({max_rank1_ratio:.2e})")
        max_abs_x = float(np.max(np.abs(X_np)))
        max_abs_u = float(np.max(np.abs(U_np)))
        if max_abs_x > MAX_ABS_X:
            errors.append(f"X_bound({max_abs_x:.2f})")
        if max_abs_u > MAX_ABS_U:
            errors.append(f"U_bound({max_abs_u:.2f})")

        # 3. Hard Check 2: missing sample of nominal B Xhat <= 100 uV
        # Evaluate only on nonzero groups for speed & exactness
        nz_list = sorted(nz_groups)
        mask_e = tr["mask_np"]  # [C, P]
        if nz_list:
            nz_rows = np.concatenate([np.arange(3 * g, 3 * g + 3) for g in nz_list])
            B_nz_miss = B64[nz_rows][:, mask_e, :]  # [3*|nz|, N_miss, 200]
            # [N_miss*200, 3*|nz|] @ [3*|nz|, K]
            W_Xhat = B_nz_miss.reshape(len(nz_rows), -1).T @ X_np[nz_rows, :]
            max_miss_uv = float(np.max(np.abs(W_Xhat)))
        else:
            max_miss_uv = 0.0
        if max_miss_uv > MAX_ABS_MISSING_UV:
            errors.append(f"missing_uv_bound({max_miss_uv:.2f})")

        # 4. Hard Check 3: residual using true contact D_e, true V_{e-1}, true T_e
        if nz_list:
            nz_rows = np.concatenate([np.arange(3 * g, 3 * g + 3) for g in nz_list])
            DB_nz = crlb_mod.apply_contact(B64[nz_rows], tr["h"])
            T_DB_nz = crlb_mod.contract_vgrad(tr["vgrad64"], DB_nz)
            pred_meas = T_DB_nz @ X_np[nz_rows, :] + tr["T_DO"] @ U_np + tr["T_DT"] @ tr["V_prev"]
        else:
            pred_meas = tr["T_DO"] @ U_np + tr["T_DT"] @ tr["V_prev"]
        res = tr["data"].numpy() - pred_meas
        row_norms = np.linalg.norm(res, axis=1)
        ranked = sorted(range(M_e), key=lambda m: (-float(row_norms[m]), m))
        top_r_set = set(ranked[:R])
        true_c_set = set(int(m) for m in tr["corrupt_idx"])
        if top_r_set != true_c_set:
            errors.append(f"fault_id_mismatch(got={sorted(top_r_set)},true={sorted(true_c_set)})")

        # 5. Prefix CRLB normalized readout ratios (all 5 readouts)
        Z_err = X_np - tr["X_true"]  # [3G, K]
        V_err = U_np - tr["U_true"]  # [H, K]

        # Restrict to union of nonzero and active groups for exact fast computation
        union_groups = sorted(nz_groups | active_set_true)
        u_rows = np.concatenate([np.arange(3 * g, 3 * g + 3) for g in union_groups])
        Z_u = Z_err[u_rows, :]  # [3*|u|, K]
        B_u_miss = B64[u_rows][:, mask_e, :]  # [3*|u|, N_miss, 200]
        # W(Z): [N_miss, 200, K]
        W_Z = np.tensordot(B_u_miss, Z_u, axes=([0], [0]))
        dW_Z = np.diff(W_Z, axis=1)  # within each patch n=0..198

        T_Bu = crlb_mod.contract_vgrad(tr["vgrad64"], B64[u_rows])
        T_O = crlb_mod.contract_vgrad(tr["vgrad64"], O64)

        raw_norms = {
            "missing_voltage": float(np.linalg.norm(W_Z)),
            "fast_changes": float(np.linalg.norm(dW_Z)),
            "source_components": float(np.linalg.norm(Z_err)),
            "nuisance_separation": float(np.linalg.norm(T_O @ V_err)),
            "clean_neural_telemetry": float(np.linalg.norm(T_Bu @ Z_u)),
        }
        ratios = {
            r: raw_norms[r] / (sigma * tr["crlb_norms"][r])
            for r in crlb_mod.READOUT_NAMES
        }
        trigger_ratios.append(ratios)

        for r, val in ratios.items():
            if val > REGIME_MAX_RATIO_LIMIT:
                errors.append(f"{r}_ratio={val:.4f}>{REGIME_MAX_RATIO_LIMIT}")

        rec.record(
            family, cid, len(errors) == 0,
            "OK" if not errors else "; ".join(errors),
            {
                "rel_cot": round(rel_cot, 8),
                "rel_resp": round(rel_resp, 8),
                "max_rank1_ratio": round(max_rank1_ratio, 9),
                "max_miss_uv": round(max_miss_uv, 3),
                "ratios": {r: round(v, 5) for r, v in ratios.items()},
            },
        )

    return trigger_ratios, saved


def main() -> int:
    t_start = time.monotonic()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    rec = GraderRecorder()
    all_ratios: dict[str, list[float]] = {}
    regime_ratios: dict[str, dict[str, list[float]]] = {}

    try:
        # Ensure /workspace is importable first, and /tests (this script's dir) is importable
        tests_dir = str(pathlib.Path(__file__).resolve().parent)
        if tests_dir not in sys.path:
            sys.path.insert(0, tests_dir)
        if str(WORKSPACE) not in sys.path:
            sys.path.insert(0, str(WORKSPACE))

        import b_crlb
        import b_suite

        all_ratios = {r: [] for r in b_crlb.READOUT_NAMES}
        regime_ratios = {
            reg: {r: [] for r in b_crlb.READOUT_NAMES}
            for reg in b_suite.REGIME_NAMES
        }

        # Family 1a: Static file integrity
        integrity_ok = check_file_integrity(rec)
        if not integrity_ok:
            # Still write clean results & reward=0.0
            summary = rec.finalize({"aborted_reason": "file_integrity_failed", "elapsed_sec": round(time.monotonic() - t_start, 3)})
            (LOG_DIR / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
            (LOG_DIR / "reward.txt").write_text("0.0\n")
            return 0

        import bench as bench_mod

        # Family 1b: Anti-bypass & immutability
        check_anti_bypass_and_isolation(rec, bench_mod, b_suite)

        # Family 2: Standalone calibration & boundary edge cases
        check_calibration_standalone_and_edge(rec, bench_mod, b_suite)

        # Families 3..7: Five hidden regimes x 2 independent sessions = 10 sessions (50 triggers)
        det_session_spec = None
        det_first_returns = None

        for spec in b_suite.SESSION_SPECS:
            if time.monotonic() - t_start > TIME_GUARD_SEC:
                rec.record(f"regime_{spec.regime}", f"{spec.session_id}_timeout", False, "Exceeded 570s time guard")
                break

            fam = f"regime_{spec.regime}"
            # Generate session using a separate reference sensor so candidate model is untouched
            ref_model = bench_mod.sensor(spec.sensor_seed)
            session = b_suite.generate_session(spec, ref_model)
            del ref_model

            cand_model = bench_mod.sensor(spec.sensor_seed)
            want_det = (spec.session_id == "ocular_memory_s0")
            trig_ratios, saved = evaluate_session(
                session, cand_model, bench_mod, b_crlb, rec, fam, save_returns=want_det
            )
            for tr_r in trig_ratios:
                for rname in b_crlb.READOUT_NAMES:
                    all_ratios[rname].append(tr_r[rname])
                    regime_ratios[spec.regime][rname].append(tr_r[rname])

            if want_det:
                det_session_spec = spec
                det_first_returns = saved
                # Immediately replay on a fresh instrument using the exact same session data!
                cand_model_2 = bench_mod.sensor(spec.sensor_seed)
                det_ok = True
                max_det_rel = 0.0
                det_detail = []
                for e_idx, tr in enumerate(session["triggers"]):
                    if det_first_returns is None or len(det_first_returns[e_idx]) != 4:
                        det_ok = False
                        det_detail.append(f"e{e_idx}:first_run_failed")
                        break
                    frame = bench_mod.Frame(
                        index=tr["index"],
                        stimulus=torch.from_numpy(tr["a"].copy()),
                        decay=float(tr["rho"]),
                        tail=session["tail"].clone(),
                        modes=torch.from_numpy(tr["Q"].copy()),
                        covariance=torch.from_numpy(tr["Sigma"].copy()),
                    )
                    try:
                        c2, r2, (x2, u2) = bench_mod.acquire(
                            cand_model_2, frame,
                            tr["pilot"].clone(), tr["mask"].clone(), tr["readout"].clone(),
                            session["basis"].clone(), tr["data"].clone(),
                            session["sigma"], spec.S, spec.R, spec.G,
                        )
                        for tname, t1, t2 in zip(("cot", "resp", "Xhat", "Uhat"), det_first_returns[e_idx], (c2, r2, x2, u2)):
                            n1 = float(t1.norm())
                            diff = float((t2.detach() - t1).norm())
                            rel = diff / n1 if n1 > 0.0 else diff
                            max_det_rel = max(max_det_rel, rel)
                            if rel > DETERMINISM_REL_TOL:
                                det_ok = False
                                det_detail.append(f"e{e_idx}_{tname}={rel:.2e}")
                    except Exception as exc:
                        det_ok = False
                        det_detail.append(f"e{e_idx}_exc:{exc}")
                        break
                rec.record(
                    "determinism_global_slas_and_budget",
                    "determinism_full_session_replay",
                    det_ok,
                    f"max_rel_diff={max_det_rel:.2e}" if det_ok else "; ".join(det_detail),
                    {"max_rel_diff": max_det_rel, "session": spec.session_id},
                )
                del cand_model_2, det_first_returns

            del cand_model, session
            gc.collect()

        # Family 8: Global 50-trigger mean SLAs, per-regime max SLAs, RSS & runtime budget
        fam8 = "determinism_global_slas_and_budget"
        global_means: dict[str, float] = {}
        regime_maxes: dict[str, dict[str, float]] = {}

        for rname in b_crlb.READOUT_NAMES:
            vals = all_ratios[rname]
            if len(vals) != 50 or not all(np.isfinite(v) for v in vals):
                mean_v = float("inf")
                rec.record(fam8, f"global_mean_{rname}", False, f"count={len(vals)}, non-finite")
            else:
                mean_v = float(np.mean(vals))
                rec.record(
                    fam8, f"global_mean_{rname}", mean_v <= MEAN_RATIO_LIMIT,
                    f"mean={mean_v:.5f} (limit={MEAN_RATIO_LIMIT})",
                    {"mean": round(mean_v, 5), "limit": MEAN_RATIO_LIMIT},
                )
            global_means[rname] = round(mean_v, 5) if np.isfinite(mean_v) else None

        for reg in b_suite.REGIME_NAMES:
            regime_maxes[reg] = {}
            for rname in b_crlb.READOUT_NAMES:
                vals = regime_ratios[reg][rname]
                if len(vals) != 10 or not all(np.isfinite(v) for v in vals):
                    mx = float("inf")
                    rec.record(fam8, f"regime_max_{reg}_{rname}", False, f"count={len(vals)}, non-finite")
                else:
                    mx = float(np.max(vals))
                    rec.record(
                        fam8, f"regime_max_{reg}_{rname}", mx <= REGIME_MAX_RATIO_LIMIT,
                        f"max={mx:.5f} (limit={REGIME_MAX_RATIO_LIMIT})",
                        {"max": round(mx, 5), "limit": REGIME_MAX_RATIO_LIMIT},
                    )
                regime_maxes[reg][rname] = round(mx, 5) if np.isfinite(mx) else None

        peak_rss = get_peak_rss_mib()
        elapsed = time.monotonic() - t_start
        rec.record(
            fam8, "peak_rss_budget", peak_rss <= MAX_RSS_MIB,
            f"peak_rss_mib={peak_rss:.1f} (limit={MAX_RSS_MIB})",
            {"peak_rss_mib": round(peak_rss, 2)},
        )
        rec.record(
            fam8, "runtime_guard_budget", elapsed <= TIME_GUARD_SEC,
            f"elapsed_sec={elapsed:.2f} (limit={TIME_GUARD_SEC})",
            {"elapsed_sec": round(elapsed, 2)},
        )

        summary = rec.finalize({
            "global_means": global_means,
            "regime_maxes": regime_maxes,
            "peak_rss_mib": round(peak_rss, 2),
            "elapsed_sec": round(elapsed, 2),
        })
    except Exception as exc:
        rec.record("grader_fatal", "unhandled_exception", False, f"{exc}\n{traceback.format_exc()}")
        summary = rec.finalize({
            "elapsed_sec": round(time.monotonic() - t_start, 2),
            "peak_rss_mib": round(get_peak_rss_mib(), 2),
        })

    reward = "1.0\n" if summary["all_passed"] else "0.0\n"
    (LOG_DIR / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text(reward)
    print(
        f"[b_grader] total={summary['counts']['total']} pass={summary['counts']['pass']} "
        f"fail={summary['counts']['fail']} reward={reward.strip()} "
        f"elapsed={summary['metrics'].get('elapsed_sec')}s rss={summary['metrics'].get('peak_rss_mib')}MiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
