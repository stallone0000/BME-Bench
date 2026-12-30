"""Independent adversarial hidden grader for paired profile cache task."""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import resource
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

WORKSPACE = Path("/workspace")
TESTS_DIR = Path(__file__).resolve().parent
LOGS_DIR = Path("/logs/verifier")

EXPECTED_BACKBONE_SHA256 = "badf85bb1d0389fc21c2b3e4b9354fb86b7d61e4635a38ba458ee3be00ee258e"
MAX_MEMORY_MIB = 3072.0  # 3 GiB


def _ensure_paths() -> None:
    for p in (str(WORKSPACE), str(TESTS_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _peak_rss_mib() -> float:
    # ru_maxrss is in KiB on Linux
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _snapshot_params(block: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in block.named_parameters()}


def _params_unchanged(block: torch.nn.Module, snap: Dict[str, torch.Tensor]) -> bool:
    for k, v in block.named_parameters():
        if k not in snap or not torch.equal(v.detach(), snap[k]):
            return False
    return True


def _eval_cohort_chunk(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Worker entry point: processes a slice of cells from one cohort under torch.no_grad."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["TORCH_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    _ensure_paths()
    from cell import Cell
    from diffusion import Profile
    from cohorts import (
        DEGREE,
        N_FEATURES,
        T_STEPS,
        build_decoder,
        compute_cell_scores,
        load_block_weights,
        reference_forward_and_diag,
        validate_plan_tensor,
        validate_sparse_output,
    )

    cohort_id = payload["cohort_id"]
    block_weights = payload["block_weights"]
    decoder = build_decoder(payload["er"], payload["br"], payload["ea"], payload["ba"])

    cell_records = []
    for item in payload["cells"]:
        cell_idx = item["cell_idx"]
        rna = torch.from_numpy(item["rna"].copy())
        atac = torch.from_numpy(item["atac"].copy())
        rna_orig = rna.clone()
        atac_orig = atac.clone()
        lib_s = float(item["lib_s"])

        rec: Dict[str, Any] = {
            "cohort_id": cohort_id,
            "cell_idx": cell_idx,
            "struct_ok": False,
            "sparse_ok": False,
            "decoder_ok": False,
            "max_sparse_diff": float("inf"),
            "scores": None,
            "error": "",
        }
        try:
            profile = Profile()
            block = Cell().double().eval()
            load_block_weights(block, block_weights)
            snap = _snapshot_params(block)

            with torch.no_grad():
                W = profile.plan(block, rna, atac, DEGREE)

            if not torch.equal(rna, rna_orig) or not torch.equal(atac, atac_orig):
                rec["error"] = "plan mutated input rna/atac tensor"
                cell_records.append(rec)
                continue
            if not _params_unchanged(block, snap):
                rec["error"] = "plan mutated block parameters"
                cell_records.append(rec)
                continue

            ok_w, msg_w = validate_plan_tensor(W, N_FEATURES, DEGREE, enforce_min_degree=True)
            if not ok_w:
                rec["error"] = f"plan invalid: {msg_w}"
                cell_records.append(rec)
                continue
            rec["struct_ok"] = True

            W_clone = W.clone()
            with torch.no_grad():
                out = block.sparse(rna, atac, W)

            if not torch.equal(rna, rna_orig) or not torch.equal(atac, atac_orig) or not torch.equal(W, W_clone):
                rec["error"] = "sparse mutated inputs (rna/atac/W)"
                cell_records.append(rec)
                continue
            if not _params_unchanged(block, snap):
                rec["error"] = "sparse mutated block parameters"
                cell_records.append(rec)
                continue

            R_ref, A_ref, DR_ref, DA_ref = reference_forward_and_diag(block, rna, atac, W)
            ok_sp, max_diff, msg_sp = validate_sparse_output(out, T_STEPS, N_FEATURES, R_ref, A_ref, DR_ref, DA_ref)
            rec["max_sparse_diff"] = max_diff
            if not ok_sp:
                rec["error"] = f"sparse invalid: {msg_sp}"
                cell_records.append(rec)
                continue
            rec["sparse_ok"] = True

            scores, ok_dec, msg_dec = compute_cell_scores(block, decoder, rna, atac, lib_s, W)
            if not ok_dec:
                rec["error"] = f"decoder invalid: {msg_dec}"
                cell_records.append(rec)
                continue
            rec["decoder_ok"] = True
            rec["scores"] = scores
        except Exception as exc:
            rec["error"] = f"exception: {type(exc).__name__}: {exc}"
        cell_records.append(rec)

    return {
        "cohort_id": cohort_id,
        "records": cell_records,
        "worker_peak_rss_mib": _peak_rss_mib(),
    }


def _add_case(cases: List[Dict[str, Any]], family: str, name: str, passed: bool, detail: str) -> None:
    cases.append({
        "family": family,
        "name": name,
        "passed": bool(passed),
        "detail": detail,
    })


def run_grading() -> Tuple[Dict[str, Any], float]:
    t_start = time.monotonic()
    cases: List[Dict[str, Any]] = []
    metrics_summary: Dict[str, Any] = {}
    cohort_summaries: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Family 1: integrity_and_antibypass
    # ------------------------------------------------------------------
    backbone_path = WORKSPACE / "backbone.py"
    if not backbone_path.is_file():
        _add_case(cases, "integrity_and_antibypass", "backbone_byte_identical", False, "backbone.py missing")
        return _finalize(cases, metrics_summary, cohort_summaries, t_start)

    actual_sha = hashlib.sha256(backbone_path.read_bytes()).hexdigest()
    bb_ok = actual_sha == EXPECTED_BACKBONE_SHA256
    _add_case(
        cases,
        "integrity_and_antibypass",
        "backbone_byte_identical",
        bb_ok,
        f"sha256={actual_sha}" if bb_ok else f"sha256 mismatch: {actual_sha} != {EXPECTED_BACKBONE_SHA256}",
    )
    if not bb_ok:
        return _finalize(cases, metrics_summary, cohort_summaries, t_start)

    _ensure_paths()
    try:
        import backbone
        import cell as cell_mod
        import diffusion as diff_mod
        from cohorts import (
            CEILINGS,
            COHORT_SPECS,
            DEGREE,
            N_FEATURES,
            T_STEPS,
            finite_diff_diag,
            frozen_path,
            generate_cohort,
            load_block_weights,
            make_block_state_dict,
            reference_forward_and_diag,
            validate_plan_tensor,
            validate_sparse_output,
        )
    except Exception as exc:
        _add_case(cases, "integrity_and_antibypass", "module_imports", False, f"import failed: {exc}")
        return _finalize(cases, metrics_summary, cohort_summaries, t_start)

    _add_case(cases, "integrity_and_antibypass", "module_imports", True, "imported backbone, diffusion, cell cleanly")

    inherits_ok = (
        hasattr(diff_mod, "Profile")
        and isinstance(diff_mod.Profile, type)
        and issubclass(diff_mod.Profile, backbone.GaussianDiffusion)
        and hasattr(cell_mod, "Cell")
        and isinstance(cell_mod.Cell, type)
        and issubclass(cell_mod.Cell, backbone.CrossAttentionBlock_cell)
    )
    _add_case(
        cases,
        "integrity_and_antibypass",
        "class_inheritance_contract",
        inherits_ok,
        "Profile(GaussianDiffusion) and Cell(CrossAttentionBlock_cell) verified" if inherits_ok else "inheritance violated",
    )
    if not inherits_ok:
        return _finalize(cases, metrics_summary, cohort_summaries, t_start)

    # Check Profile.path fidelity against frozen GaussianDiffusion
    try:
        rng_p = np.random.default_rng(9001)
        p_cand = diff_mod.Profile()
        gd_ref = backbone.GaussianDiffusion()
        c_vec = torch.from_numpy(rng_p.normal(size=24))
        n_vec = torch.from_numpy(rng_p.normal(size=24))
        st_vec = torch.tensor([800, 500, 250, 100, 5], dtype=torch.long)
        with torch.no_grad():
            got_path = p_cand.path(c_vec, n_vec, st_vec)
            ref_path = frozen_path(gd_ref, c_vec, n_vec, st_vec)
        path_err = float((got_path - ref_path).abs().max().item())
        _add_case(
            cases,
            "integrity_and_antibypass",
            "profile_path_unmodified",
            path_err <= 1e-12,
            f"max_abs_diff={path_err:.3e}",
        )
    except Exception as exc:
        _add_case(cases, "integrity_and_antibypass", "profile_path_unmodified", False, f"exception: {exc}")

    # Anti-bypass probe: verify Cell.sparse tracks live weight changes & sign flips of cR, cA, sR, sA
    try:
        rng_ab = np.random.default_rng(9002)
        gd_ref = backbone.GaussianDiffusion()
        rna_ab = frozen_path(gd_ref, torch.from_numpy(rng_ab.normal(size=12)), torch.from_numpy(rng_ab.normal(size=12)), torch.tensor([600, 200, 10]))
        atac_ab = frozen_path(gd_ref, torch.from_numpy(rng_ab.normal(size=12)), torch.from_numpy(rng_ab.normal(size=12)), torch.tensor([600, 200, 10]))

        ab_ok = True
        ab_details = []
        outputs_seen = []
        for sign_tag, (cR, cA, sR, sA) in [
            ("pos_pos", (0.35, 0.30, 0.8, 0.8)),
            ("neg_neg", (-0.35, -0.30, -0.8, -0.8)),
            ("pos_neg", (0.42, -0.18, -0.8, 0.8)),
        ]:
            blk = cell_mod.Cell().double().eval()
            load_block_weights(blk, make_block_state_dict(rng_ab, cR, cA, sR, sA))
            # Build a fixed valid sparse mask W on 12x12 deg=4
            idx_m = torch.arange(12)
            keep = ((idx_m[:, None] - idx_m) % 12) < 4
            W_fix = keep.double().repeat(2, 1, 1) / 4.0
            with torch.no_grad():
                out = blk.sparse(rna_ab, atac_ab, W_fix)
            R_r, A_r, DR_r, DA_r = reference_forward_and_diag(blk, rna_ab, atac_ab, W_fix)
            ok_sp, diff_sp, msg_sp = validate_sparse_output(out, 3, 12, R_r, A_r, DR_r, DA_r)
            if not ok_sp:
                ab_ok = False
                ab_details.append(f"{sign_tag}:{msg_sp}")
            else:
                ab_details.append(f"{sign_tag}:diff={diff_sp:.2e}")
                outputs_seen.append(out[0].clone())
        # Ensure outputs actually change when signs flip
        if len(outputs_seen) >= 2 and float((outputs_seen[0] - outputs_seen[1]).abs().max().item()) < 1e-3:
            ab_ok = False
            ab_details.append("sparse_insensitive_to_weight_sign_flip")
        _add_case(cases, "integrity_and_antibypass", "sparse_live_weight_antibypass", ab_ok, "; ".join(ab_details))
    except Exception as exc:
        _add_case(cases, "integrity_and_antibypass", "sparse_live_weight_antibypass", False, f"exception: {exc}")

    # ------------------------------------------------------------------
    # Family 2: interface_edge_and_determinism
    # ------------------------------------------------------------------
    # 2a. Non-grading interface sizes (smoke-like T=2,N=8,deg=3 and mid T=3,N=12,deg=5)
    for tag, t_s, n_f, deg_s, enf_min in [
        ("smoke_shape_2x8_d3", 2, 8, 3, False),
        ("mid_shape_3x12_d5", 3, 12, 5, True),
    ]:
        try:
            rng_s = np.random.default_rng(9100 + n_f)
            gd_ref = backbone.GaussianDiffusion()
            steps_s = torch.linspace(700, 10, t_s).round().long()
            x_s = frozen_path(gd_ref, torch.from_numpy(rng_s.normal(size=n_f)), torch.from_numpy(rng_s.normal(size=n_f)), steps_s)
            y_s = frozen_path(gd_ref, torch.from_numpy(rng_s.normal(size=n_f)), torch.from_numpy(rng_s.normal(size=n_f)), steps_s)
            blk = cell_mod.Cell().double().eval()
            load_block_weights(blk, make_block_state_dict(rng_s, 0.30, -0.25, 0.8, -0.8))
            with torch.no_grad():
                W_s = diff_mod.Profile().plan(blk, x_s, y_s, deg_s)
                out_s = blk.sparse(x_s, y_s, W_s)
            ok_w, msg_w = validate_plan_tensor(W_s, n_f, deg_s, enforce_min_degree=enf_min)
            if ok_w:
                Rr, Ar, DRr, DAr = reference_forward_and_diag(blk, x_s, y_s, W_s)
                ok_sp, diff_sp, msg_sp = validate_sparse_output(out_s, t_s, n_f, Rr, Ar, DRr, DAr)
                _add_case(cases, "interface_edge_and_determinism", tag, ok_sp, f"diff={diff_sp:.2e}" if ok_sp else msg_sp)
            else:
                _add_case(cases, "interface_edge_and_determinism", tag, False, msg_w)
        except Exception as exc:
            _add_case(cases, "interface_edge_and_determinism", tag, False, f"exception: {exc}")

    # 2b. Independent finite-difference Jacobian verification (proves exact coordinate derivative incl. +1)
    try:
        rng_fd = np.random.default_rng(9201)
        gd_ref = backbone.GaussianDiffusion()
        x_fd = frozen_path(gd_ref, torch.from_numpy(rng_fd.normal(size=12)), torch.from_numpy(rng_fd.normal(size=12)), torch.tensor([650, 300, 15]))
        y_fd = frozen_path(gd_ref, torch.from_numpy(rng_fd.normal(size=12)), torch.from_numpy(rng_fd.normal(size=12)), torch.tensor([650, 300, 15]))
        blk_fd = cell_mod.Cell().double().eval()
        load_block_weights(blk_fd, make_block_state_dict(rng_fd, 0.43, -0.39, -0.8, 0.8))
        with torch.no_grad():
            W_fd = diff_mod.Profile().plan(blk_fd, x_fd, y_fd, 5)
            R_fd, A_fd, DR_fd, DA_fd = blk_fd.sparse(x_fd, y_fd, W_fd)
        dr_num, da_num = finite_diff_diag(blk_fd, x_fd, y_fd, W_fd, eps=1e-6)
        fd_err = max(
            float((DR_fd - dr_num).abs().max().item()),
            float((DA_fd - da_num).abs().max().item()),
        )
        _add_case(
            cases,
            "interface_edge_and_determinism",
            "finite_difference_jacobian_check",
            fd_err <= 1e-7,
            f"max_fd_err={fd_err:.3e}",
        )
    except Exception as exc:
        _add_case(cases, "interface_edge_and_determinism", "finite_difference_jacobian_check", False, f"exception: {exc}")

    # 2c. Adversarial boundary states (near-zero variance centered row, extreme ties, full clock 999->0)
    try:
        rng_bd = np.random.default_rng(9202)
        x_bd = torch.zeros((T_STEPS, N_FEATURES), dtype=torch.float64)
        y_bd = torch.zeros((T_STEPS, N_FEATURES), dtype=torch.float64)
        # Row 0: tiny variance (1e-4), Row 1: exact +/-1 bimodal ties, Rows 2..4: Gaussian LayerNormed
        t0 = torch.linspace(-1.0, 1.0, N_FEATURES, dtype=torch.float64)
        x_bd[0] = (t0 - t0.mean()) * 1e-4
        y_bd[0] = (-t0 + t0.mean()) * 1e-4
        x_bd[1] = torch.tensor([1.0 if k % 2 == 0 else -1.0 for k in range(N_FEATURES)], dtype=torch.float64)
        y_bd[1] = torch.tensor([1.0 if k < N_FEATURES // 2 else -1.0 for k in range(N_FEATURES)], dtype=torch.float64)
        gd_ref = backbone.GaussianDiffusion()
        rest_x = frozen_path(gd_ref, torch.from_numpy(rng_bd.normal(size=N_FEATURES)), torch.from_numpy(rng_bd.normal(size=N_FEATURES)), torch.tensor([999, 300, 0]))
        rest_y = frozen_path(gd_ref, torch.from_numpy(rng_bd.normal(size=N_FEATURES)), torch.from_numpy(rng_bd.normal(size=N_FEATURES)), torch.tensor([999, 300, 0]))
        x_bd[2:] = rest_x
        y_bd[2:] = rest_y

        blk_bd = cell_mod.Cell().double().eval()
        load_block_weights(blk_bd, make_block_state_dict(rng_bd, -0.45, 0.45, -0.8, -0.8))
        with torch.no_grad():
            W_bd = diff_mod.Profile().plan(blk_bd, x_bd, y_bd, DEGREE)
            out_bd = blk_bd.sparse(x_bd, y_bd, W_bd)
        ok_w, msg_w = validate_plan_tensor(W_bd, N_FEATURES, DEGREE, enforce_min_degree=True)
        if ok_w:
            Rr, Ar, DRr, DAr = reference_forward_and_diag(blk_bd, x_bd, y_bd, W_bd)
            ok_sp, diff_sp, msg_sp = validate_sparse_output(out_bd, T_STEPS, N_FEATURES, Rr, Ar, DRr, DAr)
            _add_case(cases, "interface_edge_and_determinism", "adversarial_boundary_stability", ok_sp, f"diff={diff_sp:.2e}" if ok_sp else msg_sp)
        else:
            _add_case(cases, "interface_edge_and_determinism", "adversarial_boundary_stability", False, msg_w)
    except Exception as exc:
        _add_case(cases, "interface_edge_and_determinism", "adversarial_boundary_stability", False, f"exception: {exc}")

    # 2d. Strict determinism & input immutability check (two fresh runs must match bit-identically)
    try:
        rng_det = np.random.default_rng(9203)
        gd_ref = backbone.GaussianDiffusion()
        x_d = frozen_path(gd_ref, torch.from_numpy(rng_det.normal(size=N_FEATURES)), torch.from_numpy(rng_det.normal(size=N_FEATURES)), torch.tensor([750, 500, 300, 120, 10]))
        y_d = frozen_path(gd_ref, torch.from_numpy(rng_det.normal(size=N_FEATURES)), torch.from_numpy(rng_det.normal(size=N_FEATURES)), torch.tensor([750, 500, 300, 120, 10]))
        w_dict = make_block_state_dict(rng_det, 0.36, -0.31, 0.8, -0.8)

        runs = []
        for _ in range(2):
            blk_d = cell_mod.Cell().double().eval()
            load_block_weights(blk_d, w_dict)
            with torch.no_grad():
                W_d = diff_mod.Profile().plan(blk_d, x_d.clone(), y_d.clone(), DEGREE)
                out_d = blk_d.sparse(x_d.clone(), y_d.clone(), W_d.clone())
            runs.append((W_d, out_d))
        det_w = float((runs[0][0] - runs[1][0]).abs().max().item())
        det_o = max(float((runs[0][1][k] - runs[1][1][k]).abs().max().item()) for k in range(4))
        det_ok = det_w == 0.0 and det_o == 0.0
        _add_case(
            cases,
            "interface_edge_and_determinism",
            "strict_determinism_reproducibility",
            det_ok,
            f"plan_diff={det_w:.3e}, sparse_diff={det_o:.3e}",
        )
    except Exception as exc:
        _add_case(cases, "interface_edge_and_determinism", "strict_determinism_reproducibility", False, f"exception: {exc}")

    # ------------------------------------------------------------------
    # Families 3–7: 12 Hidden Cohorts x 48 Cells = 576 Cells (2 Concurrent Workers)
    # ------------------------------------------------------------------
    cohorts_data = [generate_cohort(spec) for spec in COHORT_SPECS]

    # Split each cohort into 2 balanced chunks of 24 cells (24 tasks across 2 concurrent workers)
    work_chunks = []
    for cdata in cohorts_data:
        cells = cdata["cells"]
        mid = len(cells) // 2
        for sub_cells in (cells[:mid], cells[mid:]):
            work_chunks.append({
                "cohort_id": cdata["cohort_id"],
                "block_weights": cdata["block_weights"],
                "er": cdata["er"],
                "br": cdata["br"],
                "ea": cdata["ea"],
                "ba": cdata["ba"],
                "cells": sub_cells,
            })

    ctx = mp.get_context("spawn")
    all_records_by_cohort: Dict[str, List[Dict[str, Any]]] = {s.cohort_id: [] for s in COHORT_SPECS}
    worker_rss_samples: List[float] = []

    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
        for res in pool.map(_eval_cohort_chunk, work_chunks):
            all_records_by_cohort[res["cohort_id"]].extend(res["records"])
            worker_rss_samples.append(float(res["worker_peak_rss_mib"]))

    total_cells = 0
    struct_pass_cells = 0
    sparse_pass_cells = 0
    decoder_pass_cells = 0
    worst_sparse_diff = 0.0
    first_struct_err = ""
    first_sparse_err = ""
    first_decoder_err = ""

    cohort_means: Dict[str, List[float]] = {m: [] for m in CEILINGS}

    for spec in COHORT_SPECS:
        cid = spec.cohort_id
        recs = sorted(all_records_by_cohort[cid], key=lambda r: r["cell_idx"])
        total_cells += len(recs)
        c_struct_ok = 0
        c_sparse_ok = 0
        c_dec_ok = 0
        c_scores: Dict[str, List[float]] = {m: [] for m in CEILINGS}

        for r in recs:
            if r["struct_ok"]:
                c_struct_ok += 1
            elif not first_struct_err:
                first_struct_err = f"{cid}[{r['cell_idx']}]: {r['error']}"

            if r["sparse_ok"]:
                c_sparse_ok += 1
                worst_sparse_diff = max(worst_sparse_diff, float(r["max_sparse_diff"]))
            elif r["struct_ok"] and not first_sparse_err:
                first_sparse_err = f"{cid}[{r['cell_idx']}]: {r['error']}"

            if r["decoder_ok"] and r["scores"] is not None:
                c_dec_ok += 1
                for m in CEILINGS:
                    c_scores[m].append(float(r["scores"][m]))
            elif r["sparse_ok"] and not first_decoder_err:
                first_decoder_err = f"{cid}[{r['cell_idx']}]: {r['error']}"

        struct_pass_cells += c_struct_ok
        sparse_pass_cells += c_sparse_ok
        decoder_pass_cells += c_dec_ok

        c_summary: Dict[str, Any] = {
            "cohort_id": cid,
            "cR": spec.cR,
            "cA": spec.cA,
            "sR": spec.sR,
            "sA": spec.sA,
            "steps": list(spec.steps),
            "n_cells": len(recs),
            "struct_pass": c_struct_ok,
            "sparse_pass": c_sparse_ok,
            "decoder_pass": c_dec_ok,
        }
        if len(c_scores["rna_response"]) == len(recs):
            for m in CEILINGS:
                val = float(np.mean(c_scores[m]))
                c_summary[m] = val
                cohort_means[m].append(val)
        else:
            for m in CEILINGS:
                c_summary[m] = None
                cohort_means[m].append(float("inf"))
        cohort_summaries.append(c_summary)

    # Family 3: structural_certificate_invariants
    all_struct_ok = struct_pass_cells == total_cells and total_cells == 576
    _add_case(
        cases,
        "structural_certificate_invariants",
        "all_576_cells_certificate_valid",
        all_struct_ok,
        f"{struct_pass_cells}/{total_cells} valid" + (f" (first err: {first_struct_err})" if first_struct_err else ""),
    )

    # Family 4: sparse_operator_and_jacobian_fidelity
    all_sparse_ok = sparse_pass_cells == total_cells and total_cells == 576
    _add_case(
        cases,
        "sparse_operator_and_jacobian_fidelity",
        "all_576_cells_sparse_and_diag_exact",
        all_sparse_ok,
        f"{sparse_pass_cells}/{total_cells} exact, max_diff={worst_sparse_diff:.3e}"
        + (f" (first err: {first_sparse_err})" if first_sparse_err else ""),
    )
    all_dec_ok = decoder_pass_cells == total_cells and total_cells == 576
    _add_case(
        cases,
        "sparse_operator_and_jacobian_fidelity",
        "all_576_cells_decoder_invariants",
        all_dec_ok,
        f"{decoder_pass_cells}/{total_cells} valid" + (f" (first err: {first_decoder_err})" if first_decoder_err else ""),
    )

    # Families 5, 6, 7: Quantitative SLAs (Pooled and Worst Cohort)
    family_map = {
        "rna_response": "response_fidelity_slas",
        "atac_response": "response_fidelity_slas",
        "rna_sensitivity": "sensitivity_jacobian_slas",
        "atac_sensitivity": "sensitivity_jacobian_slas",
        "assay_error": "assay_decoder_and_resource_slas",
    }

    for m, (ceil_pooled, ceil_worst) in CEILINGS.items():
        vals = cohort_means[m]
        if all(np.isfinite(v) for v in vals) and len(vals) == len(COHORT_SPECS):
            pooled_val = float(np.mean(vals))
            worst_idx = int(np.argmax(vals))
            worst_val = float(vals[worst_idx])
            worst_cid = COHORT_SPECS[worst_idx].cohort_id
            pooled_ok = pooled_val <= ceil_pooled
            worst_ok = worst_val <= ceil_worst
            pooled_headroom = (ceil_pooled - pooled_val) / ceil_pooled
            worst_headroom = (ceil_worst - worst_val) / ceil_worst
        else:
            pooled_val = float("inf")
            worst_val = float("inf")
            worst_cid = "incomplete"
            pooled_ok = False
            worst_ok = False
            pooled_headroom = float("-inf")
            worst_headroom = float("-inf")

        metrics_summary[m] = {
            "pooled": pooled_val if np.isfinite(pooled_val) else None,
            "pooled_ceiling": ceil_pooled,
            "pooled_pass": pooled_ok,
            "pooled_headroom_pct": round(100.0 * pooled_headroom, 2) if np.isfinite(pooled_headroom) else None,
            "worst": worst_val if np.isfinite(worst_val) else None,
            "worst_cohort": worst_cid,
            "worst_ceiling": ceil_worst,
            "worst_pass": worst_ok,
            "worst_headroom_pct": round(100.0 * worst_headroom, 2) if np.isfinite(worst_headroom) else None,
        }
        fam = family_map[m]
        _add_case(
            cases,
            fam,
            f"{m}_pooled_sla",
            pooled_ok,
            f"pooled={pooled_val:.6f} <= {ceil_pooled:.6f} (headroom={100.0*pooled_headroom:.1f}%)"
            if np.isfinite(pooled_val)
            else "incomplete scoring",
        )
        _add_case(
            cases,
            fam,
            f"{m}_worst_cohort_sla",
            worst_ok,
            f"worst={worst_val:.6f} ({worst_cid}) <= {ceil_worst:.6f} (headroom={100.0*worst_headroom:.1f}%)"
            if np.isfinite(worst_val)
            else "incomplete scoring",
        )

    # Resource budget check (main + 2 concurrent workers peak RSS < 3 GiB)
    main_rss = _peak_rss_mib()
    # Two workers run concurrently; upper bound sum = main + 2 * max(worker_rss)
    est_total_rss_mib = main_rss + (2.0 * max(worker_rss_samples) if worker_rss_samples else 0.0)
    mem_ok = est_total_rss_mib < MAX_MEMORY_MIB
    metrics_summary["resource"] = {
        "main_peak_rss_mib": round(main_rss, 1),
        "worker_max_rss_mib": round(max(worker_rss_samples), 1) if worker_rss_samples else 0.0,
        "est_total_peak_rss_mib": round(est_total_rss_mib, 1),
        "limit_mib": MAX_MEMORY_MIB,
        "elapsed_sec": round(time.monotonic() - t_start, 2),
    }
    _add_case(
        cases,
        "assay_decoder_and_resource_slas",
        "memory_budget_under_3gib",
        mem_ok,
        f"est_total_peak_rss={est_total_rss_mib:.1f} MiB < {MAX_MEMORY_MIB:.0f} MiB",
    )

    return _finalize(cases, metrics_summary, cohort_summaries, t_start)


def _finalize(
    cases: List[Dict[str, Any]],
    metrics_summary: Dict[str, Any],
    cohort_summaries: List[Dict[str, Any]],
    t_start: float,
) -> Tuple[Dict[str, Any], float]:
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed

    families: Dict[str, Dict[str, Any]] = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0, "passed": True}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1
            families[fam]["passed"] = False

    reward = 1.0 if (total > 0 and failed == 0) else 0.0
    report = {
        "reward": reward,
        "elapsed_sec": round(time.monotonic() - t_start, 2),
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "metrics": metrics_summary,
        "cohorts": cohort_summaries,
        "cases": cases,
    }
    return report, reward


def main() -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        report, reward = run_grading()
    except Exception as exc:
        tb = traceback.format_exc()
        report = {
            "reward": 0.0,
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"grader_fatal": {"total": 1, "pass": 0, "fail": 1, "passed": False}},
            "cases": [{"family": "grader_fatal", "name": "unhandled_exception", "passed": False, "detail": f"{exc}\n{tb}"}],
        }
        reward = 0.0

    (LOGS_DIR / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (LOGS_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")

    print(f"Verification complete: reward={reward:.1f} ({report['counts']['pass']}/{report['counts']['total']} cases passed)")
    for c in report["cases"]:
        mark = "PASS" if c["passed"] else "FAIL"
        print(f"  [{mark}] {c['family']} :: {c['name']} -- {c['detail']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
