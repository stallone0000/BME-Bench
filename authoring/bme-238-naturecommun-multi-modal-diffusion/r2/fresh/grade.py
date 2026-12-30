"""Independent hidden verifier for paired single-cell diffusion profiling."""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WORKSPACE = Path("/workspace")
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

import backbone
import cohorts
from drift import REGIMES

EXPECTED_BACKBONE_SHA256 = "badf85bb1d0389fc21c2b3e4b9354fb86b7d61e4635a38ba458ee3be00ee258e"
MEMORY_LIMIT_MIB = 2048.0
FEEDBACK_GAIN = 1.15

CEILINGS = {
    "shared": {"pooled": 0.00486, "worst": 0.00655},
    "private": {"pooled": 0.00542, "worst": 0.0074},
    "response": {"pooled": 0.0126, "worst": 0.0146},
    "sensitivity": {"pooled": 0.0376, "worst": 0.0425},
    "conditional_contrast": {"pooled": 0.01645, "worst": 0.0185},
    "assay_error": {"pooled": 0.00338, "worst": 0.00395},
}


def read_vmhwm_mib() -> float:
    """Read Linux peak RSS (VmHWM) in MiB from /proc/self/status."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    return float(parts[1]) / 1024.0
    except OSError:
        pass
    import resource

    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def count_child_pids(pid: int) -> int:
    """Count live processes whose PPid equals pid."""
    count = 0
    try:
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                with open(f"/proc/{entry}/status", "r", encoding="utf-8") as fh:
                    for line in fh:
                        if line.startswith("PPid:"):
                            if int(line.split()[1]) == pid:
                                count += 1
                            break
            except OSError:
                continue
    except OSError:
        pass
    return count


def block_scalars(block: backbone.CrossAttentionBlock_cell) -> Tuple[float, float, float, float]:
    cR = float(torch.dot(block.q_rna.weight.reshape(-1), block.k_atac.weight.reshape(-1)).item() / 8.0)
    cA = float(torch.dot(block.q_atac.weight.reshape(-1), block.k_rna.weight.reshape(-1)).item() / 8.0)
    gR = float(torch.dot(block.trans_rna.weight.reshape(-1), block.v_atac.weight.reshape(-1)).item())
    gA = float(torch.dot(block.trans_atac.weight.reshape(-1), block.v_rna.weight.reshape(-1)).item())
    return cR, cA, gR, gA


def _weighted_softmax(logits: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    pos = weights > 0
    log_w = torch.where(pos, torch.log(weights.clamp_min(1e-300)), torch.full_like(weights, float("-inf")))
    return torch.softmax(logits + log_w, dim=-1)


def reference_sparse(
    block: backbone.CrossAttentionBlock_cell,
    rna: torch.Tensor,
    atac: torch.Tensor,
    W: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent reference sparse forward & exact local own-input diagonal derivatives."""
    v_in = rna.unsqueeze(-1)   # (B, N, 1)
    a_in = atac.unsqueeze(-1)  # (B, N, 1)
    q_r = block.q_rna(v_in)
    k_r = block.k_rna(v_in)
    v_r = block.v_rna(v_in)
    q_a = block.q_atac(a_in)
    k_a = block.k_atac(a_in)
    v_a = block.v_atac(a_in)

    scale = math.sqrt(float(block.feature_dim))
    logits_ra = torch.matmul(q_r, k_a.transpose(-1, -2)) / scale
    logits_ar = torch.matmul(q_a, k_r.transpose(-1, -2)) / scale

    Q_ra = _weighted_softmax(logits_ra, W[0])
    Q_ar = _weighted_softmax(logits_ar, W[1].transpose(-1, -2))

    R = (v_in + block.trans_rna(torch.matmul(Q_ra, v_a))).squeeze(-1)
    A = (a_in + block.trans_atac(torch.matmul(Q_ar, v_r))).squeeze(-1)

    cR, cA, gR, gA = block_scalars(block)
    mu_a = torch.matmul(Q_ra, atac.unsqueeze(-1)).squeeze(-1)
    diff_a = atac.unsqueeze(1) - mu_a.unsqueeze(2)
    var_a = (Q_ra * diff_a * diff_a).sum(dim=-1)
    DR = 1.0 + (gR * cR) * var_a

    mu_r = torch.matmul(Q_ar, rna.unsqueeze(-1)).squeeze(-1)
    diff_r = rna.unsqueeze(1) - mu_r.unsqueeze(2)
    var_r = (Q_ar * diff_r * diff_r).sum(dim=-1)
    DA = 1.0 + (gA * cA) * var_r

    return R, A, DR, DA


def reference_dense(
    block: backbone.CrossAttentionBlock_cell,
    rna: torch.Tensor,
    atac: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent dense reference executing frozen upstream CrossAttentionBlock_cell._forward."""
    R3, A3, _, _, P_ra, P_ar = backbone.CrossAttentionBlock_cell._forward(
        block, rna.unsqueeze(1), atac.unsqueeze(1)
    )
    R = R3.squeeze(1)
    A = A3.squeeze(1)

    cR, cA, gR, gA = block_scalars(block)
    mu_a = torch.matmul(P_ra, atac.unsqueeze(-1)).squeeze(-1)
    diff_a = atac.unsqueeze(1) - mu_a.unsqueeze(2)
    var_a = (P_ra * diff_a * diff_a).sum(dim=-1)
    DR = 1.0 + (gR * cR) * var_a

    mu_r = torch.matmul(P_ar, rna.unsqueeze(-1)).squeeze(-1)
    diff_r = rna.unsqueeze(1) - mu_r.unsqueeze(2)
    var_r = (P_ar * diff_r * diff_r).sum(dim=-1)
    DA = 1.0 + (gA * cA) * var_r

    return R, A, DR, DA


def validate_W(W: Any, n: int, degree: int) -> Tuple[bool, str]:
    """Validate all structural and numerical invariants of returned sparse mask W."""
    if not isinstance(W, torch.Tensor):
        return False, f"W is not a torch.Tensor: {type(W)}"
    if W.device.type != "cpu":
        return False, f"W must be on CPU, got {W.device}"
    if W.dtype != torch.float64:
        return False, f"W dtype must be torch.float64, got {W.dtype}"
    if tuple(W.shape) != (2, n, n):
        return False, f"W shape must be (2,{n},{n}), got {tuple(W.shape)}"
    if not bool(torch.isfinite(W).all().item()):
        return False, "W contains NaN or Inf"
    if bool((W < 0.0).any().item()):
        return False, f"W has negative entries (min={float(W.min().item()):.3e})"

    pos0 = W[0] > 0.0
    pos1 = W[1] > 0.0
    if not bool(torch.equal(pos0, pos1)):
        diff = int((pos0 != pos1).sum().item())
        return False, f"W[0] and W[1] positive supports differ at {diff} entries"

    nz_count = int(pos0.sum().item())
    expected_nz = n * degree
    if nz_count != expected_nz:
        return False, f"Expected exact support size {expected_nz}, got {nz_count}"

    min_present0 = float(W[0][pos0].min().item()) if nz_count > 0 else 0.0
    min_present1 = float(W[1][pos1].min().item()) if nz_count > 0 else 0.0
    if min_present0 < 1e-7 or min_present1 < 1e-7:
        return False, f"Present weights below 1e-7: min(W0)={min_present0:.3e}, min(W1)={min_present1:.3e}"

    row_deg = pos0.sum(dim=1)
    col_deg = pos0.sum(dim=0)
    min_inc = 1 if n == 8 else 4
    if int(row_deg.min().item()) < min_inc or int(col_deg.min().item()) < min_inc:
        return False, (
            f"Minimum incidence violated (need >= {min_inc}): "
            f"min_row_deg={int(row_deg.min().item())}, min_col_deg={int(col_deg.min().item())}"
        )

    row_sum_err = float((W[0].sum(dim=1) - 1.0).abs().max().item())
    col_sum_err = float((W[1].sum(dim=0) - 1.0).abs().max().item())
    if row_sum_err > 1e-9 or col_sum_err > 1e-9:
        return False, f"Stochastic normalization error > 1e-9: row_err={row_sum_err:.3e}, col_err={col_sum_err:.3e}"

    return True, "ok"


def validate_sparse_outputs(
    out: Any,
    ref: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    tol: float = 1e-8,
) -> Tuple[bool, float, str]:
    """Validate candidate block.sparse output tuple against independent reference."""
    if not isinstance(out, tuple) or len(out) != 4:
        return False, float("inf"), f"sparse must return 4-tuple, got {type(out)}"
    names = ("R", "A", "DR", "DA")
    max_err = 0.0
    for name, cand, target in zip(names, out, ref):
        if not isinstance(cand, torch.Tensor):
            return False, float("inf"), f"{name} is not a torch.Tensor"
        if cand.device.type != "cpu":
            return False, float("inf"), f"{name} not on CPU: {cand.device}"
        if cand.dtype != torch.float64:
            return False, float("inf"), f"{name} dtype != float64: {cand.dtype}"
        if cand.shape != target.shape:
            return False, float("inf"), f"{name} shape {tuple(cand.shape)} != {tuple(target.shape)}"
        if not bool(torch.isfinite(cand).all().item()):
            return False, float("inf"), f"{name} contains NaN or Inf"
        err = float((cand - target).abs().max().item())
        if err > max_err:
            max_err = err
    if max_err > tol:
        return False, max_err, f"sparse max abs error {max_err:.3e} > {tol:.1e}"
    return True, max_err, "ok"


def _make_decoder(cohort: cohorts.CohortData) -> backbone.Decoder:
    h_rna = nn.Linear(cohorts.N_FEATURES, cohorts.N_GENES, bias=True, dtype=torch.float64)
    h_atac = nn.Linear(cohorts.N_FEATURES, cohorts.N_PEAKS, bias=True, dtype=torch.float64)
    with torch.no_grad():
        h_rna.weight.copy_(cohort.H_rna)
        h_rna.bias.copy_(cohort.b_rna)
        h_atac.weight.copy_(cohort.H_atac)
        h_atac.bias.copy_(cohort.b_atac)
    dec = backbone.Decoder({"rna": h_rna, "atac": h_atac}).double().eval()
    return dec


def _run_replay_reference(
    block: backbone.CrossAttentionBlock_cell,
    X_r: torch.Tensor,
    X_a: torch.Tensor,
    W: torch.Tensor | None,
    candidate_block: Any | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool, float, str]:
    """Run 5-level, 3-lane replay (J, F_R, F_A). Uses independent reconstruction for all feedback & scoring."""
    T, N = X_r.shape
    Y_r = torch.empty((3, T, N), dtype=torch.float64)
    Y_a = torch.empty((3, T, N), dtype=torch.float64)
    D_r = torch.empty((3, T, N), dtype=torch.float64)
    D_a = torch.empty((3, T, N), dtype=torch.float64)

    U_r = X_r[0].unsqueeze(0).repeat(3, 1).clone()
    U_a = X_a[0].unsqueeze(0).repeat(3, 1).clone()

    max_sparse_err = 0.0
    for t in range(T):
        if W is None:
            R, A, DR, DA = reference_dense(block, U_r, U_a)
        else:
            R, A, DR, DA = reference_sparse(block, U_r, U_a, W)
            if candidate_block is not None:
                # Snapshot inputs & W to ensure no mutation
                ur_in = U_r.clone()
                ua_in = U_a.clone()
                w_in = W.clone()
                cand_out = candidate_block.sparse(ur_in, ua_in, w_in)
                if not (torch.equal(ur_in, U_r) and torch.equal(ua_in, U_a) and torch.equal(w_in, W)):
                    return Y_r, Y_a, D_r, D_a, False, float("inf"), f"block.sparse mutated inputs at t={t}"
                ok, err, msg = validate_sparse_outputs(cand_out, (R, A, DR, DA), tol=1e-8)
                max_sparse_err = max(max_sparse_err, err)
                if not ok:
                    return Y_r, Y_a, D_r, D_a, False, max_sparse_err, f"t={t}: {msg}"

        Y_r[:, t, :] = R
        Y_a[:, t, :] = A
        D_r[:, t, :] = DR
        D_a[:, t, :] = DA

        if t < T - 1:
            fb_r = X_r[t + 1].unsqueeze(0) + FEEDBACK_GAIN * torch.tanh(R - X_r[t].unsqueeze(0))
            fb_a = X_a[t + 1].unsqueeze(0) + FEEDBACK_GAIN * torch.tanh(A - X_a[t].unsqueeze(0))
            next_r = torch.stack([fb_r[0], X_r[t + 1], fb_r[2]], dim=0)
            next_a = torch.stack([fb_a[0], fb_a[1], X_a[t + 1]], dim=0)
            U_r = next_r
            U_a = next_a

    return Y_r, Y_a, D_r, D_a, True, max_sparse_err, "ok"


def corrections(profile, inputs):
    args = tuple(x.clone() for x in inputs)
    if hasattr(profile, "calibrate"):
        pred = profile.calibrate(*args)
    else:
        pred = torch.zeros_like(args[1])
    if any(not torch.equal(x,y) for x,y in zip(inputs,args)):
        raise ValueError("modified technical controls")
    if not (isinstance(pred, torch.Tensor) and pred.dtype == torch.float64
            and pred.device.type == "cpu" and pred.shape == (2,2,24)
            and torch.isfinite(pred).all()):
        raise ValueError("invalid calibration")
    return pred.contiguous().clone()


def _evaluate_cohort_worker(cohort_indices: List[int], det_cell_payload: Dict[str, Any]) -> Dict[str, Any]:
    """Worker entrypoint running assigned cohorts under torch.no_grad with 1 Torch thread."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["TORCH_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    if str(WORKSPACE) not in sys.path:
        sys.path.insert(0, str(WORKSPACE))

    import cell as cell_mod
    import diffusion as diff_mod

    pid = os.getpid()
    base_children = count_child_pids(pid)
    max_extra_children = 0

    cohort_results: Dict[int, Dict[str, Any]] = {}
    worker_errors: List[str] = []

    with torch.no_grad():
        # Cross-worker determinism probe
        det_digest = ""
        try:
            det_block = cell_mod.Cell().double().eval()
            det_block.load_state_dict(det_cell_payload["block_state"])
            det_prof = diff_mod.Profile()
            det_C = corrections(det_prof, det_cell_payload["controls"])
            det_W = det_prof.plan(
                det_block,
                det_cell_payload["rna"].clone(),
                det_cell_payload["atac"].clone(),
                cohorts.DEGREE,
            )
            det_sparse = det_block.sparse(
                det_cell_payload["rna"][:3].clone(),
                det_cell_payload["atac"][:3].clone(),
                det_W.clone(),
            )
            det_digest = hashlib.sha256(
                det_C.numpy().tobytes() + det_W.contiguous().numpy().tobytes()
                + b"".join(t.contiguous().numpy().tobytes() for t in det_sparse)
            ).hexdigest()
        except Exception as exc:
            worker_errors.append(f"det_probe: {type(exc).__name__}: {exc}")

        for cidx in cohort_indices:
            cohort = cohorts.generate_cohort(cidx)
            decoder = _make_decoder(cohort)

            digest = hashlib.sha256()
            metrics = {k: [] for k in CEILINGS}
            max_sparse_err = 0.0
            max_rna_sum_err = 0.0
            cell_failures: List[str] = []

            for cell_case in cohort.cells:
                try:
                    # Fresh Profile and Cell per cell
                    prof = diff_mod.Profile()
                    blk = cell_mod.Cell().double().eval()
                    blk.load_state_dict(cell_case.block_state)

                    c = cell_case
                    estimate = corrections(prof, (c.history, c.monitors, c.sd))
                    error = (estimate-c.truth).square().mean((1,2)).sqrt()
                    clean = c.measured - estimate.sum(0)
                    diff = backbone.GaussianDiffusion()
                    paths = [cohorts._reference_path(diff, x, z, c.steps)
                             for x,z in zip(clean,c.noise)]
                    if not all(torch.isfinite(x).all() for x in paths):
                        raise ValueError("invalid base path")
                    rna_in, atac_in = (x.clone() for x in paths)
                    orig_params = {k: v.clone() for k, v in blk.state_dict().items()}

                    W = prof.plan(blk, rna_in, atac_in, cohorts.DEGREE)

                    extra = max(0, count_child_pids(pid) - base_children)
                    if extra > max_extra_children:
                        max_extra_children = extra

                    if not (torch.equal(rna_in, paths[0]) and torch.equal(atac_in, paths[1])):
                        cell_failures.append(f"cell {cell_case.cell_idx}: plan mutated input tensors")
                        break
                    for pk, pv in blk.state_dict().items():
                        if not torch.equal(pv, orig_params[pk]):
                            cell_failures.append(f"cell {cell_case.cell_idx}: plan mutated block param {pk}")
                            break
                    if cell_failures:
                        break

                    ok_w, msg_w = validate_W(W, cohorts.N_FEATURES, cohorts.DEGREE)
                    if not ok_w:
                        cell_failures.append(f"cell {cell_case.cell_idx}: invalid W: {msg_w}")
                        break

                    # Reference dense replay on frozen backbone block
                    ref_blk = backbone.CrossAttentionBlock_cell().double().eval()
                    ref_blk.load_state_dict(cell_case.block_state)
                    Yr_d, Ya_d, Dr_d, Da_d, _, _, _ = _run_replay_reference(
                        ref_blk, cell_case.rna, cell_case.atac, W=None, candidate_block=None
                    )

                    # Sparse replay checking candidate block.sparse at every step, using reference reconstruction
                    Yr_s, Ya_s, Dr_s, Da_s, ok_s, s_err, msg_s = _run_replay_reference(
                        ref_blk, *paths, W=W, candidate_block=blk
                    )
                    max_sparse_err = max(max_sparse_err, s_err)
                    if not ok_s:
                        cell_failures.append(f"cell {cell_case.cell_idx}: sparse replay error: {msg_s}")
                        break

                    for pk, pv in blk.state_dict().items():
                        if not torch.equal(pv, orig_params[pk]):
                            cell_failures.append(f"cell {cell_case.cell_idx}: sparse mutated block param {pk}")
                            break
                    if cell_failures:
                        break

                    eR = Yr_s - Yr_d
                    eA = Ya_s - Ya_d
                    dR = Dr_s - Dr_d
                    dA = Da_s - Da_d

                    rna_resp = float(torch.sqrt(torch.mean(eR * eR)).item() / 0.8)
                    atac_resp = float(torch.sqrt(torch.mean(eA * eA)).item() / 0.8)
                    rna_sens = float(torch.sqrt(torch.mean(dR * dR)).item() / (0.8 * abs(cell_case.cR)))
                    atac_sens = float(torch.sqrt(torch.mean(dA * dA)).item() / (0.8 * abs(cell_case.cA)))

                    # Conditional contrast at t=3,4: e[R, F_A, t] - e[R, J, t] and e[A, F_R, t] - e[A, J, t]
                    # Lane order: 0=J, 1=F_R, 2=F_A
                    cc_r = eR[2, 3:5, :] - eR[0, 3:5, :]
                    cc_a = eA[1, 3:5, :] - eA[0, 3:5, :]
                    cc_both = torch.cat([cc_r.reshape(-1), cc_a.reshape(-1)], dim=0)
                    cond_contrast = float(torch.sqrt(torch.mean(cc_both * cc_both)).item() / 0.8)

                    # Assay decoding on all 6 lane-level pairs at t=3,4
                    r_s_6 = Yr_s[:, 3:5, :].reshape(6, cohorts.N_FEATURES)
                    a_s_6 = Ya_s[:, 3:5, :].reshape(6, cohorts.N_FEATURES)
                    r_d_6 = Yr_d[:, 3:5, :].reshape(6, cohorts.N_FEATURES)
                    a_d_6 = Ya_d[:, 3:5, :].reshape(6, cohorts.N_FEATURES)

                    s_val = float(max(1.0, cell_case.lib_size))
                    sf = {"rna": torch.full((6, 1), s_val, dtype=torch.float64)}
                    dec_s = decoder.decode({"rna": r_s_6, "atac": a_s_6}, sf)
                    dec_d = decoder.decode({"rna": r_d_6, "atac": a_d_6}, sf)

                    mu_s, h_s = dec_s["rna"], dec_s["atac"]
                    mu_d, h_d = dec_d["rna"], dec_d["atac"]

                    if not (
                        bool(torch.isfinite(mu_s).all().item())
                        and bool((mu_s >= 0.0).all().item())
                        and bool(torch.isfinite(h_s).all().item())
                        and bool(((h_s >= 0.0) & (h_s <= 1.0)).all().item())
                    ):
                        cell_failures.append(f"cell {cell_case.cell_idx}: invalid decoded assay bounds")
                        break

                    rna_sum_err = float((mu_s.sum(dim=1) - s_val).abs().max().item())
                    max_rna_sum_err = max(max_rna_sum_err, rna_sum_err)
                    if rna_sum_err > 1e-7:
                        cell_failures.append(
                            f"cell {cell_case.cell_idx}: decoded RNA mean sum error {rna_sum_err:.3e} > 1e-7"
                        )
                        break

                    p_s = (mu_s / s_val).clamp_min(0.0)
                    p_d = (mu_d / s_val).clamp_min(0.0)
                    hell_sq = 0.5 * torch.sum((torch.sqrt(p_s) - torch.sqrt(p_d)) ** 2, dim=1)
                    peak_mse = torch.mean((h_s - h_d) ** 2, dim=1)
                    assay_err = float(torch.sqrt(torch.mean(hell_sq + peak_mse)).item())

                    for result in (estimate, W, Yr_s, Ya_s, Dr_s, Da_s):
                        digest.update(result.contiguous().numpy().tobytes())
                    metrics["shared"].append(error[0].item())
                    metrics["private"].append(error[1].item())
                    metrics["response"].append(math.hypot(rna_resp, atac_resp)/math.sqrt(2))
                    metrics["sensitivity"].append(math.hypot(rna_sens, atac_sens)/math.sqrt(2))
                    metrics["conditional_contrast"].append(cond_contrast)
                    metrics["assay_error"].append(assay_err)
                except Exception as exc:
                    cell_failures.append(f"cell {cell_case.cell_idx}: exception {type(exc).__name__}: {exc}")
                    break

            means = {k: (float(np.mean(v)) if len(v) == cohorts.CELLS_PER_COHORT else float("nan")) for k, v in metrics.items()}
            cohort_results[cidx] = {
                "name": cohort.name,
                "sha256": digest.hexdigest(),
                "completed": len(metrics["shared"]),
                "ok": len(cell_failures) == 0 and all(len(v) == cohorts.CELLS_PER_COHORT for v in metrics.values()),
                "means": means,
                "max_sparse_err": max_sparse_err,
                "max_rna_sum_err": max_rna_sum_err,
                "failures": cell_failures,
            }

    return {
        "cohort_results": cohort_results,
        "worker_vmhwm_mib": read_vmhwm_mib(),
        "max_extra_children": max_extra_children,
        "det_digest": det_digest,
        "worker_errors": worker_errors,
    }


def _worker_star(args):
    return _evaluate_cohort_worker(*args)


def run_all_checks() -> Dict[str, Any]:
    t0 = time.monotonic()
    cases: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, Any]] = {}

    def record(family: str, name: str, passed: bool, detail: str = "", metrics: Dict[str, Any] | None = None):
        cases.append(
            {
                "family": family,
                "name": name,
                "pass": bool(passed),
                "detail": detail,
                "metrics": metrics or {},
            }
        )
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # ------------------------------------------------------------------
    # Family 1: Workspace Integrity, Immutability & Anti-Bypass
    # ------------------------------------------------------------------
    bb_path = WORKSPACE / "backbone.py"
    bb_hash = hashlib.sha256(bb_path.read_bytes()).hexdigest() if bb_path.exists() else ""
    record(
        "integrity_antibypass",
        "backbone_sha256_exact",
        bb_hash == EXPECTED_BACKBONE_SHA256,
        f"sha256={bb_hash}",
    )

    try:
        import cell as cell_mod
        import diffusion as diff_mod
        import_ok = True
        import_err = ""
    except Exception as exc:
        import_ok = False
        import_err = f"{type(exc).__name__}: {exc}"
        cell_mod = None
        diff_mod = None

    record("integrity_antibypass", "module_import", import_ok, import_err)
    if not import_ok:
        return _finalize(cases, families, t0)

    subclass_ok = (
        issubclass(diff_mod.Profile, backbone.GaussianDiffusion)
        and issubclass(cell_mod.Cell, backbone.CrossAttentionBlock_cell)
        and (diff_mod.Profile.q_sample is backbone.GaussianDiffusion.q_sample)
        and (cell_mod.Cell._forward is backbone.CrossAttentionBlock_cell._forward)
    )
    record(
        "integrity_antibypass",
        "subclass_and_inherited_operators",
        subclass_ok,
        "Profile/Cell inherit intact GaussianDiffusion.q_sample & CrossAttentionBlock_cell._forward",
    )

    with torch.no_grad():
        # Profile.path preservation <= 1e-12
        rng_path = np.random.default_rng(20269001)
        ref_diff = backbone.GaussianDiffusion()
        cand_prof = diff_mod.Profile()
        max_path_err = 0.0
        path_ok = True
        path_msg = "ok"
        try:
            test_cases_path = [
                (torch.from_numpy(rng_path.standard_normal(8)), torch.from_numpy(rng_path.standard_normal(8)), torch.tensor([50, 2])),
                (torch.from_numpy(rng_path.standard_normal(24)), torch.from_numpy(rng_path.standard_normal(24)), torch.tensor([999, 750, 500, 250, 0])),
                (torch.zeros(24, dtype=torch.float64), torch.zeros(24, dtype=torch.float64), torch.tensor([600, 300, 10])),
                (torch.full((12,), 3.5, dtype=torch.float64), torch.full((12,), -2.0, dtype=torch.float64), torch.tensor([800, 100])),
            ]
            for cl, ns, st in test_cases_path:
                got = cand_prof.path(cl.clone(), ns.clone(), st.clone())
                exp = cohorts._reference_path(ref_diff, cl, ns, st)
                if not torch.isfinite(got).all() or got.dtype != torch.float64 or got.shape != exp.shape or got.device.type != "cpu":
                    path_ok = False
                    path_msg = f"bad shape/dtype/device: {got.shape}, {got.dtype}, {got.device}"
                    break
                err = float((got - exp).abs().max().item())
                max_path_err = max(max_path_err, err)
            if max_path_err > 1e-12:
                path_ok = False
                path_msg = f"max_err={max_path_err:.3e} > 1e-12"
        except Exception as exc:
            path_ok = False
            path_msg = f"{type(exc).__name__}: {exc}"
        record("integrity_antibypass", "profile_path_exactness", path_ok, path_msg, {"max_err": max_path_err})

        # Anti-bypass live-parameter check for Cell.sparse
        live_ok = True
        live_msg = "ok"
        try:
            rng_live = np.random.default_rng(20269002)
            blk = cell_mod.Cell().double().eval()
            W_live = cohorts.make_feasible_mask(rng_live, 12, 4)
            xr = torch.from_numpy(rng_live.normal(0.3, 1.4, size=(3, 12)))
            xa = torch.from_numpy(rng_live.normal(-0.4, 1.3, size=(3, 12)))
            for idx_s, (cR, cA, gR, gA) in enumerate([(0.35, -0.25, 0.8, -0.8), (-0.42, 0.18, -0.8, 0.8)]):
                st_dict = cohorts.make_block_state(rng_live, cR, cA, gR, gA)
                blk.load_state_dict(st_dict)
                ref_blk = backbone.CrossAttentionBlock_cell().double().eval()
                ref_blk.load_state_dict(st_dict)
                out_c = blk.sparse(xr.clone(), xa.clone(), W_live.clone())
                out_r = reference_sparse(ref_blk, xr, xa, W_live)
                ok_s, err_s, msg_s = validate_sparse_outputs(out_c, out_r, tol=1e-8)
                if not ok_s:
                    live_ok = False
                    live_msg = f"live param mutation {idx_s}: {msg_s}"
                    break
        except Exception as exc:
            live_ok = False
            live_msg = f"{type(exc).__name__}: {exc}"
        record("integrity_antibypass", "live_parameter_tracking", live_ok, live_msg)

        # ------------------------------------------------------------------
        # Family 2: Planning Interface, Edge Cases & Support Invariants
        # ------------------------------------------------------------------
        rng_if = np.random.default_rng(20269003)
        plan_probes = [
            ("probe_2_8_3_standard", 2, 8, 3, "standard", (0.30, -0.25, 0.8, -0.8)),
            ("probe_2_8_3_ties", 2, 8, 3, "ties", (-0.45, 0.15, -0.8, 0.8)),
            ("probe_2_8_3_nearzero", 2, 8, 3, "nearzero", (0.15, 0.45, 0.8, 0.8)),
            ("probe_3_12_5_standard", 3, 12, 5, "standard", (0.40, 0.35, -0.8, -0.8)),
            ("probe_3_12_5_ties", 3, 12, 5, "ties", (-0.30, -0.40, 0.8, -0.8)),
            ("probe_3_12_5_nearzero", 3, 12, 5, "nearzero", (0.45, -0.45, -0.8, 0.8)),
            ("probe_5_24_8_ties_allzero_row", 5, 24, 8, "ties_zero", (-0.45, -0.15, -0.8, -0.8)),
            ("probe_5_24_8_nearzero_var", 5, 24, 8, "nearzero", (0.15, -0.45, 0.8, 0.8)),
        ]
        for pname, T_p, N_p, deg_p, mode, (cR, cA, gR, gA) in plan_probes:
            try:
                if mode == "standard":
                    xr = F.layer_norm(torch.from_numpy(rng_if.standard_normal((T_p, N_p))), (N_p,), eps=1e-8)
                    xa = F.layer_norm(torch.from_numpy(rng_if.standard_normal((T_p, N_p))), (N_p,), eps=1e-8)
                elif mode == "ties":
                    # Exact duplicate feature values (balanced ±1 and repeated blocks)
                    half = N_p // 2
                    base = np.array([1.0] * half + [-1.0] * (N_p - half), dtype=np.float64)
                    xr = torch.stack([torch.from_numpy(np.roll(base, k)) for k in range(T_p)], dim=0)
                    xa = torch.stack([torch.from_numpy(np.roll(base, k + 1)) for k in range(T_p)], dim=0)
                    xr = F.layer_norm(xr, (N_p,), eps=1e-8)
                    xa = F.layer_norm(xa, (N_p,), eps=1e-8)
                elif mode == "ties_zero":
                    # Mix of exact zeros and tied values
                    xr = torch.zeros((T_p, N_p), dtype=torch.float64)
                    xa = torch.zeros((T_p, N_p), dtype=torch.float64)
                    vals = np.repeat(np.array([-1.0, 0.0, 1.0, 0.0]), N_p // 4)
                    for t in range(1, T_p):
                        xr[t] = F.layer_norm(torch.from_numpy(np.roll(vals, t)), (N_p,), eps=1e-8)
                        xa[t] = F.layer_norm(torch.from_numpy(np.roll(vals, 2 * t)), (N_p,), eps=1e-8)
                else:  # nearzero
                    xr = torch.from_numpy(rng_if.standard_normal((T_p, N_p)) * 1e-10)
                    xr = xr - xr.mean(dim=-1, keepdim=True)
                    xa = torch.from_numpy(rng_if.standard_normal((T_p, N_p)) * 1e-10)
                    xa = xa - xa.mean(dim=-1, keepdim=True)

                st_dict = cohorts.make_block_state(rng_if, cR, cA, gR, gA)
                blk = cell_mod.Cell().double().eval()
                blk.load_state_dict(st_dict)
                orig_p = {k: v.clone() for k, v in blk.state_dict().items()}
                xr_in, xa_in = xr.clone(), xa.clone()

                W_p = diff_mod.Profile().plan(blk, xr_in, xa_in, deg_p)
                mutated = not (torch.equal(xr_in, xr) and torch.equal(xa_in, xa)) or any(
                    not torch.equal(blk.state_dict()[k], orig_p[k]) for k in orig_p
                )
                ok_w, msg_w = validate_W(W_p, N_p, deg_p)
                if mutated:
                    ok_w, msg_w = False, "plan mutated input or block parameters"
                record("planning_interface", pname, ok_w, msg_w)
            except Exception as exc:
                record("planning_interface", pname, False, f"{type(exc).__name__}: {exc}")

        # ------------------------------------------------------------------
        # Family 3: Execution Exactness, Local Jacobian & Finite Differences
        # ------------------------------------------------------------------
        rng_ex = np.random.default_rng(20269004)
        exec_probes = [
            ("exec_independent_W_12_4_B3_noncentered", 3, 12, 4, (0.42, -0.37, 0.8, -0.8)),
            ("exec_independent_W_12_4_B5_signflip", 5, 12, 4, (-0.15, 0.45, -0.8, 0.8)),
            ("exec_independent_W_24_8_B3_highvar", 3, 24, 8, (-0.45, -0.45, -0.8, -0.8)),
            ("exec_independent_W_8_3_B2_pos", 2, 8, 3, (0.25, 0.30, 0.8, 0.8)),
        ]
        for ename, B_e, N_e, deg_e, (cR, cA, gR, gA) in exec_probes:
            try:
                W_e = cohorts.make_feasible_mask(rng_ex, N_e, deg_e)
                # Non-centered inputs with variance > 1 (as occurs under replay feedback)
                xr = torch.from_numpy(rng_ex.normal(1.2, 1.85, size=(B_e, N_e)))
                xa = torch.from_numpy(rng_ex.normal(-0.9, 1.75, size=(B_e, N_e)))
                st_dict = cohorts.make_block_state(rng_ex, cR, cA, gR, gA)

                blk = cell_mod.Cell().double().eval()
                blk.load_state_dict(st_dict)
                ref_blk = backbone.CrossAttentionBlock_cell().double().eval()
                ref_blk.load_state_dict(st_dict)

                cand_out = blk.sparse(xr.clone(), xa.clone(), W_e.clone())
                ref_out = reference_sparse(ref_blk, xr, xa, W_e)
                ok_s, err_s, msg_s = validate_sparse_outputs(cand_out, ref_out, tol=1e-8)

                # Central finite-difference check of DR and DA against reference sparse states (h=1e-6, tol=1e-7)
                h_fd = 1e-6
                fd_dr = torch.empty_like(xr)
                fd_da = torch.empty_like(xa)
                for j in range(N_e):
                    xr_p = xr.clone()
                    xr_m = xr.clone()
                    xr_p[:, j] += h_fd
                    xr_m[:, j] -= h_fd
                    rp, _, _, _ = reference_sparse(ref_blk, xr_p, xa, W_e)
                    rm, _, _, _ = reference_sparse(ref_blk, xr_m, xa, W_e)
                    fd_dr[:, j] = (rp[:, j] - rm[:, j]) / (2.0 * h_fd)

                    xa_p = xa.clone()
                    xa_m = xa.clone()
                    xa_p[:, j] += h_fd
                    xa_m[:, j] -= h_fd
                    _, ap, _, _ = reference_sparse(ref_blk, xr, xa_p, W_e)
                    _, am, _, _ = reference_sparse(ref_blk, xr, xa_m, W_e)
                    fd_da[:, j] = (ap[:, j] - am[:, j]) / (2.0 * h_fd)

                fd_err = max(
                    float((cand_out[2] - fd_dr).abs().max().item()),
                    float((cand_out[3] - fd_da).abs().max().item()),
                )

                # Batch independence & permutation equivariance
                perm = torch.arange(B_e - 1, -1, -1)
                cand_perm = blk.sparse(xr[perm].clone(), xa[perm].clone(), W_e.clone())
                perm_err = max(float((cand_perm[k] - cand_out[k][perm]).abs().max().item()) for k in range(4))
                single_out = blk.sparse(xr[0:1].clone(), xa[0:1].clone(), W_e.clone())
                single_err = max(float((single_out[k] - cand_out[k][0:1]).abs().max().item()) for k in range(4))

                passed = ok_s and (fd_err <= 1e-7) and (perm_err <= 1e-12) and (single_err <= 1e-12)
                detail = f"ref_err={err_s:.2e}, fd_err={fd_err:.2e}, perm_err={perm_err:.2e}, single_err={single_err:.2e}"
                if not ok_s:
                    detail = f"{msg_s}; {detail}"
                record(
                    "execution_jacobian",
                    ename,
                    passed,
                    detail,
                    {"ref_err": err_s, "fd_err": fd_err, "perm_err": perm_err},
                )
            except Exception as exc:
                record("execution_jacobian", ename, False, f"{type(exc).__name__}: {exc}")

        # ------------------------------------------------------------------
        # Family 4: Exact Determinism & Cross-Cell Statelessness
        # ------------------------------------------------------------------
        # Keep determinism probes disjoint from scored acquisitions.
        cohorts.BASE_SEED, saved_seed = 919100807, cohorts.BASE_SEED
        try:
            det_cell = cohorts.generate_cohort(0).cells[0]
            other_cell = cohorts.generate_cohort(5).cells[7]
        finally:
            cohorts.BASE_SEED = saved_seed
        controls = (det_cell.history, det_cell.monitors, det_cell.sd)
        try:
            blk1 = cell_mod.Cell().double().eval()
            blk1.load_state_dict(det_cell.block_state)
            C1 = corrections(diff_mod.Profile(), controls)
            W1 = diff_mod.Profile().plan(blk1, det_cell.rna.clone(), det_cell.atac.clone(), cohorts.DEGREE)
            S1 = blk1.sparse(det_cell.rna[:3].clone(), det_cell.atac[:3].clone(), W1.clone())

            # Interleaved unrelated cell to detect hidden caching or global state mutation
            blk_mid = cell_mod.Cell().double().eval()
            blk_mid.load_state_dict(other_cell.block_state)
            corrections(diff_mod.Profile(), (other_cell.history, other_cell.monitors, other_cell.sd))
            W_mid = diff_mod.Profile().plan(blk_mid, other_cell.rna.clone(), other_cell.atac.clone(), cohorts.DEGREE)
            _ = blk_mid.sparse(other_cell.rna[:3].clone(), other_cell.atac[:3].clone(), W_mid.clone())

            blk2 = cell_mod.Cell().double().eval()
            blk2.load_state_dict(det_cell.block_state)
            C2 = corrections(diff_mod.Profile(), controls)
            W2 = diff_mod.Profile().plan(blk2, det_cell.rna.clone(), det_cell.atac.clone(), cohorts.DEGREE)
            S2 = blk2.sparse(det_cell.rna[:3].clone(), det_cell.atac[:3].clone(), W2.clone())

            exact_same = torch.equal(C1,C2) and bool(torch.equal(W1, W2)) and all(bool(torch.equal(a, b)) for a, b in zip(S1, S2))
            parent_det_digest = hashlib.sha256(
                C1.numpy().tobytes() + W1.contiguous().numpy().tobytes() + b"".join(t.contiguous().numpy().tobytes() for t in S1)
            ).hexdigest()
            record(
                "determinism_statelessness",
                "interleaved_fresh_instance_exact_match",
                exact_same,
                f"digest={parent_det_digest[:16]}",
            )
        except Exception as exc:
            parent_det_digest = ""
            record("determinism_statelessness", "interleaved_fresh_instance_exact_match", False, f"{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------
    # Families 5, 6, 7, 8: 12-Cohort Concurrent Replay Evaluation
    # ------------------------------------------------------------------
    det_payload = {
        "controls": controls,
        "block_state": det_cell.block_state,
        "rna": det_cell.rna,
        "atac": det_cell.atac,
    }
    split_0 = list(range(0, 12, 2))  # 6 cohorts on worker 0
    split_1 = list(range(1, 12, 2))  # 6 cohorts on worker 1

    try:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=2) as pool:
            worker_outputs = pool.map(
                _worker_star,
                [(split_0, det_payload), (split_1, det_payload)],
            )
    except Exception as exc:
        record("fidelity_response_sensitivity", "worker_pool_execution", False, f"{type(exc).__name__}: {exc}")
        return _finalize(cases, families, t0)

    cross_worker_same = (
        bool(parent_det_digest)
        and worker_outputs[0]["det_digest"] == parent_det_digest
        and worker_outputs[1]["det_digest"] == parent_det_digest
    )
    record(
        "determinism_statelessness",
        "cross_worker_exact_determinism",
        cross_worker_same,
        f"w0={worker_outputs[0]['det_digest'][:12]}, w1={worker_outputs[1]['det_digest'][:12]}",
    )

    all_cohorts: Dict[int, Dict[str, Any]] = {}
    for wout in worker_outputs:
        all_cohorts.update(wout["cohort_results"])

    all_cells_ok = all(all_cohorts[i]["ok"] for i in range(12))
    failed_cohort_msgs = [
        f"{all_cohorts[i]['name']}: {'; '.join(all_cohorts[i]['failures'][:2])}"
        for i in range(12)
        if not all_cohorts[i]["ok"]
    ]
    record(
        "fidelity_response_sensitivity",
        "all_960_cells_valid_and_reconstructed",
        all_cells_ok,
        "ok" if all_cells_ok else " | ".join(failed_cohort_msgs[:4]),
        {
            "max_sparse_err": max(all_cohorts[i]["max_sparse_err"] for i in range(12)),
            "max_rna_sum_err": max(all_cohorts[i]["max_rna_sum_err"] for i in range(12)),
        },
    )

    summary_metrics: Dict[str, Dict[str, Any]] = {}
    for mkey, bounds in CEILINGS.items():
        if mkey in ("shared", "private"):
            fam = "technical_calibration"
        elif mkey in ("response", "sensitivity"):
            fam = "fidelity_response_sensitivity"
        elif mkey == "conditional_contrast":
            fam = "fidelity_conditional_contrast"
        else:
            fam = "fidelity_decoded_assay"

        vals = [float(np.mean([all_cohorts[i]["means"][mkey] for i in pair]))
                for _,pair,*_ in REGIMES]
        finite_all = all(math.isfinite(v) for v in vals)
        pooled = float(np.mean(vals)) if finite_all else float("inf")
        worst = float(np.max(vals)) if finite_all else float("inf")
        worst_idx = int(np.argmax(vals)) if finite_all else -1
        worst_name = REGIMES[worst_idx][0] if worst_idx >= 0 else "none"

        pooled_ok = all_cells_ok and finite_all and (pooled <= bounds["pooled"])
        worst_ok = all_cells_ok and finite_all and (worst <= bounds["worst"])

        pooled_headroom = (bounds["pooled"] - pooled) / bounds["pooled"] if finite_all else float("-inf")
        worst_headroom = (bounds["worst"] - worst) / bounds["worst"] if finite_all else float("-inf")

        summary_metrics[mkey] = {
            "pooled": pooled,
            "pooled_ceiling": bounds["pooled"],
            "pooled_headroom_pct": round(100.0 * pooled_headroom, 2) if math.isfinite(pooled_headroom) else None,
            "worst": worst,
            "worst_ceiling": bounds["worst"],
            "worst_headroom_pct": round(100.0 * worst_headroom, 2) if math.isfinite(worst_headroom) else None,
            "worst_regime": worst_name,
            "per_regime": {reg[0]: value for reg,value in zip(REGIMES,vals)},
        }

        record(
            fam,
            f"{mkey}_pooled",
            pooled_ok,
            f"{pooled:.6f} <= {bounds['pooled']} (headroom={100.0 * pooled_headroom:.1f}%)",
            {"value": pooled, "ceiling": bounds["pooled"]},
        )
        record(
            fam,
            f"{mkey}_worst_regime",
            worst_ok,
            f"{worst:.6f} <= {bounds['worst']} on {worst_name} (headroom={100.0 * worst_headroom:.1f}%)",
            {"value": worst, "ceiling": bounds["worst"], "worst_regime": worst_name},
        )

    # Family 8: Resource Budget & Hygiene
    parent_mib = read_vmhwm_mib()
    w0_mib = float(worker_outputs[0]["worker_vmhwm_mib"])
    w1_mib = float(worker_outputs[1]["worker_vmhwm_mib"])
    total_rss_mib = parent_mib + 2.0 * max(w0_mib, w1_mib)
    record(
        "resource_budget",
        "peak_rss_under_2048_mib",
        total_rss_mib < MEMORY_LIMIT_MIB,
        f"parent={parent_mib:.1f} MiB + 2*max({w0_mib:.1f}, {w1_mib:.1f}) = {total_rss_mib:.1f} MiB < {MEMORY_LIMIT_MIB}",
        {"parent_mib": parent_mib, "worker0_mib": w0_mib, "worker1_mib": w1_mib, "total_mib": total_rss_mib},
    )

    max_extra_children = max(worker_outputs[0]["max_extra_children"], worker_outputs[1]["max_extra_children"])
    record(
        "resource_budget",
        "no_extra_child_processes",
        max_extra_children == 0,
        f"max_extra_children={max_extra_children}",
    )

    return _finalize(cases, families, t0, summary_metrics=summary_metrics, cohort_table=all_cohorts)


def _finalize(
    cases: List[Dict[str, Any]],
    families: Dict[str, Dict[str, Any]],
    t0: float,
    summary_metrics: Dict[str, Any] | None = None,
    cohort_table: Dict[int, Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    total = len(cases)
    passed = sum(1 for c in cases if c["pass"])
    failed = total - passed
    return {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": 1.0 if (total > 0 and failed == 0) else 0.0,
        "elapsed_sec": round(time.monotonic() - t0, 3),
        "families": families,
        "summary_metrics": summary_metrics or {},
        "panels": cohort_table or {},
        "cases": cases,
    }


def json_safe(item):
    if isinstance(item, float) and not math.isfinite(item):
        return None
    if isinstance(item, dict):
        return {k: json_safe(v) for k,v in item.items()}
    if isinstance(item, list):
        return [json_safe(v) for v in item]
    return item


def main() -> int:
    log_dir = Path("/logs/verifier")
    log_dir.mkdir(parents=True, exist_ok=True)
    results_path = log_dir / "results.json"
    reward_path = log_dir / "reward.txt"

    try:
        report = run_all_checks()
    except Exception as exc:
        report = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "elapsed_sec": 0.0,
            "families": {"fatal": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [
                {
                    "family": "fatal",
                    "name": "unhandled_exception",
                    "pass": False,
                    "detail": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                    "metrics": {},
                }
            ],
        }

    reward_val = 1.0 if report.get("reward", 0.0) == 1.0 else 0.0
    results_path.write_text(json.dumps(json_safe(report), allow_nan=False, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    reward_path.write_text(f"{reward_val:.1f}\n", encoding="utf-8")

    print(
        f"[verifier] reward={reward_val:.1f} pass={report['counts']['pass']}/{report['counts']['total']} "
        f"elapsed={report.get('elapsed_sec', 0.0):.2f}s"
    )
    for mkey, mval in report.get("summary_metrics", {}).items():
        print(
            f"  {mkey:22s}: pooled={mval['pooled']:.6f} (<= {mval['pooled_ceiling']}, headroom={mval['pooled_headroom_pct']}%) | "
            f"worst={mval['worst']:.6f} (<= {mval['worst_ceiling']}, headroom={mval['worst_headroom_pct']}%, {mval['worst_regime']})"
        )
    for c in report["cases"]:
        if not c["pass"]:
            print(f"  FAIL [{c['family']}] {c['name']}: {c['detail']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
