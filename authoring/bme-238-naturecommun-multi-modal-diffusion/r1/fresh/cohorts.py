"""Independent hidden cohort generator and frozen reference operators."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from backbone import CrossAttentionBlock_cell, Decoder, GaussianDiffusion

N_FEATURES = 24
T_STEPS = 5
DEGREE = 8
MIN_DEGREE = 4
N_GENES = 144
N_PEAKS = 288
CELLS_PER_COHORT = 64

CEILINGS: Dict[str, Tuple[float, float]] = {
    "rna_response": (0.0108, 0.0179),
    "atac_response": (0.0109, 0.0182),
    "rna_sensitivity": (0.0418, 0.0688),
    "atac_sensitivity": (0.0416, 0.0686),
    "contrast": (0.0186, 0.0325),
    "assay_error": (0.00267, 0.00456),
}


@dataclass(frozen=True)
class CohortSpec:
    cohort_id: str
    seed: int
    cR: float
    cA: float
    sR: float
    sA: float
    steps: Tuple[int, int, int, int, int]
    mix_weights: Tuple[float, ...]
    lib_log_mean: float
    lib_log_sd: float
    nb_dispersion: float
    acc_bias_shift: float
    signal_strength: float
    modality_discordance: float
    clean_scale_r: float
    clean_scale_a: float


COHORT_SPECS: List[CohortSpec] = [
    CohortSpec(
        cohort_id="c00_balanced_multiome",
        seed=99178301,
        cR=0.26, cA=0.28, sR=0.8, sA=0.8,
        steps=(720, 480, 280, 120, 15),
        mix_weights=(0.35, 0.35, 0.30),
        lib_log_mean=math.log(2500.0), lib_log_sd=0.35,
        nb_dispersion=5.0, acc_bias_shift=0.0,
        signal_strength=1.0, modality_discordance=0.30,
        clean_scale_r=1.0, clean_scale_a=1.0,
    ),
    CohortSpec(
        cohort_id="c01_shallow_dropout_rna",
        seed=99178302,
        cR=0.34, cA=-0.24, sR=0.8, sA=-0.8,
        steps=(820, 540, 310, 140, 20),
        mix_weights=(0.55, 0.45),
        lib_log_mean=math.log(260.0), lib_log_sd=0.45,
        nb_dispersion=1.5, acc_bias_shift=-0.8,
        signal_strength=0.9, modality_discordance=0.35,
        clean_scale_r=0.9, clean_scale_a=0.9,
    ),
    CohortSpec(
        cohort_id="c02_deep_open_chromatin",
        seed=99178303,
        cR=-0.29, cA=0.35, sR=-0.8, sA=0.8,
        steps=(580, 400, 240, 105, 12),
        mix_weights=(0.25, 0.25, 0.25, 0.25),
        lib_log_mean=math.log(12000.0), lib_log_sd=0.30,
        nb_dispersion=15.0, acc_bias_shift=0.9,
        signal_strength=1.15, modality_discordance=0.25,
        clean_scale_r=1.1, clean_scale_a=1.1,
    ),
    CohortSpec(
        cohort_id="c03_rare_subpopulation",
        seed=99178304,
        cR=0.40, cA=0.37, sR=0.8, sA=0.8,
        steps=(680, 440, 245, 95, 8),
        mix_weights=(0.65, 0.20, 0.10, 0.05),
        lib_log_mean=math.log(1800.0), lib_log_sd=0.40,
        nb_dispersion=4.0, acc_bias_shift=0.2,
        signal_strength=1.45, modality_discordance=0.30,
        clean_scale_r=1.25, clean_scale_a=1.2,
    ),
    CohortSpec(
        cohort_id="c04_asymmetric_rna_dominant",
        seed=99178305,
        cR=0.45, cA=0.18, sR=-0.8, sA=-0.8,
        steps=(780, 510, 285, 125, 18),
        mix_weights=(0.40, 0.35, 0.25),
        lib_log_mean=math.log(3200.0), lib_log_sd=0.35,
        nb_dispersion=6.0, acc_bias_shift=-0.2,
        signal_strength=1.0, modality_discordance=0.30,
        clean_scale_r=1.05, clean_scale_a=0.95,
    ),
    CohortSpec(
        cohort_id="c05_asymmetric_atac_dominant",
        seed=99178306,
        cR=-0.18, cA=-0.45, sR=0.8, sA=-0.8,
        steps=(760, 495, 275, 115, 10),
        mix_weights=(0.30, 0.40, 0.30),
        lib_log_mean=math.log(2100.0), lib_log_sd=0.35,
        nb_dispersion=3.0, acc_bias_shift=0.3,
        signal_strength=1.0, modality_discordance=0.35,
        clean_scale_r=0.95, clean_scale_a=1.05,
    ),
    CohortSpec(
        cohort_id="c06_antagonistic_coupling",
        seed=99178307,
        cR=0.39, cA=-0.38, sR=-0.8, sA=0.8,
        steps=(560, 380, 215, 95, 5),
        mix_weights=(0.25, 0.20, 0.20, 0.20, 0.15),
        lib_log_mean=math.log(1500.0), lib_log_sd=0.45,
        nb_dispersion=2.0, acc_bias_shift=-0.4,
        signal_strength=1.2, modality_discordance=0.40,
        clean_scale_r=1.1, clean_scale_a=1.1,
    ),
    CohortSpec(
        cohort_id="c07_weak_signal_early_noise",
        seed=99178308,
        cR=0.26, cA=0.33, sR=0.8, sA=0.8,
        steps=(920, 680, 450, 250, 90),
        mix_weights=(0.50, 0.50),
        lib_log_mean=math.log(550.0), lib_log_sd=0.40,
        nb_dispersion=2.5, acc_bias_shift=-1.0,
        signal_strength=0.60, modality_discordance=0.35,
        clean_scale_r=0.80, clean_scale_a=0.80,
    ),
    CohortSpec(
        cohort_id="c08_strong_signal_late_denoise",
        seed=99178309,
        cR=-0.39, cA=-0.36, sR=-0.8, sA=-0.8,
        steps=(310, 210, 130, 55, 0),
        mix_weights=(0.50, 0.50),
        lib_log_mean=math.log(8000.0), lib_log_sd=0.25,
        nb_dispersion=10.0, acc_bias_shift=0.5,
        signal_strength=1.70, modality_discordance=0.20,
        clean_scale_r=1.45, clean_scale_a=1.45,
    ),
    CohortSpec(
        cohort_id="c09_full_horizon_clock",
        seed=99178310,
        cR=0.38, cA=0.41, sR=0.8, sA=-0.8,
        steps=(999, 580, 240, 75, 0),
        mix_weights=(0.35, 0.30, 0.20, 0.15),
        lib_log_mean=math.log(1400.0), lib_log_sd=0.45,
        nb_dispersion=3.5, acc_bias_shift=-0.3,
        signal_strength=1.05, modality_discordance=0.35,
        clean_scale_r=1.0, clean_scale_a=1.0,
    ),
    CohortSpec(
        cohort_id="c10_discordant_assays",
        seed=99178311,
        cR=-0.34, cA=0.36, sR=-0.8, sA=0.8,
        steps=(680, 450, 255, 108, 16),
        mix_weights=(0.34, 0.33, 0.33),
        lib_log_mean=math.log(6000.0), lib_log_sd=0.35,
        nb_dispersion=2.0, acc_bias_shift=-1.2,
        signal_strength=0.85, modality_discordance=0.95,
        clean_scale_r=1.1, clean_scale_a=0.95,
    ),
    CohortSpec(
        cohort_id="c11_weak_coupling_heavy_tail",
        seed=99178312,
        cR=0.15, cA=-0.15, sR=0.8, sA=0.8,
        steps=(880, 600, 350, 160, 30),
        mix_weights=(0.25, 0.20, 0.18, 0.15, 0.12, 0.10),
        lib_log_mean=math.log(2800.0), lib_log_sd=0.85,
        nb_dispersion=1.8, acc_bias_shift=0.1,
        signal_strength=0.95, modality_discordance=0.40,
        clean_scale_r=0.95, clean_scale_a=0.95,
    ),
]


def _pair_with_dot(rng: np.random.Generator, target_dot: float, dim: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    u = rng.normal(size=dim)
    u /= np.linalg.norm(u)
    v = rng.normal(size=dim)
    v -= float(np.dot(v, u)) * u
    v /= np.linalg.norm(v)
    norm_a = float(rng.uniform(0.9, 1.4))
    alpha = target_dot / norm_a
    beta = float(rng.uniform(0.5, 1.2))
    a = norm_a * u
    b = alpha * u + beta * v
    return a.astype(np.float64), b.astype(np.float64)


def make_block_state_dict(
    rng: np.random.Generator, cR: float, cA: float, sR: float, sA: float
) -> Dict[str, np.ndarray]:
    qR, kA = _pair_with_dot(rng, 8.0 * cR, 64)
    qA, kR = _pair_with_dot(rng, 8.0 * cA, 64)
    tR, vA = _pair_with_dot(rng, sR, 64)
    tA, vR = _pair_with_dot(rng, sA, 64)
    return {
        "q_rna.weight": qR[:, None].copy(),
        "k_atac.weight": kA[:, None].copy(),
        "q_atac.weight": qA[:, None].copy(),
        "k_rna.weight": kR[:, None].copy(),
        "trans_rna.weight": tR[None, :].copy(),
        "v_atac.weight": vA[:, None].copy(),
        "trans_atac.weight": tA[None, :].copy(),
        "v_rna.weight": vR[:, None].copy(),
    }


def load_block_weights(block: CrossAttentionBlock_cell, weights: Dict[str, np.ndarray]) -> None:
    with torch.no_grad():
        for name, param in block.named_parameters():
            param.copy_(torch.from_numpy(weights[name]).to(dtype=torch.float64))


def make_diagnostic_heads(
    rng: np.random.Generator,
    n_features: int = N_FEATURES,
    n_genes: int = N_GENES,
    n_peaks: int = N_PEAKS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    er = rng.normal(size=(n_genes, n_features)).astype(np.float64)
    er /= np.linalg.norm(er, axis=0, keepdims=True)
    er *= 0.7 * math.sqrt(n_genes / n_features)
    br = rng.normal(0.0, 0.4, size=n_genes).astype(np.float64)

    ea = rng.normal(size=(n_peaks, n_features)).astype(np.float64)
    ea /= np.linalg.norm(ea, axis=0, keepdims=True)
    ea *= 0.7 * math.sqrt(n_peaks / n_features)
    ba = rng.normal(-2.0, 0.5, size=n_peaks).astype(np.float64)
    return er, br, ea, ba


def build_decoder(er: np.ndarray, br: np.ndarray, ea: np.ndarray, ba: np.ndarray) -> Decoder:
    n_genes, n_features = er.shape
    n_peaks = ea.shape[0]
    head_r = nn.Linear(n_features, n_genes, bias=True).double()
    head_a = nn.Linear(n_features, n_peaks, bias=True).double()
    with torch.no_grad():
        head_r.weight.copy_(torch.from_numpy(er))
        head_r.bias.copy_(torch.from_numpy(br))
        head_a.weight.copy_(torch.from_numpy(ea))
        head_a.bias.copy_(torch.from_numpy(ba))
    return Decoder({"rna": head_r, "atac": head_a}).double().eval()


def frozen_path(gd: GaussianDiffusion, clean: torch.Tensor, noise: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
    x = clean.expand(len(steps), -1)
    y = gd.q_sample(x, steps, noise.expand_as(x))
    return F.layer_norm(y, (y.shape[-1],), eps=1e-8)


def generate_cohort(spec: CohortSpec, n_cells: int = CELLS_PER_COHORT) -> Dict[str, object]:
    rng = np.random.default_rng(spec.seed)
    gd = GaussianDiffusion()
    er, br, ea, ba = make_diagnostic_heads(rng, N_FEATURES, N_GENES, N_PEAKS)
    block_weights = make_block_state_dict(rng, spec.cR, spec.cA, spec.sR, spec.sA)

    n_types = len(spec.mix_weights)
    mix_p = np.array(spec.mix_weights, dtype=np.float64)
    mix_p /= mix_p.sum()
    centroids = rng.normal(0.0, 0.9, size=(n_types, N_FEATURES))
    steps_t = torch.tensor(list(spec.steps), dtype=torch.long)

    cells = []
    for cell_idx in range(n_cells):
        ctype = int(rng.choice(n_types, p=mix_p))
        z_shared = centroids[ctype] + rng.normal(0.0, 0.75, size=N_FEATURES)
        u_r = spec.signal_strength * z_shared + spec.modality_discordance * rng.normal(size=N_FEATURES)
        u_a = spec.signal_strength * z_shared + spec.modality_discordance * rng.normal(size=N_FEATURES)

        # Overdispersed RNA counts (Gamma-Poisson NB)
        lib_target = float(np.exp(rng.normal(spec.lib_log_mean, spec.lib_log_sd)))
        lib_target = max(20.0, min(lib_target, 50000.0))
        logits_r = er @ u_r + br
        logits_r -= logits_r.max()
        probs_r = np.exp(logits_r)
        probs_r /= probs_r.sum()
        mu_r = lib_target * probs_r
        rates_r = rng.gamma(shape=spec.nb_dispersion, scale=np.maximum(mu_r / spec.nb_dispersion, 1e-12))
        counts = rng.poisson(rates_r).astype(np.float64)
        lib_s = max(1.0, float(counts.sum()))

        # Binary ATAC peak calls
        logits_a = ea @ u_a + ba + spec.acc_bias_shift
        probs_a = 1.0 / (1.0 + np.exp(-np.clip(logits_a, -30.0, 30.0)))
        peaks = rng.binomial(1, probs_a).astype(np.float64)

        # Separate assay embeddings using tied matrices
        log_r = np.log1p(counts / lib_s * 1e4)
        emb_r = (log_r - log_r.mean()) @ er
        emb_r = (emb_r - emb_r.mean()) / (np.std(emb_r) + 1e-8) * spec.clean_scale_r

        emb_a = (peaks - peaks.mean()) @ ea
        emb_a = (emb_a - emb_a.mean()) / (np.std(emb_a) + 1e-8) * spec.clean_scale_a

        noise_r = rng.normal(size=N_FEATURES).astype(np.float64)
        noise_a = rng.normal(size=N_FEATURES).astype(np.float64)

        rna = frozen_path(gd, torch.from_numpy(emb_r), torch.from_numpy(noise_r), steps_t)
        atac = frozen_path(gd, torch.from_numpy(emb_a), torch.from_numpy(noise_a), steps_t)

        # Sanity invariants from CONTRACT.md
        assert rna.shape == (T_STEPS, N_FEATURES) and rna.dtype == torch.float64
        assert atac.shape == (T_STEPS, N_FEATURES) and atac.dtype == torch.float64
        assert torch.isfinite(rna).all() and torch.isfinite(atac).all()
        assert float(rna.mean(dim=1).abs().max()) < 1e-12
        assert float(atac.mean(dim=1).abs().max()) < 1e-12
        assert float(rna.var(dim=1, unbiased=False).max()) <= 1.0 + 1e-12
        assert float(atac.var(dim=1, unbiased=False).max()) <= 1.0 + 1e-12

        cells.append({
            "cell_idx": cell_idx,
            "rna": rna.numpy(),
            "atac": atac.numpy(),
            "lib_s": lib_s,
        })

    return {
        "cohort_id": spec.cohort_id,
        "cR": spec.cR,
        "cA": spec.cA,
        "sR": spec.sR,
        "sA": spec.sA,
        "steps": list(spec.steps),
        "block_weights": block_weights,
        "er": er,
        "br": br,
        "ea": ea,
        "ba": ba,
        "cells": cells,
    }


def extract_block_scalars(block: CrossAttentionBlock_cell) -> Tuple[float, float, float, float]:
    with torch.no_grad():
        cR = float(torch.dot(block.q_rna.weight.reshape(-1), block.k_atac.weight.reshape(-1)) / 8.0)
        cA = float(torch.dot(block.q_atac.weight.reshape(-1), block.k_rna.weight.reshape(-1)) / 8.0)
        sR = float(torch.dot(block.trans_rna.weight.reshape(-1), block.v_atac.weight.reshape(-1)))
        sA = float(torch.dot(block.trans_atac.weight.reshape(-1), block.v_rna.weight.reshape(-1)))
    return cR, cA, sR, sA


def reference_forward_and_diag(
    block: CrossAttentionBlock_cell,
    rna: torch.Tensor,
    atac: torch.Tensor,
    W: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent frozen operator reconstruction using exact block projections."""
    with torch.no_grad():
        r_dense, a_dense, _, _, p_r_dense, p_a_dense = block._forward(
            rna.unsqueeze(1), atac.unsqueeze(1)
        )
        cR, cA, sR, sA = extract_block_scalars(block)

        if W is None:
            pr = p_r_dense
            pa = p_a_dense
            R = r_dense.squeeze(1)
            A = a_dense.squeeze(1)
        else:
            w0 = W[0]  # (N, N), RNA row, ATAC col
            w1_t = W[1].transpose(0, 1)  # (N, N), ATAC row, RNA col
            pr_num = p_r_dense * w0.unsqueeze(0)
            pr = pr_num / pr_num.sum(dim=-1, keepdim=True)
            pa_num = p_a_dense * w1_t.unsqueeze(0)
            pa = pa_num / pa_num.sum(dim=-1, keepdim=True)

            # Reconstruct exact residual states through the block's value & output projections
            v_atac = block.v_atac(atac.unsqueeze(-1))  # (T, N, 64)
            v_rna = block.v_rna(rna.unsqueeze(-1))     # (T, N, 64)
            rna_new = torch.matmul(pr, v_atac)
            atac_new = torch.matmul(pa, v_rna)
            R = rna + block.trans_rna(rna_new).squeeze(-1)
            A = atac + block.trans_atac(atac_new).squeeze(-1)

        mu_y = (pr * atac.unsqueeze(1)).sum(dim=-1)
        var_y = (pr * (atac.unsqueeze(1) - mu_y.unsqueeze(-1)) ** 2).sum(dim=-1)
        mu_x = (pa * rna.unsqueeze(1)).sum(dim=-1)
        var_x = (pa * (rna.unsqueeze(1) - mu_x.unsqueeze(-1)) ** 2).sum(dim=-1)

        DR = 1.0 + (sR * cR) * var_y
        DA = 1.0 + (sA * cA) * var_x
    return R, A, DR, DA


def finite_diff_diag(
    block: CrossAttentionBlock_cell,
    rna: torch.Tensor,
    atac: torch.Tensor,
    W: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Central finite-difference verification of own-input diagonal derivatives."""
    T, N = rna.shape
    dr_fd = torch.zeros((T, N), dtype=torch.float64)
    da_fd = torch.zeros((T, N), dtype=torch.float64)
    with torch.no_grad():
        for t in range(T):
            for i in range(N):
                rp = rna.clone()
                rm = rna.clone()
                rp[t, i] += eps
                rm[t, i] -= eps
                Rp, _, _, _ = reference_forward_and_diag(block, rp, atac, W)
                Rm, _, _, _ = reference_forward_and_diag(block, rm, atac, W)
                dr_fd[t, i] = (Rp[t, i] - Rm[t, i]) / (2.0 * eps)

                ap = atac.clone()
                am = atac.clone()
                ap[t, i] += eps
                am[t, i] -= eps
                _, Ap, _, _ = reference_forward_and_diag(block, rna, ap, W)
                _, Am, _, _ = reference_forward_and_diag(block, rna, am, W)
                da_fd[t, i] = (Ap[t, i] - Am[t, i]) / (2.0 * eps)
    return dr_fd, da_fd


def validate_plan_tensor(
    W: object,
    n_features: int,
    degree: int,
    enforce_min_degree: bool = True,
) -> Tuple[bool, str]:
    if not isinstance(W, torch.Tensor):
        return False, f"plan did not return torch.Tensor (got {type(W).__name__})"
    if W.device.type != "cpu":
        return False, f"plan tensor must be on CPU (got {W.device})"
    if W.dtype != torch.float64:
        return False, f"plan tensor dtype must be torch.float64 (got {W.dtype})"
    if tuple(W.shape) != (2, n_features, n_features):
        return False, f"plan tensor shape must be (2,{n_features},{n_features}) (got {tuple(W.shape)})"
    if not bool(torch.isfinite(W).all()):
        return False, "plan tensor contains non-finite values"
    if float(W.min().item()) < 0.0:
        return False, f"plan tensor contains negative value {float(W.min().item())}"

    pos0 = W[0] > 0.0
    pos1 = W[1] > 0.0
    if not bool(torch.equal(pos0, pos1)):
        return False, "W[0] and W[1] do not have identical positive support"

    nnz = int(pos0.sum().item())
    expected_nnz = n_features * degree
    if nnz != expected_nnz:
        return False, f"expected {expected_nnz} positive pairs, got {nnz}"

    min_w0 = float(W[0][pos0].min().item())
    min_w1 = float(W[1][pos1].min().item())
    if min_w0 < 1e-7 or min_w1 < 1e-7:
        return False, f"present weight below 1e-7 (min W0={min_w0:.3e}, min W1={min_w1:.3e})"

    row_err = float((W[0].sum(dim=1) - 1.0).abs().max().item())
    col_err = float((W[1].sum(dim=0) - 1.0).abs().max().item())
    if row_err > 1e-9 or col_err > 1e-9:
        return False, f"normalization error > 1e-9 (row_err={row_err:.3e}, col_err={col_err:.3e})"

    if enforce_min_degree:
        min_rdeg = int(pos0.sum(dim=1).min().item())
        min_cdeg = int(pos0.sum(dim=0).min().item())
        if min_rdeg < MIN_DEGREE or min_cdeg < MIN_DEGREE:
            return False, f"min degree violation (min_row={min_rdeg}, min_col={min_cdeg}, required>={MIN_DEGREE})"

    return True, "ok"


def validate_sparse_output(
    out: object,
    t_steps: int,
    n_features: int,
    R_ref: torch.Tensor,
    A_ref: torch.Tensor,
    DR_ref: torch.Tensor,
    DA_ref: torch.Tensor,
) -> Tuple[bool, float, str]:
    if not isinstance(out, tuple) or len(out) != 4:
        return False, float("inf"), f"sparse must return a 4-tuple (got {type(out).__name__})"
    for idx, t in enumerate(out):
        if not isinstance(t, torch.Tensor):
            return False, float("inf"), f"sparse output[{idx}] is not a torch.Tensor"
        if t.device.type != "cpu":
            return False, float("inf"), f"sparse output[{idx}] not on CPU ({t.device})"
        if t.dtype != torch.float64:
            return False, float("inf"), f"sparse output[{idx}] dtype {t.dtype} != float64"
        if tuple(t.shape) != (t_steps, n_features):
            return False, float("inf"), f"sparse output[{idx}] shape {tuple(t.shape)} != ({t_steps},{n_features})"
        if not bool(torch.isfinite(t).all()):
            return False, float("inf"), f"sparse output[{idx}] contains non-finite values"

    R, A, DR, DA = out
    max_diff = max(
        float((R - R_ref).abs().max().item()),
        float((A - A_ref).abs().max().item()),
        float((DR - DR_ref).abs().max().item()),
        float((DA - DA_ref).abs().max().item()),
    )
    if max_diff > 1e-8:
        return False, max_diff, f"sparse discrepancy {max_diff:.3e} > 1e-8"
    return True, max_diff, "ok"


def replay(block, candidate, rna, atac, W):
    """Drive the next step only from the frozen replay. Lane order J, R-fixed, A-fixed."""
    carry = rna.new_zeros(2, 3, N_FEATURES)
    free = rna.new_tensor([[1, 0, 1], [1, 1, 0]])[:, :, None]
    trace, max_diff = [], 0.0
    for base in torch.stack((rna, atac), 1):
        current = base[:, None, :] + carry
        ref = reference_forward_and_diag(block, *current, W)
        if W is not None:
            inputs = [x.clone() for x in (*current, W)]
            out = candidate.sparse(*inputs)
            if any(not torch.equal(x, y) for x, y in zip(inputs, (*current, W))):
                raise ValueError("sparse changed a replay input")
            ok, diff, msg = validate_sparse_output(out, 3, N_FEATURES, *ref)
            if not ok:
                raise ValueError(msg)
            max_diff = max(max_diff, diff)
        trace.append(torch.stack(ref))
        carry = 1.15 * free * torch.tanh(trace[-1][:2] - base[:, None, :])
    return torch.stack(trace, dim=1), max_diff


def compute_cell_scores(block, decoder, lib_s, dense, sparse):
    cR, cA, _, _ = extract_block_scalars(block)
    def rms(x):
        return x.square().mean().sqrt().item()

    dr, da, jr, ja = sparse - dense
    rna_resp, atac_resp = rms(dr) / 0.8, rms(da) / 0.8
    rna_sens = rms(jr) / (0.8 * abs(cR))
    atac_sens = rms(ja) / (0.8 * abs(cA))
    # How much did observing the other assay change the target state?
    contrast = rms(torch.stack((dr[-2:, 2] - dr[-2:, 0],
                                da[-2:, 1] - da[-2:, 0]))) / 0.8
    R_star, A_star = dense[:2, -2:].flatten(1, 2)
    R_sp, A_sp = sparse[:2, -2:].flatten(1, 2)
    s_tensor = torch.full((R_star.shape[0], 1), float(lib_s), dtype=torch.float64)
    with torch.no_grad():
        dec_star = decoder.decode({"rna": R_star, "atac": A_star}, {"rna": s_tensor, "atac": s_tensor})
        dec_sp = decoder.decode({"rna": R_sp, "atac": A_sp}, {"rna": s_tensor, "atac": s_tensor})

    mu_r_star = dec_star["rna"]
    mu_r_sp = dec_sp["rna"]
    h_star = dec_star["atac"]
    h_sp = dec_sp["atac"]

    # Validate decoder invariants from CONTRACT.md
    for label, mu_r, h in [("dense", mu_r_star, h_star), ("sparse", mu_r_sp, h_sp)]:
        if not bool(torch.isfinite(mu_r).all()) or float(mu_r.min().item()) < 0.0:
            return {}, False, f"{label} RNA decoder means invalid (non-finite or negative)"
        sum_err = float((mu_r.sum(dim=1) - lib_s).abs().max().item())
        if sum_err > 1e-7:
            return {}, False, f"{label} RNA decoder sum error {sum_err:.3e} > 1e-7"
        if not bool(torch.isfinite(h).all()) or float(h.min().item()) < 0.0 or float(h.max().item()) > 1.0:
            return {}, False, f"{label} ATAC peak probabilities outside [0,1] or non-finite"

    p_star = mu_r_star / float(lib_s)
    p_sp = mu_r_sp / float(lib_s)
    hell_sq = 0.5 * torch.sum((torch.sqrt(p_sp) - torch.sqrt(p_star)) ** 2, dim=1)
    brier_sq = torch.mean((h_sp - h_star) ** 2, dim=1)
    assay_err = float(torch.sqrt(torch.mean(hell_sq + brier_sq)).item())

    return {
        "rna_response": rna_resp,
        "atac_response": atac_resp,
        "rna_sensitivity": rna_sens,
        "atac_sensitivity": atac_sens,
        "contrast": contrast,
        "assay_error": assay_err,
    }, True, "ok"
