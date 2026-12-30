"""Independent hidden cohort and interface-probe generator for paired single-cell diffusion profiling."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

import backbone
import drift

BASE_SEED = 3915302640


N_FEATURES = 24
T_LEVELS = 5
DEGREE = 8
N_GENES = 144
N_PEAKS = 288
CELLS_PER_COHORT = 80

COHORT_SPECS: List[Dict] = [
    {
        "name": "C01_balanced_multiome",
        "seed": 20260101,
        "depth_log_mean": math.log(500.0),
        "depth_log_sd": 0.35,
        "overdispersion": 0.45,
        "peak_bias_shift": 0.0,
        "n_clusters": 3,
        "cluster_weights": [0.45, 0.35, 0.20],
        "cluster_scale": 1.0,
        "outlier_prob": 0.0,
        "outlier_scale": 1.0,
        "shared_strength": 0.70,
        "schedule": [840, 620, 410, 190, 20],
        "cR_range": (0.22, 0.34),
        "cA_range": (0.22, 0.34),
        "sign_mode": "mixed",
    },
    {
        "name": "C02_shallow_rna_dropout",
        "seed": 20260102,
        "depth_log_mean": math.log(65.0),
        "depth_log_sd": 0.45,
        "overdispersion": 1.80,
        "peak_bias_shift": -0.2,
        "n_clusters": 3,
        "cluster_weights": [0.40, 0.35, 0.25],
        "cluster_scale": 1.1,
        "outlier_prob": 0.0,
        "outlier_scale": 1.0,
        "shared_strength": 0.65,
        "schedule": [780, 560, 350, 160, 18],
        "cR_range": (0.24, 0.38),
        "cA_range": (0.24, 0.38),
        "sign_mode": "mixed",
    },
    {
        "name": "C03_deep_rna_sharp",
        "seed": 20260103,
        "depth_log_mean": math.log(3200.0),
        "depth_log_sd": 0.30,
        "overdispersion": 0.15,
        "peak_bias_shift": 0.1,
        "n_clusters": 4,
        "cluster_weights": [0.30, 0.30, 0.25, 0.15],
        "cluster_scale": 1.35,
        "outlier_prob": 0.0,
        "outlier_scale": 1.0,
        "shared_strength": 0.78,
        "schedule": [890, 660, 420, 170, 12],
        "cR_range": (0.28, 0.42),
        "cA_range": (0.28, 0.42),
        "sign_mode": "mixed",
    },
    {
        "name": "C04_closed_chromatin",
        "seed": 20260104,
        "depth_log_mean": math.log(450.0),
        "depth_log_sd": 0.35,
        "overdispersion": 0.50,
        "peak_bias_shift": -1.35,
        "n_clusters": 3,
        "cluster_weights": [0.50, 0.30, 0.20],
        "cluster_scale": 1.15,
        "outlier_prob": 0.0,
        "outlier_scale": 1.0,
        "shared_strength": 0.68,
        "schedule": [810, 580, 340, 145, 22],
        "cR_range": (0.25, 0.39),
        "cA_range": (0.25, 0.39),
        "sign_mode": "mixed",
    },
    {
        "name": "C05_open_chromatin",
        "seed": 20260105,
        "depth_log_mean": math.log(600.0),
        "depth_log_sd": 0.35,
        "overdispersion": 0.40,
        "peak_bias_shift": 1.15,
        "n_clusters": 3,
        "cluster_weights": [0.35, 0.35, 0.30],
        "cluster_scale": 1.15,
        "outlier_prob": 0.0,
        "outlier_scale": 1.0,
        "shared_strength": 0.72,
        "schedule": [860, 600, 360, 135, 10],
        "cR_range": (0.32, 0.45),
        "cA_range": (0.32, 0.45),
        "sign_mode": "mixed",
    },
    {
        "name": "C06_rare_outlier_mixture",
        "seed": 20260106,
        "depth_log_mean": math.log(520.0),
        "depth_log_sd": 0.40,
        "overdispersion": 0.60,
        "peak_bias_shift": -0.1,
        "n_clusters": 4,
        "cluster_weights": [0.58, 0.22, 0.12, 0.08],
        "cluster_scale": 1.55,
        "outlier_prob": 0.18,
        "outlier_scale": 2.4,
        "shared_strength": 0.75,
        "schedule": [875, 640, 385, 175, 15],
        "cR_range": (0.32, 0.44),
        "cA_range": (0.32, 0.44),
        "sign_mode": "mixed",
    },
    {
        "name": "C07_weak_cross_signal",
        "seed": 20260107,
        "depth_log_mean": math.log(480.0),
        "depth_log_sd": 0.35,
        "overdispersion": 0.55,
        "peak_bias_shift": 0.0,
        "n_clusters": 3,
        "cluster_weights": [0.34, 0.33, 0.33],
        "cluster_scale": 0.90,
        "outlier_prob": 0.0,
        "outlier_scale": 1.0,
        "shared_strength": 0.22,
        "schedule": [790, 540, 315, 125, 9],
        "cR_range": (0.20, 0.36),
        "cA_range": (0.20, 0.36),
        "sign_mode": "mixed",
    },
    {
        "name": "C08_strong_coregulation",
        "seed": 20260108,
        "depth_log_mean": math.log(900.0),
        "depth_log_sd": 0.30,
        "overdispersion": 0.30,
        "peak_bias_shift": 0.15,
        "n_clusters": 4,
        "cluster_weights": [0.25, 0.25, 0.25, 0.25],
        "cluster_scale": 1.65,
        "outlier_prob": 0.05,
        "outlier_scale": 1.8,
        "shared_strength": 0.92,
        "schedule": [910, 670, 415, 185, 24],
        "cR_range": (0.35, 0.45),
        "cA_range": (0.35, 0.45),
        "sign_mode": "mixed",
    },
    {
        "name": "C09_late_low_noise",
        "seed": 20260109,
        "depth_log_mean": math.log(550.0),
        "depth_log_sd": 0.35,
        "overdispersion": 0.45,
        "peak_bias_shift": 0.0,
        "n_clusters": 3,
        "cluster_weights": [0.40, 0.35, 0.25],
        "cluster_scale": 1.25,
        "outlier_prob": 0.05,
        "outlier_scale": 1.7,
        "shared_strength": 0.72,
        "schedule": [310, 205, 115, 45, 4],
        "cR_range": (0.32, 0.45),
        "cA_range": (0.32, 0.45),
        "sign_mode": "mixed",
    },
    {
        "name": "C10_early_high_noise_drop",
        "seed": 20260110,
        "depth_log_mean": math.log(550.0),
        "depth_log_sd": 0.35,
        "overdispersion": 0.45,
        "peak_bias_shift": 0.0,
        "n_clusters": 3,
        "cluster_weights": [0.40, 0.35, 0.25],
        "cluster_scale": 1.25,
        "outlier_prob": 0.05,
        "outlier_scale": 1.7,
        "shared_strength": 0.72,
        "schedule": [985, 880, 720, 360, 35],
        "cR_range": (0.30, 0.44),
        "cA_range": (0.30, 0.44),
        "sign_mode": "mixed",
    },
    {
        "name": "C11_asymmetric_coupling",
        "seed": 20260111,
        "depth_log_mean": math.log(500.0),
        "depth_log_sd": 0.35,
        "overdispersion": 0.45,
        "peak_bias_shift": 0.0,
        "n_clusters": 3,
        "cluster_weights": [0.40, 0.30, 0.30],
        "cluster_scale": 1.20,
        "outlier_prob": 0.0,
        "outlier_scale": 1.0,
        "shared_strength": 0.70,
        "schedule": [835, 605, 365, 155, 14],
        "cR_range": (0.15, 0.45),
        "cA_range": (0.15, 0.45),
        "sign_mode": "asymmetric",
    },
    {
        "name": "C12_high_coupling_sign_stress",
        "seed": 20260112,
        "depth_log_mean": math.log(650.0),
        "depth_log_sd": 0.35,
        "overdispersion": 0.40,
        "peak_bias_shift": -0.1,
        "n_clusters": 4,
        "cluster_weights": [0.30, 0.25, 0.25, 0.20],
        "cluster_scale": 1.35,
        "outlier_prob": 0.08,
        "outlier_scale": 1.9,
        "shared_strength": 0.75,
        "schedule": [925, 665, 395, 150, 6],
        "cR_range": (0.41, 0.45),
        "cA_range": (0.41, 0.45),
        "sign_mode": "cycle16",
    },
]


@dataclass
class CellCase:
    cohort_idx: int
    cell_idx: int
    rna: torch.Tensor
    atac: torch.Tensor
    lib_size: float
    block_state: Dict[str, torch.Tensor]
    cR: float
    cA: float
    gR: float
    gA: float
    measured: torch.Tensor
    history: torch.Tensor
    monitors: torch.Tensor
    sd: torch.Tensor
    truth: torch.Tensor
    noise: torch.Tensor
    steps: torch.Tensor


@dataclass
class CohortData:
    idx: int
    name: str
    schedule: List[int]
    H_rna: torch.Tensor
    b_rna: torch.Tensor
    H_atac: torch.Tensor
    b_atac: torch.Tensor
    cells: List[CellCase]


def _pair_with_exact_dot(rng: np.random.Generator, target_dot: float, dim: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """Generate two non-collinear random dim-D float64 vectors whose inner product equals target_dot exactly."""
    u = rng.standard_normal(dim)
    u /= np.linalg.norm(u)
    v_raw = rng.standard_normal(dim)
    v_orth = v_raw - np.dot(v_raw, u) * u
    v_orth /= np.linalg.norm(v_orth)

    # Choose norms safely above sqrt(|target_dot|) so cos(theta) is strictly inside (-0.85, 0.85)
    min_prod = max(abs(target_dot) / 0.75, 0.5)
    scale = math.sqrt(min_prod)
    n1 = scale * float(rng.uniform(0.9, 1.35))
    n2 = (min_prod / n1) * float(rng.uniform(1.05, 1.45))
    cos_t = target_dot / (n1 * n2)
    sin_t = math.sqrt(max(0.0, 1.0 - cos_t * cos_t))
    w1 = n1 * u
    w2 = n2 * (cos_t * u + sin_t * v_orth)
    return w1.astype(np.float64), w2.astype(np.float64)


def make_block_state(
    rng: np.random.Generator,
    cR: float,
    cA: float,
    gR: float,
    gA: float,
    feature_dim: int = 64,
) -> Dict[str, torch.Tensor]:
    """Build exact state_dict for CrossAttentionBlock_cell with specified inner products."""
    w_q_rna, w_k_atac = _pair_with_exact_dot(rng, 8.0 * cR, feature_dim)
    w_q_atac, w_k_rna = _pair_with_exact_dot(rng, 8.0 * cA, feature_dim)
    w_trans_rna, w_v_atac = _pair_with_exact_dot(rng, gR, feature_dim)
    w_trans_atac, w_v_rna = _pair_with_exact_dot(rng, gA, feature_dim)

    return {
        "q_rna.weight": torch.from_numpy(w_q_rna.reshape(feature_dim, 1).copy()),
        "k_rna.weight": torch.from_numpy(w_k_rna.reshape(feature_dim, 1).copy()),
        "v_rna.weight": torch.from_numpy(w_v_rna.reshape(feature_dim, 1).copy()),
        "q_atac.weight": torch.from_numpy(w_q_atac.reshape(feature_dim, 1).copy()),
        "k_atac.weight": torch.from_numpy(w_k_atac.reshape(feature_dim, 1).copy()),
        "v_atac.weight": torch.from_numpy(w_v_atac.reshape(feature_dim, 1).copy()),
        "trans_rna.weight": torch.from_numpy(w_trans_rna.reshape(1, feature_dim).copy()),
        "trans_atac.weight": torch.from_numpy(w_trans_atac.reshape(1, feature_dim).copy()),
    }


def _make_diagnostic_head(
    rng: np.random.Generator,
    out_dim: int,
    n_feat: int,
    bias_mean: float,
    bias_sd: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Contract-specified linear diagnostic head: unit-column-norm Gaussian scaled by 0.7*sqrt(out/N)."""
    mat = rng.standard_normal((out_dim, n_feat))
    col_norms = np.linalg.norm(mat, axis=0, keepdims=True)
    mat = mat / np.maximum(col_norms, 1e-12) * (0.7 * math.sqrt(out_dim / float(n_feat)))
    bias = rng.normal(loc=bias_mean, scale=bias_sd, size=(out_dim,))
    return mat.astype(np.float64), bias.astype(np.float64)


def _reference_path(diff: backbone.GaussianDiffusion, clean: torch.Tensor, noise: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
    x = clean.expand(len(steps), -1)
    y = diff.q_sample(x, steps, noise.expand_as(x))
    return F.layer_norm(y, (y.shape[-1],), eps=1e-8)


def _random_orthonormal(rng: np.random.Generator, n: int) -> np.ndarray:
    mat = rng.standard_normal((n, n))
    q, r = np.linalg.qr(mat)
    d = np.sign(np.diag(r))
    d[d == 0] = 1.0
    return (q * d[None, :]).astype(np.float64)


def generate_cohort(cohort_idx: int) -> CohortData:
    """Deterministically generate one cohort of paired single-cell RNA+ATAC trajectories."""
    spec = COHORT_SPECS[cohort_idx]
    rng = np.random.default_rng([BASE_SEED, spec["seed"]])
    controls = np.random.default_rng([BASE_SEED, spec["seed"], 1])
    diff = backbone.GaussianDiffusion()

    H_rna_np, b_rna_np = _make_diagnostic_head(rng, N_GENES, N_FEATURES, 0.0, 0.4)
    H_atac_np, b_atac_np = _make_diagnostic_head(rng, N_PEAKS, N_FEATURES, -2.0, 0.5)

    # Independent modality rotations + feature permutations so feature indices have no correspondence
    rot_rna = _random_orthonormal(rng, N_FEATURES)
    rot_atac = _random_orthonormal(rng, N_FEATURES)
    perm_atac = rng.permutation(N_FEATURES)
    rot_atac = rot_atac[perm_atac]

    n_clusters = spec["n_clusters"]
    cluster_weights = np.array(spec["cluster_weights"], dtype=np.float64)
    cluster_weights /= cluster_weights.sum()
    cluster_centers = rng.standard_normal((n_clusters, N_FEATURES)) * spec["cluster_scale"]

    # Pre-sample raw counts and peaks for all cells, then embed via tied matrices
    raw_clean_rna = []
    raw_clean_atac = []
    lib_sizes = []

    sig = spec["shared_strength"]
    mod_noise = math.sqrt(max(0.0, 1.0 - sig * sig))
    phi = spec["overdispersion"]
    peak_shift = spec["peak_bias_shift"]

    for _ in range(CELLS_PER_COHORT):
        k = int(rng.choice(n_clusters, p=cluster_weights))
        z_shared = cluster_centers[k] + rng.standard_normal(N_FEATURES) * 0.65
        if spec["outlier_prob"] > 0.0 and rng.random() < spec["outlier_prob"]:
            # Rare activated pathway in a subset of latent dimensions
            active = rng.choice(N_FEATURES, size=4, replace=False)
            z_shared = z_shared.copy()
            z_shared[active] += rng.choice([-1.0, 1.0], size=4) * spec["outlier_scale"]

        z_r = sig * (rot_rna @ z_shared) + mod_noise * rng.standard_normal(N_FEATURES)
        z_a = sig * (rot_atac @ z_shared) + mod_noise * rng.standard_normal(N_FEATURES)

        # Overdispersed RNA counts via Gamma-Poisson
        eta_r = H_rna_np @ z_r + b_rna_np
        eta_r = eta_r - np.max(eta_r)
        pi_r = np.exp(eta_r)
        pi_r /= np.sum(pi_r)

        expected_depth = float(np.exp(rng.normal(spec["depth_log_mean"], spec["depth_log_sd"])))
        mu_r = np.maximum(expected_depth * pi_r, 1e-8)
        shape_r = 1.0 / phi
        lam_r = rng.gamma(shape=shape_r, scale=mu_r / shape_r)
        counts_r = rng.poisson(lam_r).astype(np.float64)
        s = float(max(1.0, np.sum(counts_r)))
        lib_sizes.append(s)

        # Binary chromatin peak calls
        eta_a = H_atac_np @ z_a + b_atac_np + peak_shift
        p_a = 1.0 / (1.0 + np.exp(-np.clip(eta_a, -30.0, 30.0)))
        peaks_a = (rng.random(N_PEAKS) < p_a).astype(np.float64)

        # Separately embed observed counts and peaks using tied matrices H_rna and H_atac
        log_rna = np.log1p(1000.0 * counts_r / s)
        log_rna_c = log_rna - np.mean(log_rna)
        emb_r = H_rna_np.T @ log_rna_c

        peaks_c = peaks_a - np.mean(peaks_a)
        emb_a = H_atac_np.T @ peaks_c

        raw_clean_rna.append(emb_r)
        raw_clean_atac.append(emb_a)

    # Cohort-level normalization so clean embeddings have O(1) variance compatible with diffusion schedule
    emb_r_arr = np.stack(raw_clean_rna, axis=0)
    emb_a_arr = np.stack(raw_clean_atac, axis=0)
    emb_r_arr = (emb_r_arr - np.mean(emb_r_arr, axis=0, keepdims=True)) / (np.std(emb_r_arr) + 1e-8)
    emb_a_arr = (emb_a_arr - np.mean(emb_a_arr, axis=0, keepdims=True)) / (np.std(emb_a_arr) + 1e-8)

    steps = torch.tensor(spec["schedule"], dtype=torch.long)
    cells: List[CellCase] = []

    for i in range(CELLS_PER_COHORT):
        clean_r = torch.from_numpy(emb_r_arr[i].copy())
        clean_a = torch.from_numpy(emb_a_arr[i].copy())
        noise_r = torch.from_numpy(rng.standard_normal(N_FEATURES))
        noise_a = torch.from_numpy(rng.standard_normal(N_FEATURES))

        rna_path = _reference_path(diff, clean_r, noise_r, steps)
        atac_path = _reference_path(diff, clean_a, noise_a, steps)

        sign_mode = spec["sign_mode"]
        if sign_mode == "asymmetric":
            if i % 2 == 0:
                cR_mag = float(rng.uniform(0.40, 0.45))
                cA_mag = float(rng.uniform(0.15, 0.20))
            else:
                cR_mag = float(rng.uniform(0.15, 0.20))
                cA_mag = float(rng.uniform(0.40, 0.45))
            s_cR = 1.0 if ((i >> 1) & 1) == 0 else -1.0
            s_cA = 1.0 if ((i >> 2) & 1) == 0 else -1.0
            s_gR = 1.0 if ((i >> 3) & 1) == 0 else -1.0
            s_gA = 1.0 if ((i >> 4) & 1) == 0 else -1.0
        elif sign_mode == "cycle16":
            cR_mag = float(rng.uniform(*spec["cR_range"]))
            cA_mag = float(rng.uniform(*spec["cA_range"]))
            bits = i % 16
            s_cR = 1.0 if (bits & 1) == 0 else -1.0
            s_cA = 1.0 if (bits & 2) == 0 else -1.0
            s_gR = 1.0 if (bits & 4) == 0 else -1.0
            s_gA = 1.0 if (bits & 8) == 0 else -1.0
        else:
            cR_mag = float(rng.uniform(*spec["cR_range"]))
            cA_mag = float(rng.uniform(*spec["cA_range"]))
            s_cR = float(rng.choice([-1.0, 1.0]))
            s_cA = float(rng.choice([-1.0, 1.0]))
            s_gR = float(rng.choice([-1.0, 1.0]))
            s_gA = float(rng.choice([-1.0, 1.0]))

        cR = s_cR * cR_mag
        cA = s_cA * cA_mag
        gR = s_gR * 0.8
        gA = s_gA * 0.8

        block_state = make_block_state(rng, cR=cR, cA=cA, gR=gR, gA=gA)
        measured, history, monitors, sd, truth = drift.acquire(
            controls, cohort_idx, torch.stack((clean_r, clean_a)))
        cells.append(
            CellCase(
                cohort_idx=cohort_idx,
                cell_idx=i,
                rna=rna_path,
                atac=atac_path,
                lib_size=lib_sizes[i],
                block_state=block_state,
                cR=cR,
                cA=cA,
                gR=gR,
                gA=gA,
                measured=measured, history=history, monitors=monitors, sd=sd,
                truth=truth, noise=torch.stack((noise_r, noise_a)), steps=steps,
            )
        )

    return CohortData(
        idx=cohort_idx,
        name=spec["name"],
        schedule=list(spec["schedule"]),
        H_rna=torch.from_numpy(H_rna_np),
        b_rna=torch.from_numpy(b_rna_np),
        H_atac=torch.from_numpy(H_atac_np),
        b_atac=torch.from_numpy(b_atac_np),
        cells=cells,
    )


def make_feasible_mask(rng: np.random.Generator, n: int, degree: int) -> torch.Tensor:
    """Independently construct a non-trivial feasible sparse mask W of shape (2, n, n)."""
    # Build a degree-regular bipartite graph via union of disjoint cyclic shifts, then perturb non-uniformly
    shifts = rng.choice(n, size=degree, replace=False)
    support = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for sh in shifts:
            support[i, (i + int(sh)) % n] = True

    # Randomly swap a few edges while keeping degree >= max(4 if n > 8 else 1) and total edges = n * degree
    min_deg = 4 if n > 8 else 1
    for _ in range(n * 3):
        r1, r2 = rng.choice(n, size=2, replace=False)
        ones1 = np.flatnonzero(support[r1] & ~support[r2])
        ones2 = np.flatnonzero(support[r2] & ~support[r1])
        if len(ones1) > 0 and len(ones2) > 0:
            c1 = int(rng.choice(ones1))
            c2 = int(rng.choice(ones2))
            support[r1, c1] = False
            support[r1, c2] = True
            support[r2, c2] = False
            support[r2, c1] = True

    assert int(support.sum()) == n * degree
    assert int(support.sum(axis=1).min()) >= min_deg
    assert int(support.sum(axis=0).min()) >= min_deg

    w0 = np.zeros((n, n), dtype=np.float64)
    w1 = np.zeros((n, n), dtype=np.float64)
    raw0 = np.exp(rng.normal(0.0, 0.7, size=(n, n)))
    raw1 = np.exp(rng.normal(0.0, 0.7, size=(n, n)))
    w0[support] = raw0[support]
    w1[support] = raw1[support]
    w0 /= w0.sum(axis=1, keepdims=True)
    w1 /= w1.sum(axis=0, keepdims=True)
    return torch.from_numpy(np.stack([w0, w1], axis=0))
