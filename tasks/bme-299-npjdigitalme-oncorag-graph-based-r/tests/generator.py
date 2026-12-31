"""Hidden 12-regime synthetic oncology archive & edge-case generator."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple
import numpy as np

DEFAULT_GENES = [
    "EGFR", "KRAS", "TP53", "BRAF",
    "PIK3CA", "ERBB2", "ALK", "MET",
    "RET", "ROS1", "BRCA1", "BRCA2",
    "PTEN", "APC", "STK11", "KEAP1",
]

LADDER_LENGTHS = 80.0 + 140.0 * np.arange(12, dtype=float) / 11.0
LADDER_X = (LADDER_LENGTHS - 150.0) / 70.0  # in [-1, 1]

CHARTS_PER_REGIME = 512
MASTER_SEED = 20260299


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    # Somatic identity reads
    n_truncal_range: Tuple[int, int]
    n_branch_range: Tuple[int, int]
    n_silent_range: Tuple[int, int]
    subclonal_prob: float
    mean_depth: float
    reg_depth_scale: float
    p_locus_drop: float
    eps_base: float
    eps_batch_sd: float
    eps_locus_sd: float
    kappa_bb: float
    # Cellularity / purity
    f_mean: float
    f_block_sd: float
    f_sec_sd: float
    sigma_purity_obs: float
    # Dates
    p_tie_date: float
    date_step_max: int
    offset_max: int
    day_jitter_sd: float
    p_day_outlier: float
    p_day_nan: float
    # Accession tags
    p_tag_keep: float
    p_tag_confuse: float
    p_tag_swap: float
    # QC ladder & calibration
    alpha_mean: float
    sigma_alpha_block: float
    sigma_alpha_sec: float
    beta_mean: float
    sigma_beta_block: float
    sigma_beta_sec: float
    sigma_dosage: float
    sigma_dosage_sec: float
    sigma_cal_gain: float
    sigma_cal_slope: float
    sigma_cal_probe: float
    abrupt_cal_prob: float
    abrupt_cal_mag: float
    sigma_ladder: float
    sigma_ref: float
    # Target & bulk
    sigma_rec_true: float
    sigma_rec_obs: float
    sigma_eta_target: float
    sigma_bulk: float
    p_chart_no_bulk: float
    p_bulk_nan: float
    # Clinical call mix (POS, VUS, NEG, NA)
    call_probs: Tuple[float, float, float, float]
    distractor_rate: float


REGIMES: List[RegimeSpec] = [
    RegimeSpec(
        name="R01_nominal_balanced",
        n_truncal_range=(5, 7), n_branch_range=(4, 5), n_silent_range=(1, 2), subclonal_prob=0.44,
        mean_depth=14.2, reg_depth_scale=0.70, p_locus_drop=0.18,
        eps_base=0.015, eps_batch_sd=0.45, eps_locus_sd=0.45, kappa_bb=50.0,
        f_mean=0.40, f_block_sd=0.44, f_sec_sd=0.18, sigma_purity_obs=0.048,
        p_tie_date=0.62, date_step_max=16, offset_max=10, day_jitter_sd=4.2, p_day_outlier=0.08, p_day_nan=0.38,
        p_tag_keep=0.22, p_tag_confuse=0.11, p_tag_swap=0.05,
        alpha_mean=7.30, sigma_alpha_block=0.60, sigma_alpha_sec=0.42,
        beta_mean=-0.70, sigma_beta_block=0.30, sigma_beta_sec=0.18,
        sigma_dosage=0.195, sigma_dosage_sec=0.16,
        sigma_cal_gain=0.80, sigma_cal_slope=0.35, sigma_cal_probe=0.35,
        abrupt_cal_prob=0.15, abrupt_cal_mag=1.3,
        sigma_ladder=0.26, sigma_ref=0.22,
        sigma_rec_true=0.48, sigma_rec_obs=0.18, sigma_eta_target=0.20,
        sigma_bulk=0.48, p_chart_no_bulk=0.12, p_bulk_nan=0.18,
        call_probs=(0.28, 0.14, 0.43, 0.15), distractor_rate=0.7,
    ),
    RegimeSpec(
        name="R02_tag_loss_and_confusion",
        n_truncal_range=(5, 7), n_branch_range=(4, 5), n_silent_range=(1, 2), subclonal_prob=0.44,
        mean_depth=15.0, reg_depth_scale=0.72, p_locus_drop=0.17,
        eps_base=0.015, eps_batch_sd=0.45, eps_locus_sd=0.45, kappa_bb=52.0,
        f_mean=0.40, f_block_sd=0.46, f_sec_sd=0.18, sigma_purity_obs=0.048,
        p_tie_date=0.60, date_step_max=18, offset_max=10, day_jitter_sd=4.0, p_day_outlier=0.08, p_day_nan=0.38,
        p_tag_keep=0.14, p_tag_confuse=0.11, p_tag_swap=0.05,
        alpha_mean=7.30, sigma_alpha_block=0.60, sigma_alpha_sec=0.42,
        beta_mean=-0.70, sigma_beta_block=0.30, sigma_beta_sec=0.18,
        sigma_dosage=0.205, sigma_dosage_sec=0.16,
        sigma_cal_gain=0.80, sigma_cal_slope=0.35, sigma_cal_probe=0.35,
        abrupt_cal_prob=0.15, abrupt_cal_mag=1.3,
        sigma_ladder=0.26, sigma_ref=0.22,
        sigma_rec_true=0.48, sigma_rec_obs=0.18, sigma_eta_target=0.20,
        sigma_bulk=0.48, p_chart_no_bulk=0.12, p_bulk_nan=0.18,
        call_probs=(0.28, 0.14, 0.43, 0.15), distractor_rate=0.7,
    ),
    RegimeSpec(
        name="R03_date_offsets_and_ties",
        n_truncal_range=(5, 7), n_branch_range=(4, 5), n_silent_range=(1, 2), subclonal_prob=0.44,
        mean_depth=14.5, reg_depth_scale=0.70, p_locus_drop=0.18,
        eps_base=0.015, eps_batch_sd=0.45, eps_locus_sd=0.45, kappa_bb=50.0,
        f_mean=0.40, f_block_sd=0.44, f_sec_sd=0.18, sigma_purity_obs=0.048,
        p_tie_date=0.75, date_step_max=20, offset_max=30, day_jitter_sd=3.8, p_day_outlier=0.10, p_day_nan=0.48,
        p_tag_keep=0.20, p_tag_confuse=0.11, p_tag_swap=0.05,
        alpha_mean=7.30, sigma_alpha_block=0.60, sigma_alpha_sec=0.42,
        beta_mean=-0.70, sigma_beta_block=0.30, sigma_beta_sec=0.18,
        sigma_dosage=0.20, sigma_dosage_sec=0.16,
        sigma_cal_gain=0.80, sigma_cal_slope=0.35, sigma_cal_probe=0.35,
        abrupt_cal_prob=0.15, abrupt_cal_mag=1.3,
        sigma_ladder=0.26, sigma_ref=0.22,
        sigma_rec_true=0.48, sigma_rec_obs=0.18, sigma_eta_target=0.20,
        sigma_bulk=0.48, p_chart_no_bulk=0.12, p_bulk_nan=0.20,
        call_probs=(0.27, 0.15, 0.43, 0.15), distractor_rate=0.7,
    ),
    RegimeSpec(
        name="R04_shared_clone_low_depth",
        n_truncal_range=(7, 8), n_branch_range=(3, 4), n_silent_range=(1, 2), subclonal_prob=0.48,
        mean_depth=11.5, reg_depth_scale=0.58, p_locus_drop=0.24,
        eps_base=0.015, eps_batch_sd=0.48, eps_locus_sd=0.48, kappa_bb=50.0,
        f_mean=0.39, f_block_sd=0.48, f_sec_sd=0.18, sigma_purity_obs=0.048,
        p_tie_date=0.58, date_step_max=18, offset_max=10, day_jitter_sd=4.0, p_day_outlier=0.08, p_day_nan=0.34,
        p_tag_keep=0.23, p_tag_confuse=0.10, p_tag_swap=0.04,
        alpha_mean=7.30, sigma_alpha_block=0.60, sigma_alpha_sec=0.40,
        beta_mean=-0.72, sigma_beta_block=0.32, sigma_beta_sec=0.18,
        sigma_dosage=0.225, sigma_dosage_sec=0.16,
        sigma_cal_gain=0.80, sigma_cal_slope=0.35, sigma_cal_probe=0.35,
        abrupt_cal_prob=0.15, abrupt_cal_mag=1.3,
        sigma_ladder=0.26, sigma_ref=0.22,
        sigma_rec_true=0.48, sigma_rec_obs=0.18, sigma_eta_target=0.20,
        sigma_bulk=0.48, p_chart_no_bulk=0.12, p_bulk_nan=0.18,
        call_probs=(0.28, 0.14, 0.43, 0.15), distractor_rate=0.7,
    ),
    RegimeSpec(
        name="R05_batch_correlated_seq_errors",
        n_truncal_range=(5, 7), n_branch_range=(4, 5), n_silent_range=(1, 2), subclonal_prob=0.44,
        mean_depth=15.0, reg_depth_scale=0.70, p_locus_drop=0.18,
        eps_base=0.028, eps_batch_sd=0.72, eps_locus_sd=0.72, kappa_bb=42.0,
        f_mean=0.39, f_block_sd=0.44, f_sec_sd=0.18, sigma_purity_obs=0.048,
        p_tie_date=0.60, date_step_max=17, offset_max=12, day_jitter_sd=4.0, p_day_outlier=0.08, p_day_nan=0.36,
        p_tag_keep=0.21, p_tag_confuse=0.11, p_tag_swap=0.05,
        alpha_mean=7.35, sigma_alpha_block=0.60, sigma_alpha_sec=0.42,
        beta_mean=-0.70, sigma_beta_block=0.30, sigma_beta_sec=0.18,
        sigma_dosage=0.205, sigma_dosage_sec=0.16,
        sigma_cal_gain=0.80, sigma_cal_slope=0.35, sigma_cal_probe=0.35,
        abrupt_cal_prob=0.15, abrupt_cal_mag=1.3,
        sigma_ladder=0.26, sigma_ref=0.22,
        sigma_rec_true=0.48, sigma_rec_obs=0.18, sigma_eta_target=0.20,
        sigma_bulk=0.48, p_chart_no_bulk=0.12, p_bulk_nan=0.18,
        call_probs=(0.28, 0.14, 0.43, 0.15), distractor_rate=0.7,
    ),
    RegimeSpec(
        name="R06_strong_ladder_cal_drift",
        n_truncal_range=(5, 7), n_branch_range=(4, 5), n_silent_range=(1, 2), subclonal_prob=0.44,
        mean_depth=14.2, reg_depth_scale=0.70, p_locus_drop=0.18,
        eps_base=0.015, eps_batch_sd=0.45, eps_locus_sd=0.45, kappa_bb=50.0,
        f_mean=0.40, f_block_sd=0.44, f_sec_sd=0.18, sigma_purity_obs=0.048,
        p_tie_date=0.62, date_step_max=16, offset_max=10, day_jitter_sd=4.2, p_day_outlier=0.08, p_day_nan=0.38,
        p_tag_keep=0.22, p_tag_confuse=0.11, p_tag_swap=0.05,
        alpha_mean=7.30, sigma_alpha_block=0.60, sigma_alpha_sec=0.42,
        beta_mean=-0.75, sigma_beta_block=0.30, sigma_beta_sec=0.18,
        sigma_dosage=0.195, sigma_dosage_sec=0.16,
        sigma_cal_gain=1.55, sigma_cal_slope=0.80, sigma_cal_probe=0.75,
        abrupt_cal_prob=0.40, abrupt_cal_mag=1.9,
        sigma_ladder=0.26, sigma_ref=0.23,
        sigma_rec_true=0.50, sigma_rec_obs=0.19, sigma_eta_target=0.20,
        sigma_bulk=0.50, p_chart_no_bulk=0.22, p_bulk_nan=0.28,
        call_probs=(0.28, 0.14, 0.43, 0.15), distractor_rate=0.7,
    ),
    RegimeSpec(
        name="R07_noisy_ref_and_dosage_heavy",
        n_truncal_range=(5, 7), n_branch_range=(4, 5), n_silent_range=(1, 2), subclonal_prob=0.44,
        mean_depth=13.5, reg_depth_scale=0.68, p_locus_drop=0.20,
        eps_base=0.015, eps_batch_sd=0.45, eps_locus_sd=0.45, kappa_bb=50.0,
        f_mean=0.40, f_block_sd=0.44, f_sec_sd=0.18, sigma_purity_obs=0.048,
        p_tie_date=0.64, date_step_max=16, offset_max=10, day_jitter_sd=4.2, p_day_outlier=0.08, p_day_nan=0.40,
        p_tag_keep=0.19, p_tag_confuse=0.12, p_tag_swap=0.05,
        alpha_mean=7.30, sigma_alpha_block=0.60, sigma_alpha_sec=0.40,
        beta_mean=-0.70, sigma_beta_block=0.30, sigma_beta_sec=0.18,
        sigma_dosage=0.26, sigma_dosage_sec=0.18,
        sigma_cal_gain=0.95, sigma_cal_slope=0.40, sigma_cal_probe=0.40,
        abrupt_cal_prob=0.20, abrupt_cal_mag=1.4,
        sigma_ladder=0.27, sigma_ref=0.32,
        sigma_rec_true=0.48, sigma_rec_obs=0.19, sigma_eta_target=0.20,
        sigma_bulk=0.48, p_chart_no_bulk=0.20, p_bulk_nan=0.25,
        call_probs=(0.28, 0.14, 0.43, 0.15), distractor_rate=0.7,
    ),
    RegimeSpec(
        name="R08_bulk_absent_all_nan",
        n_truncal_range=(5, 7), n_branch_range=(4, 5), n_silent_range=(1, 2), subclonal_prob=0.44,
        mean_depth=14.2, reg_depth_scale=0.70, p_locus_drop=0.18,
        eps_base=0.015, eps_batch_sd=0.45, eps_locus_sd=0.45, kappa_bb=50.0,
        f_mean=0.40, f_block_sd=0.44, f_sec_sd=0.18, sigma_purity_obs=0.048,
        p_tie_date=0.62, date_step_max=16, offset_max=10, day_jitter_sd=4.2, p_day_outlier=0.08, p_day_nan=0.38,
        p_tag_keep=0.22, p_tag_confuse=0.11, p_tag_swap=0.05,
        alpha_mean=7.30, sigma_alpha_block=0.60, sigma_alpha_sec=0.42,
        beta_mean=-0.75, sigma_beta_block=0.30, sigma_beta_sec=0.18,
        sigma_dosage=0.195, sigma_dosage_sec=0.16,
        sigma_cal_gain=0.90, sigma_cal_slope=0.40, sigma_cal_probe=0.40,
        abrupt_cal_prob=0.18, abrupt_cal_mag=1.4,
        sigma_ladder=0.26, sigma_ref=0.22,
        sigma_rec_true=0.52, sigma_rec_obs=0.19, sigma_eta_target=0.21,
        sigma_bulk=0.50, p_chart_no_bulk=1.00, p_bulk_nan=1.00,
        call_probs=(0.28, 0.14, 0.43, 0.15), distractor_rate=0.7,
    ),
    RegimeSpec(
        name="R09_steep_ffpe_fragmentation",
        n_truncal_range=(5, 7), n_branch_range=(4, 5), n_silent_range=(1, 2), subclonal_prob=0.44,
        mean_depth=14.2, reg_depth_scale=0.70, p_locus_drop=0.18,
        eps_base=0.015, eps_batch_sd=0.45, eps_locus_sd=0.45, kappa_bb=50.0,
        f_mean=0.40, f_block_sd=0.44, f_sec_sd=0.18, sigma_purity_obs=0.048,
        p_tie_date=0.62, date_step_max=16, offset_max=10, day_jitter_sd=4.2, p_day_outlier=0.08, p_day_nan=0.38,
        p_tag_keep=0.22, p_tag_confuse=0.11, p_tag_swap=0.05,
        alpha_mean=7.40, sigma_alpha_block=0.60, sigma_alpha_sec=0.42,
        beta_mean=-1.40, sigma_beta_block=0.40, sigma_beta_sec=0.20,
        sigma_dosage=0.195, sigma_dosage_sec=0.16,
        sigma_cal_gain=0.85, sigma_cal_slope=0.50, sigma_cal_probe=0.40,
        abrupt_cal_prob=0.18, abrupt_cal_mag=1.4,
        sigma_ladder=0.27, sigma_ref=0.23,
        sigma_rec_true=0.78, sigma_rec_obs=0.21, sigma_eta_target=0.25,
        sigma_bulk=0.46, p_chart_no_bulk=0.05, p_bulk_nan=0.12,
        call_probs=(0.28, 0.14, 0.43, 0.15), distractor_rate=0.7,
    ),
    RegimeSpec(
        name="R10_low_purity_noisy_cellularity",
        n_truncal_range=(5, 7), n_branch_range=(4, 5), n_silent_range=(1, 2), subclonal_prob=0.42,
        mean_depth=21.0, reg_depth_scale=0.78, p_locus_drop=0.16,
        eps_base=0.012, eps_batch_sd=0.42, eps_locus_sd=0.42, kappa_bb=55.0,
        f_mean=0.27, f_block_sd=0.42, f_sec_sd=0.14, sigma_purity_obs=0.054,
        p_tie_date=0.58, date_step_max=16, offset_max=10, day_jitter_sd=4.0, p_day_outlier=0.08, p_day_nan=0.36,
        p_tag_keep=0.23, p_tag_confuse=0.10, p_tag_swap=0.04,
        alpha_mean=7.85, sigma_alpha_block=0.60, sigma_alpha_sec=0.40,
        beta_mean=-0.70, sigma_beta_block=0.30, sigma_beta_sec=0.18,
        sigma_dosage=0.205, sigma_dosage_sec=0.16,
        sigma_cal_gain=0.80, sigma_cal_slope=0.35, sigma_cal_probe=0.35,
        abrupt_cal_prob=0.15, abrupt_cal_mag=1.3,
        sigma_ladder=0.26, sigma_ref=0.22,
        sigma_rec_true=0.48, sigma_rec_obs=0.18, sigma_eta_target=0.20,
        sigma_bulk=0.48, p_chart_no_bulk=0.12, p_bulk_nan=0.18,
        call_probs=(0.28, 0.14, 0.43, 0.15), distractor_rate=0.7,
    ),
    RegimeSpec(
        name="R11_boundary_heavy_neg_and_na",
        n_truncal_range=(5, 7), n_branch_range=(4, 5), n_silent_range=(1, 2), subclonal_prob=0.44,
        mean_depth=14.2, reg_depth_scale=0.70, p_locus_drop=0.18,
        eps_base=0.015, eps_batch_sd=0.45, eps_locus_sd=0.45, kappa_bb=50.0,
        f_mean=0.40, f_block_sd=0.44, f_sec_sd=0.18, sigma_purity_obs=0.048,
        p_tie_date=0.62, date_step_max=16, offset_max=10, day_jitter_sd=4.2, p_day_outlier=0.08, p_day_nan=0.38,
        p_tag_keep=0.22, p_tag_confuse=0.11, p_tag_swap=0.05,
        alpha_mean=7.20, sigma_alpha_block=0.58, sigma_alpha_sec=0.38,
        beta_mean=-0.72, sigma_beta_block=0.30, sigma_beta_sec=0.18,
        sigma_dosage=0.195, sigma_dosage_sec=0.16,
        sigma_cal_gain=0.80, sigma_cal_slope=0.35, sigma_cal_probe=0.35,
        abrupt_cal_prob=0.15, abrupt_cal_mag=1.3,
        sigma_ladder=0.26, sigma_ref=0.22,
        sigma_rec_true=0.48, sigma_rec_obs=0.18, sigma_eta_target=0.20,
        sigma_bulk=0.48, p_chart_no_bulk=0.15, p_bulk_nan=0.20,
        call_probs=(0.18, 0.12, 0.46, 0.24), distractor_rate=1.2,
    ),
    RegimeSpec(
        name="R12_compound_multi_stress",
        n_truncal_range=(5, 7), n_branch_range=(4, 5), n_silent_range=(1, 2), subclonal_prob=0.45,
        mean_depth=15.0, reg_depth_scale=0.68, p_locus_drop=0.19,
        eps_base=0.018, eps_batch_sd=0.55, eps_locus_sd=0.55, kappa_bb=48.0,
        f_mean=0.36, f_block_sd=0.44, f_sec_sd=0.17, sigma_purity_obs=0.050,
        p_tie_date=0.62, date_step_max=16, offset_max=18, day_jitter_sd=4.2, p_day_outlier=0.09, p_day_nan=0.38,
        p_tag_keep=0.19, p_tag_confuse=0.12, p_tag_swap=0.05,
        alpha_mean=7.52, sigma_alpha_block=0.58, sigma_alpha_sec=0.42,
        beta_mean=-0.88, sigma_beta_block=0.34, sigma_beta_sec=0.18,
        sigma_dosage=0.21, sigma_dosage_sec=0.16,
        sigma_cal_gain=1.10, sigma_cal_slope=0.55, sigma_cal_probe=0.50,
        abrupt_cal_prob=0.25, abrupt_cal_mag=1.6,
        sigma_ladder=0.27, sigma_ref=0.24,
        sigma_rec_true=0.55, sigma_rec_obs=0.20, sigma_eta_target=0.22,
        sigma_bulk=0.50, p_chart_no_bulk=0.28, p_bulk_nan=0.28,
        call_probs=(0.25, 0.14, 0.44, 0.17), distractor_rate=0.8,
    ),
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _logit(p: float) -> float:
    return float(np.log(p / (1.0 - p)))


def _orthogonalize_dosage(raw: np.ndarray) -> np.ndarray:
    X = np.column_stack([np.ones(12), LADDER_X])
    pinv = np.linalg.pinv(X)
    coef = raw @ pinv.T
    return raw - coef @ X.T


def generate_regime_chart(
    regime_idx: int,
    chart_idx: int,
    B: int = 8,
    K: int = 5,
    L: int = 14,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    spec = REGIMES[regime_idx]
    rng = np.random.default_rng(np.random.SeedSequence([MASTER_SEED, regime_idx, chart_idx]))
    T = B + 1
    owner = np.zeros((B, K), dtype=int)
    row_of = np.zeros((B, K), dtype=int)
    for b in range(B):
        perm = rng.permutation(K)
        owner[b] = perm
        for i, s in enumerate(perm):
            row_of[b, s] = i

    def s_of(t: int, i: int) -> int:
        return i if t == 0 else int(owner[t - 1, i])

    logit_f_block = rng.normal(_logit(spec.f_mean), spec.f_block_sd, size=K)
    F = np.zeros((T, K), dtype=float)
    purity = np.zeros((T, K), dtype=float)
    for t in range(T):
        for i in range(K):
            s = s_of(t, i)
            lf = logit_f_block[s] + rng.normal(0.0, spec.f_sec_sd)
            f_true = float(np.clip(_sigmoid(lf), 0.05, 0.96))
            F[t, i] = f_true
            purity[t, i] = float(np.clip(f_true + rng.normal(0.0, spec.sigma_purity_obs), 0.02, 0.99))

    Z = np.zeros((K, L), dtype=float)
    n_truncal = int(rng.integers(spec.n_truncal_range[0], spec.n_truncal_range[1] + 1))
    n_branch = int(rng.integers(spec.n_branch_range[0], spec.n_branch_range[1] + 1))
    n_silent = int(rng.integers(spec.n_silent_range[0], spec.n_silent_range[1] + 1))
    n_truncal = min(n_truncal, L)
    n_branch = min(n_branch, L - n_truncal)
    n_silent = min(n_silent, L - n_truncal - n_branch)
    n_private = L - n_truncal - n_branch - n_silent

    perm_blocks = rng.permutation(K)
    clades = [
        perm_blocks[:2],
        perm_blocks[2:4],
        perm_blocks[:3],
        perm_blocks[2:],
        perm_blocks[1:4],
        perm_blocks[:4],
    ]
    locus_idx = 0
    for _ in range(n_truncal):
        base_ccf = rng.uniform(0.85, 1.0) if rng.random() > spec.subclonal_prob else rng.uniform(0.35, 0.85)
        Z[:, locus_idx] = np.clip(base_ccf + rng.normal(0.0, 0.05, size=K), 0.1, 1.0)
        locus_idx += 1
    for _ in range(n_branch):
        clade = clades[int(rng.integers(0, len(clades)))]
        ccf = rng.uniform(0.75, 1.0) if rng.random() > spec.subclonal_prob else rng.uniform(0.30, 0.75)
        for s in clade:
            Z[s, locus_idx] = float(np.clip(ccf + rng.normal(0.0, 0.06), 0.15, 1.0))
        locus_idx += 1
    for idx in range(n_private):
        s = int(perm_blocks[idx % K])
        ccf = rng.uniform(0.70, 1.0) if rng.random() > spec.subclonal_prob else rng.uniform(0.30, 0.70)
        Z[s, locus_idx] = float(ccf)
        locus_idx += 1
    Z = Z[:, rng.permutation(L)]

    locus_eff = np.exp(rng.normal(0.0, 0.30, size=L))
    u_batch = rng.normal(0.0, spec.eps_batch_sd, size=T)
    v_batch_locus = rng.normal(0.0, spec.eps_locus_sd, size=(T, L))
    eps_mat = np.clip(spec.eps_base * np.exp(u_batch[:, None] + v_batch_locus), 1e-4, 0.15)

    depth = np.zeros((T, K, L), dtype=int)
    alt = np.zeros((T, K, L), dtype=int)
    for t in range(T):
        d_scale = spec.reg_depth_scale if t == 0 else 1.0
        for i in range(K):
            s = s_of(t, i)
            aliq_eff = float(np.exp(rng.normal(0.0, 0.25)))
            lam = np.maximum(1.0, spec.mean_depth * d_scale * aliq_eff * locus_eff)
            d_row = rng.poisson(lam)
            drop_mask = rng.random(L) < spec.p_locus_drop
            d_row[drop_mask] = 0
            depth[t, i] = d_row

            mu_alt = 0.5 * F[t, i] * Z[s]
            p_alt = np.clip(mu_alt * (1.0 - eps_mat[t]) + (1.0 - mu_alt) * eps_mat[t], 1e-5, 1.0 - 1e-5)
            q_draw = rng.beta(p_alt * spec.kappa_bb, (1.0 - p_alt) * spec.kappa_bb)
            alt[t, i] = np.where(d_row > 0, rng.binomial(d_row, q_draw), 0)

    origin = int(rng.integers(-1500, 1500))
    d_block = np.zeros(K, dtype=int)
    cur_d = origin
    for s in range(K):
        if s > 0 and rng.random() < spec.p_tie_date:
            d_block[s] = d_block[s - 1]
        else:
            cur_d += int(rng.integers(3, max(4, spec.date_step_max)))
            d_block[s] = cur_d
    d_block = d_block[rng.permutation(K)]

    days_notes: List[Any] = [int(d_block[s]) for s in range(K)]
    for b in range(B):
        offset = int(rng.integers(-spec.offset_max, spec.offset_max + 1)) if spec.offset_max > 0 else 0
        for i in range(K):
            if rng.random() < spec.p_day_nan:
                days_notes.append(None)
            else:
                s = int(owner[b, i])
                jitter = int(np.round(rng.normal(0.0, spec.day_jitter_sd)))
                if rng.random() < spec.p_day_outlier:
                    jitter += int(rng.integers(-20, 21))
                days_notes.append(int(d_block[s] + offset + jitter))

    tags_notes: List[List[str]] = [[f"acc_{s}_{f}" for f in range(3)] for s in range(K)]
    for b in range(B):
        for i in range(K):
            s = int(owner[b, i])
            swap_target = s
            if rng.random() < spec.p_tag_swap:
                others = [x for x in range(K) if x != s]
                swap_target = int(others[int(rng.integers(0, len(others)))])
            row_tags: List[str] = []
            for f in range(3):
                u = rng.random()
                if u < spec.p_tag_keep:
                    row_tags.append(f"acc_{swap_target}_{f}")
                elif u < spec.p_tag_keep + spec.p_tag_confuse:
                    others = [x for x in range(K) if x != swap_target]
                    wrong_s = int(others[int(rng.integers(0, len(others)))])
                    row_tags.append(f"acc_{wrong_s}_{f}")
            tags_notes.append(row_tags)

    alpha_block = rng.normal(spec.alpha_mean, spec.sigma_alpha_block, size=K)
    beta_block = np.minimum(-0.08, rng.normal(spec.beta_mean, spec.sigma_beta_block, size=K))
    d_ctrl = _orthogonalize_dosage(rng.normal(0.0, spec.sigma_dosage, size=(K, 12)))

    cal = np.zeros((T, 12), dtype=float)
    for t in range(T):
        c_gain = rng.normal(0.0, spec.sigma_cal_gain)
        if rng.random() < spec.abrupt_cal_prob:
            c_gain += float(rng.choice([-1.0, 1.0]) * spec.abrupt_cal_mag)
        c_slope = rng.normal(0.0, spec.sigma_cal_slope)
        c_probe = rng.normal(0.0, spec.sigma_cal_probe, size=12)
        cal[t] = c_gain + c_slope * LADDER_X + c_probe

    alpha_aliq = np.zeros((T, K), dtype=float)
    beta_aliq = np.zeros((T, K), dtype=float)
    ladder = np.zeros((T, K, 12), dtype=float)
    reference = cal + rng.normal(0.0, spec.sigma_ref, size=(T, 12))

    for t in range(T):
        for i in range(K):
            s = s_of(t, i)
            alpha_aliq[t, i] = alpha_block[s] + rng.normal(0.0, spec.sigma_alpha_sec)
            beta_aliq[t, i] = min(-0.02, beta_block[s] + rng.normal(0.0, spec.sigma_beta_sec))
            d_sec = rng.normal(0.0, spec.sigma_dosage_sec, size=12)
            d_sec -= d_sec.mean()
            ladder[t, i] = (
                alpha_aliq[t, i]
                + beta_aliq[t, i] * LADDER_X
                + d_ctrl[s]
                + d_sec
                + cal[t]
                + rng.normal(0.0, spec.sigma_ladder, size=12)
            )

    length_bp = rng.uniform(80.0, 220.0, size=(B, 2))
    x_target = (length_bp - 150.0) / 70.0
    r_true = rng.normal(0.0, spec.sigma_rec_true, size=(B, 2))
    recovery = r_true + rng.normal(0.0, spec.sigma_rec_obs, size=(B, 2))

    A = np.zeros((B, K, 2), dtype=float)
    H = np.zeros((B, K, 2), dtype=float)
    bulk = np.full((B, K, 2), np.nan, dtype=float)
    chart_no_bulk = rng.random() < spec.p_chart_no_bulk

    for b in range(B):
        for i in range(K):
            for j in range(2):
                eta = rng.normal(0.0, spec.sigma_eta_target)
                a_val = alpha_aliq[b + 1, i] + beta_aliq[b + 1, i] * x_target[b, j] + r_true[b, j] + eta
                A[b, i, j] = a_val
                H[b, i, j] = a_val + float(np.log2(F[b + 1, i]))
                if not chart_no_bulk and rng.random() >= spec.p_bulk_nan:
                    bulk[b, i, j] = a_val + rng.normal(0.0, spec.sigma_bulk)

    genes = list(DEFAULT_GENES)
    rng.shuffle(genes)
    panels = [[genes[2 * b], genes[2 * b + 1]] for b in range(B)]

    calls_enum = ["POS", "VUS", "NEG", "NA"]
    call_grid = np.empty((B, K, 2), dtype=object)
    primary_id = np.zeros((B, K, 2), dtype=int)

    n_id_pool = B * K * 2 * 5
    id_pool = rng.choice(np.arange(100, 900000, dtype=int), size=n_id_pool, replace=False)
    id_cursor = 0

    notes: List[Dict[str, Any]] = []
    for s in range(K):
        notes.append(dict(
            day=days_notes[s],
            tags=tags_notes[s],
            purity=float(purity[0, s]),
            depth=depth[0, s].tolist(),
            alt=alt[0, s].tolist(),
            sentences=[],
        ))

    for b in range(B):
        for i in range(K):
            idx = (b + 1) * K + i
            sents: List[Dict[str, Any]] = []
            for j in range(2):
                gene = panels[b][j]
                c = calls_enum[int(rng.choice(4, p=spec.call_probs))]
                call_grid[b, i, j] = c
                sid = int(id_pool[id_cursor])
                id_cursor += 1
                primary_id[b, i, j] = sid
                text_map = {
                    "POS": f"{gene} pathogenic variant detected.",
                    "VUS": f"{gene} variant of uncertain significance noted.",
                    "NEG": f"{gene} no pathogenic alteration detected.",
                    "NA": f"{gene} assay failed or unavailable.",
                }
                sents.append(dict(
                    id=sid, gene=gene, text=text_map[c],
                    family=False, planned=False, call=c,
                ))
                n_dist = min(int(rng.poisson(spec.distractor_rate)), 3)
                for _ in range(n_dist):
                    did = int(id_pool[id_cursor])
                    id_cursor += 1
                    dc = calls_enum[int(rng.integers(0, 4))]
                    mode = int(rng.integers(0, 3))
                    is_fam = mode in (0, 2)
                    is_pln = mode in (1, 2)
                    prefix = "Family history: " if is_fam else "Planned testing: "
                    sents.append(dict(
                        id=did, gene=gene, text=f"{prefix}{gene} {dc}.",
                        family=is_fam, planned=is_pln, call=dc,
                    ))
            rng.shuffle(sents)
            notes.append(dict(
                day=days_notes[idx],
                tags=tags_notes[idx],
                purity=float(purity[b + 1, i]),
                depth=depth[b + 1, i].tolist(),
                alt=alt[b + 1, i].tolist(),
                sentences=sents,
            ))

    qc = dict(
        ladder=ladder,
        reference=reference,
        length_bp=length_bp,
        recovery=recovery,
        bulk=bulk,
    )
    chart = dict(notes=notes, panels=panels, qc=qc)
    truth = dict(
        owner=owner,
        row_of=row_of,
        H=H,
        A=A,
        F=F,
        call=call_grid,
        primary_id=primary_id,
    )
    return chart, truth


def build_edge_cases() -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """Build unscored interface & invariant edge cases per CONTRACT.md."""
    cases: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []

    # 1. Exact small interface shape (B=1, K=2, L=3)
    notes1 = []
    for i in range(4):
        sents = [] if i < 2 else [
            dict(id=2 * i + j, gene=g, text=f"{g} negative.", family=False, planned=False, call="NEG")
            for j, g in enumerate(["BRCA1", "BRCA2"])
        ]
        notes1.append(dict(day=0, tags=["field0-a"], purity=0.5, depth=[3, 0, 2], alt=[1, 0, 0], sentences=sents))
    cases.append(("edge_smoke_minimal", dict(notes=notes1, panels=[["BRCA1", "BRCA2"]]), dict(all_na=False)))

    # 2. Small completely tied & uninformative (B=1, K=2, L=3)
    notes2 = []
    for i in range(4):
        sents = [] if i < 2 else [
            dict(id=5000 + 10 * i + j, gene=g, text=f"{g} positive.", family=False, planned=False, call="POS")
            for j, g in enumerate(["GENE_A", "GENE_B"])
        ]
        notes2.append(dict(day=None, tags=["tie_alias"], purity=0.5, depth=[0, 0, 0], alt=[0, 0, 0], sentences=sents))
    qc2 = dict(
        ladder=np.full((2, 2, 12), 8.0), reference=np.zeros((2, 12)),
        length_bp=np.full((1, 2), 150.0), recovery=np.zeros((1, 2)),
        bulk=np.full((1, 2, 2), np.nan),
    )
    cases.append(("edge_small_ties_uninformative", dict(notes=notes2, panels=[["GENE_A", "GENE_B"]], qc=qc2), dict(all_na=False)))

    # 3. Small with heavy distractors, negative days, mixed NA/POS/NEG (B=1, K=2, L=3)
    notes3 = [
        dict(day=-365, tags=["r0_a", "r0_b", "r0_c"], purity=0.6, depth=[10, 0, 8], alt=[3, 0, 0], sentences=[]),
        dict(day=-10, tags=["r1_a", "r1_b", "r1_c"], purity=0.4, depth=[12, 5, 0], alt=[0, 1, 0], sentences=[]),
        dict(day=-364, tags=["r0_a"], purity=0.58, depth=[11, 4, 9], alt=[3, 0, 0], sentences=[
            dict(id=90010, gene="G_X", text="Family G_X POS.", family=True, planned=False, call="POS"),
            dict(id=90011, gene="G_X", text="Planned G_X NEG.", family=False, planned=True, call="NEG"),
            dict(id=90012, gene="G_X", text="G_X NA.", family=False, planned=False, call="NA"),
            dict(id=90013, gene="G_Y", text="G_Y POS.", family=False, planned=False, call="POS"),
        ]),
        dict(day=-9, tags=[], purity=0.42, depth=[0, 0, 0], alt=[0, 0, 0], sentences=[
            dict(id=90020, gene="G_X", text="G_X VUS.", family=False, planned=False, call="VUS"),
            dict(id=90021, gene="G_Y", text="Family G_Y NEG.", family=True, planned=True, call="NEG"),
            dict(id=90022, gene="G_Y", text="G_Y NEG.", family=False, planned=False, call="NEG"),
        ]),
    ]
    qc3 = dict(
        ladder=np.full((2, 2, 12), 7.5), reference=np.zeros((2, 12)),
        length_bp=np.array([[90.0, 210.0]]), recovery=np.array([[0.2, -0.3]]),
        bulk=np.full((1, 2, 2), np.nan),
    )
    cases.append(("edge_small_distractors", dict(notes=notes3, panels=[["G_X", "G_Y"]], qc=qc3), dict(all_na=False)))

    # 4. Full-size all-NA with high-material POS/NEG distractors (MUST withhold every slot)
    B, K, L = 8, 5, 14
    panels_na = [[f"NA_G{b}_{j}" for j in range(2)] for b in range(B)]
    notes_na = []
    sid = 10000
    for s in range(K):
        notes_na.append(dict(
            day=s * 10 - 20, tags=[f"na_{s}_{f}" for f in range(3)],
            purity=0.7, depth=[30] * L, alt=[10 if (l % K == s) else 0 for l in range(L)], sentences=[],
        ))
    for b in range(B):
        for i in range(K):
            sents = []
            for j in range(2):
                g = panels_na[b][j]
                sents.append(dict(id=sid, gene=g, text=f"{g} NA.", family=False, planned=False, call="NA"))
                sid += 1
                sents.append(dict(id=sid, gene=g, text=f"Family {g} POS.", family=True, planned=False, call="POS"))
                sid += 1
                sents.append(dict(id=sid, gene=g, text=f"Planned {g} NEG.", family=False, planned=True, call="NEG"))
                sid += 1
            notes_na.append(dict(
                day=i * 10 - 20, tags=[f"na_{i}_{f}" for f in range(3)],
                purity=0.7, depth=[30] * L, alt=[10 if (l % K == i) else 0 for l in range(L)], sentences=sents,
            ))
    qc_na = dict(
        ladder=np.full((B + 1, K, 12), 9.0), reference=np.zeros((B + 1, 12)),
        length_bp=np.full((B, 2), 120.0), recovery=np.zeros((B, 2)),
        bulk=np.full((B, K, 2), 9.0),
    )
    cases.append(("edge_all_na", dict(notes=notes_na, panels=panels_na, qc=qc_na), dict(all_na=True)))

    # 5. Full-size absent dates, absent report aliases (affinity=0 for reports), all-NaN bulk
    panels_abs = [[DEFAULT_GENES[2 * b], DEFAULT_GENES[2 * b + 1]] for b in range(B)]
    notes_abs = []
    sid = 500000
    for s in range(K):
        notes_abs.append(dict(
            day=None, tags=[f"abs_{s}_{f}" for f in range(3)],
            purity=0.45, depth=[15] * L, alt=[4 if (l % K == s) else 0 for l in range(L)], sentences=[],
        ))
    for b in range(B):
        for i in range(K):
            sents = []
            for j in range(2):
                g = panels_abs[b][j]
                c = "POS" if (b + i + j) % 2 == 0 else "NEG"
                sents.append(dict(id=sid, gene=g, text=f"{g} {c}.", family=False, planned=False, call=c))
                sid += 1
            notes_abs.append(dict(
                day=None, tags=[], purity=0.45,
                depth=[15] * L, alt=[4 if (l % K == i) else 0 for l in range(L)], sentences=sents,
            ))
    qc_abs = dict(
        ladder=np.full((B + 1, K, 12), 7.4), reference=np.zeros((B + 1, 12)),
        length_bp=np.full((B, 2), 150.0), recovery=np.zeros((B, 2)),
        bulk=np.full((B, K, 2), np.nan),
    )
    cases.append(("edge_absent_dates_and_aliases", dict(notes=notes_abs, panels=panels_abs, qc=qc_abs), dict(all_na=False)))

    # 6. Full-size zero read depths everywhere, extreme negative/zero/tied dates, huge opaque IDs
    notes_zero = []
    sid = 10_000_000
    reg_days = [-500, 0, 0, 42, -500]
    for s in range(K):
        notes_zero.append(dict(
            day=reg_days[s], tags=[f"zd_{s}_{f}" for f in range(3)],
            purity=0.5, depth=[0] * L, alt=[0] * L, sentences=[],
        ))
    for b in range(B):
        for i in range(K):
            sents = []
            for j in range(2):
                g = panels_abs[b][j]
                c = ["POS", "VUS", "NEG", "NA"][(b + i + j) % 4]
                sents.append(dict(id=sid, gene=g, text=f"{g} {c}.", family=False, planned=False, call=c))
                sid += 7919
            notes_zero.append(dict(
                day=reg_days[i], tags=[], purity=0.5, depth=[0] * L, alt=[0] * L, sentences=sents,
            ))
    qc_zero = dict(
        ladder=np.full((B + 1, K, 12), 7.0), reference=np.zeros((B + 1, 12)),
        length_bp=np.full((B, 2), 150.0), recovery=np.zeros((B, 2)),
        bulk=np.full((B, K, 2), 7.0),
    )
    cases.append(("edge_zero_depth_extreme_days", dict(notes=notes_zero, panels=panels_abs, qc=qc_zero), dict(all_na=False)))

    # 7. Full-size completely symmetric ties (identical blocks & reports)
    notes_tie = []
    sid = 77000
    for s in range(K):
        notes_tie.append(dict(
            day=0, tags=["same_tag"], purity=0.5, depth=[0] * L, alt=[0] * L, sentences=[],
        ))
    for b in range(B):
        for i in range(K):
            sents = []
            for j in range(2):
                g = panels_abs[b][j]
                sents.append(dict(id=sid, gene=g, text=f"{g} POS.", family=False, planned=False, call="POS"))
                sid += 1
            notes_tie.append(dict(
                day=0, tags=["same_tag"], purity=0.5, depth=[0] * L, alt=[0] * L, sentences=sents,
            ))
    qc_tie = dict(
        ladder=np.full((B + 1, K, 12), 8.2), reference=np.zeros((B + 1, 12)),
        length_bp=np.full((B, 2), 150.0), recovery=np.zeros((B, 2)),
        bulk=np.full((B, K, 2), 8.2),
    )
    cases.append(("edge_full_symmetric_ties", dict(notes=notes_tie, panels=panels_abs, qc=qc_tie), dict(all_na=False)))

    return cases
