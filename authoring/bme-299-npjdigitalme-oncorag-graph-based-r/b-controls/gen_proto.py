"""Independent synthetic oncology archive generator strictly from CONTRACT.md."""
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


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    # Somatic identity reads
    n_truncal_range: Tuple[int, int]
    n_branch_range: Tuple[int, int]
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
    offset_max: int
    day_jitter_sd: float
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
        n_truncal_range=(3, 5), n_branch_range=(4, 6), subclonal_prob=0.25,
        mean_depth=36.0, reg_depth_scale=0.85, p_locus_drop=0.08,
        eps_base=0.008, eps_batch_sd=0.35, eps_locus_sd=0.35, kappa_bb=90.0,
        f_mean=0.48, f_block_sd=0.55, f_sec_sd=0.18, sigma_purity_obs=0.040,
        p_tie_date=0.25, offset_max=5, day_jitter_sd=1.8, p_day_nan=0.12,
        p_tag_keep=0.52, p_tag_confuse=0.09, p_tag_swap=0.03,
        alpha_mean=7.15, sigma_alpha_block=0.75, sigma_alpha_sec=0.45,
        beta_mean=-0.65, sigma_beta_block=0.35, sigma_beta_sec=0.15,
        sigma_dosage=0.36, sigma_dosage_sec=0.07,
        sigma_cal_gain=0.65, sigma_cal_slope=0.30, sigma_cal_probe=0.30,
        abrupt_cal_prob=0.10, abrupt_cal_mag=1.1,
        sigma_ladder=0.22, sigma_ref=0.18,
        sigma_rec_true=0.45, sigma_rec_obs=0.16, sigma_eta_target=0.18,
        sigma_bulk=0.48, p_chart_no_bulk=0.10, p_bulk_nan=0.15,
        call_probs=(0.28, 0.14, 0.43, 0.15), distractor_rate=0.6,
    ),
    RegimeSpec(
        name="R02_tag_loss_and_confusion",
        n_truncal_range=(3, 5), n_branch_range=(4, 6), subclonal_prob=0.25,
        mean_depth=34.0, reg_depth_scale=0.85, p_locus_drop=0.10,
        eps_base=0.009, eps_batch_sd=0.40, eps_locus_sd=0.35, kappa_bb=85.0,
        f_mean=0.46, f_block_sd=0.55, f_sec_sd=0.18, sigma_purity_obs=0.042,
        p_tie_date=0.30, offset_max=6, day_jitter_sd=2.0, p_day_nan=0.18,
        p_tag_keep=0.22, p_tag_confuse=0.26, p_tag_swap=0.12,
        alpha_mean=7.15, sigma_alpha_block=0.75, sigma_alpha_sec=0.45,
        beta_mean=-0.65, sigma_beta_block=0.35, sigma_beta_sec=0.15,
        sigma_dosage=0.42, sigma_dosage_sec=0.07,
        sigma_cal_gain=0.65, sigma_cal_slope=0.30, sigma_cal_probe=0.30,
        abrupt_cal_prob=0.10, abrupt_cal_mag=1.1,
        sigma_ladder=0.22, sigma_ref=0.18,
        sigma_rec_true=0.45, sigma_rec_obs=0.16, sigma_eta_target=0.18,
        sigma_bulk=0.48, p_chart_no_bulk=0.10, p_bulk_nan=0.15,
        call_probs=(0.28, 0.14, 0.43, 0.15), distractor_rate=0.7,
    ),
    RegimeSpec(
        name="R03_date_offsets_and_ties",
        n_truncal_range=(3, 5), n_branch_range=(4, 6), subclonal_prob=0.28,
        mean_depth=30.0, reg_depth_scale=0.80, p_locus_drop=0.12,
        eps_base=0.009, eps_batch_sd=0.35, eps_locus_sd=0.35, kappa_bb=85.0,
        f_mean=0.46, f_block_sd=0.55, f_sec_sd=0.18, sigma_purity_obs=0.042,
        p_tie_date=0.55, offset_max=25, day_jitter_sd=1.6, p_day_nan=0.32,
        p_tag_keep=0.40, p_tag_confuse=0.14, p_tag_swap=0.05,
        alpha_mean=7.15, sigma_alpha_block=0.75, sigma_alpha_sec=0.45,
        beta_mean=-0.65, sigma_beta_block=0.35, sigma_beta_sec=0.15,
        sigma_dosage=0.38, sigma_dosage_sec=0.07,
        sigma_cal_gain=0.70, sigma_cal_slope=0.30, sigma_cal_probe=0.30,
        abrupt_cal_prob=0.12, abrupt_cal_mag=1.1,
        sigma_ladder=0.23, sigma_ref=0.18,
        sigma_rec_true=0.45, sigma_rec_obs=0.16, sigma_eta_target=0.18,
        sigma_bulk=0.48, p_chart_no_bulk=0.12, p_bulk_nan=0.18,
        call_probs=(0.27, 0.15, 0.43, 0.15), distractor_rate=0.6,
    ),
    RegimeSpec(
        name="R04_shared_clone_low_depth",
        n_truncal_range=(6, 8), n_branch_range=(3, 5), subclonal_prob=0.35,
        mean_depth=16.0, reg_depth_scale=0.65, p_locus_drop=0.22,
        eps_base=0.010, eps_batch_sd=0.40, eps_locus_sd=0.40, kappa_bb=70.0,
        f_mean=0.45, f_block_sd=0.60, f_sec_sd=0.18, sigma_purity_obs=0.045,
        p_tie_date=0.30, offset_max=8, day_jitter_sd=2.2, p_day_nan=0.15,
        p_tag_keep=0.42, p_tag_confuse=0.12, p_tag_swap=0.04,
        alpha_mean=7.15, sigma_alpha_block=0.75, sigma_alpha_sec=0.42,
        beta_mean=-0.70, sigma_beta_block=0.38, sigma_beta_sec=0.15,
        sigma_dosage=0.45, sigma_dosage_sec=0.07,
        sigma_cal_gain=0.65, sigma_cal_slope=0.30, sigma_cal_probe=0.30,
        abrupt_cal_prob=0.10, abrupt_cal_mag=1.1,
        sigma_ladder=0.22, sigma_ref=0.18,
        sigma_rec_true=0.45, sigma_rec_obs=0.16, sigma_eta_target=0.18,
        sigma_bulk=0.48, p_chart_no_bulk=0.10, p_bulk_nan=0.15,
        call_probs=(0.28, 0.14, 0.43, 0.15), distractor_rate=0.6,
    ),
    RegimeSpec(
        name="R05_batch_correlated_seq_errors",
        n_truncal_range=(3, 5), n_branch_range=(4, 6), subclonal_prob=0.25,
        mean_depth=34.0, reg_depth_scale=0.80, p_locus_drop=0.10,
        eps_base=0.022, eps_batch_sd=0.75, eps_locus_sd=0.75, kappa_bb=50.0,
        f_mean=0.44, f_block_sd=0.55, f_sec_sd=0.18, sigma_purity_obs=0.042,
        p_tie_date=0.28, offset_max=7, day_jitter_sd=2.0, p_day_nan=0.15,
        p_tag_keep=0.42, p_tag_confuse=0.14, p_tag_swap=0.05,
        alpha_mean=7.15, sigma_alpha_block=0.75, sigma_alpha_sec=0.45,
        beta_mean=-0.65, sigma_beta_block=0.35, sigma_beta_sec=0.15,
        sigma_dosage=0.38, sigma_dosage_sec=0.07,
        sigma_cal_gain=0.65, sigma_cal_slope=0.30, sigma_cal_probe=0.30,
        abrupt_cal_prob=0.10, abrupt_cal_mag=1.1,
        sigma_ladder=0.23, sigma_ref=0.18,
        sigma_rec_true=0.45, sigma_rec_obs=0.16, sigma_eta_target=0.18,
        sigma_bulk=0.48, p_chart_no_bulk=0.10, p_bulk_nan=0.15,
        call_probs=(0.28, 0.14, 0.43, 0.15), distractor_rate=0.6,
    ),
    RegimeSpec(
        name="R06_strong_ladder_cal_drift",
        n_truncal_range=(3, 5), n_branch_range=(4, 6), subclonal_prob=0.25,
        mean_depth=35.0, reg_depth_scale=0.85, p_locus_drop=0.08,
        eps_base=0.008, eps_batch_sd=0.35, eps_locus_sd=0.35, kappa_bb=90.0,
        f_mean=0.48, f_block_sd=0.55, f_sec_sd=0.18, sigma_purity_obs=0.040,
        p_tie_date=0.25, offset_max=5, day_jitter_sd=1.8, p_day_nan=0.12,
        p_tag_keep=0.50, p_tag_confuse=0.10, p_tag_swap=0.03,
        alpha_mean=7.15, sigma_alpha_block=0.75, sigma_alpha_sec=0.45,
        beta_mean=-0.70, sigma_beta_block=0.35, sigma_beta_sec=0.15,
        sigma_dosage=0.36, sigma_dosage_sec=0.07,
        sigma_cal_gain=1.35, sigma_cal_slope=0.75, sigma_cal_probe=0.70,
        abrupt_cal_prob=0.35, abrupt_cal_mag=1.8,
        sigma_ladder=0.24, sigma_ref=0.20,
        sigma_rec_true=0.48, sigma_rec_obs=0.16, sigma_eta_target=0.18,
        sigma_bulk=0.50, p_chart_no_bulk=0.20, p_bulk_nan=0.25,
        call_probs=(0.28, 0.14, 0.43, 0.15), distractor_rate=0.6,
    ),
    RegimeSpec(
        name="R07_noisy_ref_and_dosage_heavy",
        n_truncal_range=(4, 6), n_branch_range=(4, 6), subclonal_prob=0.28,
        mean_depth=30.0, reg_depth_scale=0.80, p_locus_drop=0.10,
        eps_base=0.009, eps_batch_sd=0.35, eps_locus_sd=0.35, kappa_bb=85.0,
        f_mean=0.47, f_block_sd=0.55, f_sec_sd=0.18, sigma_purity_obs=0.042,
        p_tie_date=0.28, offset_max=6, day_jitter_sd=1.8, p_day_nan=0.15,
        p_tag_keep=0.44, p_tag_confuse=0.12, p_tag_swap=0.04,
        alpha_mean=7.15, sigma_alpha_block=0.75, sigma_alpha_sec=0.42,
        beta_mean=-0.65, sigma_beta_block=0.35, sigma_beta_sec=0.15,
        sigma_dosage=0.60, sigma_dosage_sec=0.08,
        sigma_cal_gain=0.85, sigma_cal_slope=0.35, sigma_cal_probe=0.35,
        abrupt_cal_prob=0.15, abrupt_cal_mag=1.2,
        sigma_ladder=0.24, sigma_ref=0.34,
        sigma_rec_true=0.45, sigma_rec_obs=0.18, sigma_eta_target=0.18,
        sigma_bulk=0.48, p_chart_no_bulk=0.25, p_bulk_nan=0.25,
        call_probs=(0.28, 0.14, 0.43, 0.15), distractor_rate=0.6,
    ),
    RegimeSpec(
        name="R08_bulk_absent_all_nan",
        n_truncal_range=(3, 5), n_branch_range=(4, 6), subclonal_prob=0.25,
        mean_depth=35.0, reg_depth_scale=0.85, p_locus_drop=0.08,
        eps_base=0.008, eps_batch_sd=0.35, eps_locus_sd=0.35, kappa_bb=90.0,
        f_mean=0.48, f_block_sd=0.55, f_sec_sd=0.18, sigma_purity_obs=0.040,
        p_tie_date=0.25, offset_max=5, day_jitter_sd=1.8, p_day_nan=0.12,
        p_tag_keep=0.50, p_tag_confuse=0.10, p_tag_swap=0.03,
        alpha_mean=7.15, sigma_alpha_block=0.75, sigma_alpha_sec=0.45,
        beta_mean=-0.70, sigma_beta_block=0.35, sigma_beta_sec=0.15,
        sigma_dosage=0.42, sigma_dosage_sec=0.07,
        sigma_cal_gain=0.80, sigma_cal_slope=0.35, sigma_cal_probe=0.35,
        abrupt_cal_prob=0.15, abrupt_cal_mag=1.3,
        sigma_ladder=0.22, sigma_ref=0.20,
        sigma_rec_true=0.50, sigma_rec_obs=0.18, sigma_eta_target=0.20,
        sigma_bulk=0.50, p_chart_no_bulk=1.00, p_bulk_nan=1.00,
        call_probs=(0.28, 0.14, 0.43, 0.15), distractor_rate=0.6,
    ),
    RegimeSpec(
        name="R09_steep_ffpe_fragmentation",
        n_truncal_range=(3, 5), n_branch_range=(4, 6), subclonal_prob=0.25,
        mean_depth=34.0, reg_depth_scale=0.85, p_locus_drop=0.10,
        eps_base=0.009, eps_batch_sd=0.35, eps_locus_sd=0.35, kappa_bb=85.0,
        f_mean=0.48, f_block_sd=0.55, f_sec_sd=0.18, sigma_purity_obs=0.040,
        p_tie_date=0.25, offset_max=6, day_jitter_sd=1.8, p_day_nan=0.12,
        p_tag_keep=0.50, p_tag_confuse=0.10, p_tag_swap=0.03,
        alpha_mean=7.25, sigma_alpha_block=0.75, sigma_alpha_sec=0.45,
        beta_mean=-1.35, sigma_beta_block=0.45, sigma_beta_sec=0.20,
        sigma_dosage=0.38, sigma_dosage_sec=0.07,
        sigma_cal_gain=0.75, sigma_cal_slope=0.45, sigma_cal_probe=0.35,
        abrupt_cal_prob=0.15, abrupt_cal_mag=1.3,
        sigma_ladder=0.24, sigma_ref=0.20,
        sigma_rec_true=0.75, sigma_rec_obs=0.22, sigma_eta_target=0.28,
        sigma_bulk=0.45, p_chart_no_bulk=0.05, p_bulk_nan=0.10,
        call_probs=(0.28, 0.14, 0.43, 0.15), distractor_rate=0.6,
    ),
    RegimeSpec(
        name="R10_low_purity_noisy_cellularity",
        n_truncal_range=(4, 6), n_branch_range=(4, 6), subclonal_prob=0.22,
        mean_depth=42.0, reg_depth_scale=0.85, p_locus_drop=0.08,
        eps_base=0.008, eps_batch_sd=0.35, eps_locus_sd=0.35, kappa_bb=90.0,
        f_mean=0.27, f_block_sd=0.50, f_sec_sd=0.14, sigma_purity_obs=0.060,
        p_tie_date=0.25, offset_max=6, day_jitter_sd=1.8, p_day_nan=0.12,
        p_tag_keep=0.48, p_tag_confuse=0.10, p_tag_swap=0.03,
        alpha_mean=7.90, sigma_alpha_block=0.75, sigma_alpha_sec=0.42,
        beta_mean=-0.65, sigma_beta_block=0.35, sigma_beta_sec=0.15,
        sigma_dosage=0.40, sigma_dosage_sec=0.07,
        sigma_cal_gain=0.70, sigma_cal_slope=0.30, sigma_cal_probe=0.30,
        abrupt_cal_prob=0.12, abrupt_cal_mag=1.2,
        sigma_ladder=0.22, sigma_ref=0.18,
        sigma_rec_true=0.45, sigma_rec_obs=0.16, sigma_eta_target=0.18,
        sigma_bulk=0.48, p_chart_no_bulk=0.10, p_bulk_nan=0.15,
        call_probs=(0.28, 0.14, 0.43, 0.15), distractor_rate=0.6,
    ),
    RegimeSpec(
        name="R11_boundary_heavy_neg_and_na",
        n_truncal_range=(3, 5), n_branch_range=(4, 6), subclonal_prob=0.25,
        mean_depth=35.0, reg_depth_scale=0.85, p_locus_drop=0.08,
        eps_base=0.008, eps_batch_sd=0.35, eps_locus_sd=0.35, kappa_bb=90.0,
        f_mean=0.46, f_block_sd=0.55, f_sec_sd=0.18, sigma_purity_obs=0.042,
        p_tie_date=0.25, offset_max=6, day_jitter_sd=1.8, p_day_nan=0.12,
        p_tag_keep=0.48, p_tag_confuse=0.10, p_tag_swap=0.03,
        alpha_mean=6.95, sigma_alpha_block=0.65, sigma_alpha_sec=0.42,
        beta_mean=-0.70, sigma_beta_block=0.35, sigma_beta_sec=0.15,
        sigma_dosage=0.38, sigma_dosage_sec=0.07,
        sigma_cal_gain=0.70, sigma_cal_slope=0.30, sigma_cal_probe=0.30,
        abrupt_cal_prob=0.12, abrupt_cal_mag=1.2,
        sigma_ladder=0.23, sigma_ref=0.18,
        sigma_rec_true=0.45, sigma_rec_obs=0.16, sigma_eta_target=0.18,
        sigma_bulk=0.48, p_chart_no_bulk=0.15, p_bulk_nan=0.18,
        call_probs=(0.18, 0.12, 0.46, 0.24), distractor_rate=1.2,
    ),
    RegimeSpec(
        name="R12_compound_multi_stress",
        n_truncal_range=(4, 6), n_branch_range=(4, 6), subclonal_prob=0.30,
        mean_depth=24.0, reg_depth_scale=0.75, p_locus_drop=0.14,
        eps_base=0.014, eps_batch_sd=0.55, eps_locus_sd=0.50, kappa_bb=65.0,
        f_mean=0.36, f_block_sd=0.55, f_sec_sd=0.16, sigma_purity_obs=0.050,
        p_tie_date=0.35, offset_max=14, day_jitter_sd=2.2, p_day_nan=0.22,
        p_tag_keep=0.34, p_tag_confuse=0.18, p_tag_swap=0.06,
        alpha_mean=7.50, sigma_alpha_block=0.75, sigma_alpha_sec=0.45,
        beta_mean=-0.85, sigma_beta_block=0.38, sigma_beta_sec=0.16,
        sigma_dosage=0.46, sigma_dosage_sec=0.08,
        sigma_cal_gain=1.00, sigma_cal_slope=0.50, sigma_cal_probe=0.45,
        abrupt_cal_prob=0.20, abrupt_cal_mag=1.5,
        sigma_ladder=0.24, sigma_ref=0.24,
        sigma_rec_true=0.55, sigma_rec_obs=0.18, sigma_eta_target=0.20,
        sigma_bulk=0.50, p_chart_no_bulk=0.30, p_bulk_nan=0.30,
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


def generate_chart(
    spec: RegimeSpec,
    rng: np.random.Generator,
    B: int = 8,
    K: int = 5,
    L: int = 14,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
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
    n_truncal = min(n_truncal, L)
    n_branch = min(n_branch, L - n_truncal)
    n_private = L - n_truncal - n_branch

    perm_blocks = rng.permutation(K)
    clades = [
        perm_blocks[:2],
        perm_blocks[2:4],
        perm_blocks[:3],
        perm_blocks[2:],
        perm_blocks[1:4],
    ]
    locus_idx = 0
    for _ in range(n_truncal):
        base_ccf = rng.uniform(0.85, 1.0) if rng.random() > spec.subclonal_prob else rng.uniform(0.45, 0.85)
        Z[:, locus_idx] = np.clip(base_ccf + rng.normal(0.0, 0.04, size=K), 0.1, 1.0)
        locus_idx += 1
    for _ in range(n_branch):
        clade = clades[int(rng.integers(0, len(clades)))]
        ccf = rng.uniform(0.82, 1.0) if rng.random() > spec.subclonal_prob else rng.uniform(0.38, 0.82)
        for s in clade:
            Z[s, locus_idx] = float(np.clip(ccf + rng.normal(0.0, 0.05), 0.15, 1.0))
        locus_idx += 1
    for idx in range(n_private):
        s = int(perm_blocks[idx % K])
        ccf = rng.uniform(0.80, 1.0) if rng.random() > spec.subclonal_prob else rng.uniform(0.40, 0.80)
        Z[s, locus_idx] = float(ccf)
        locus_idx += 1
    Z = Z[:, rng.permutation(L)]

    locus_eff = np.exp(rng.normal(0.0, 0.25, size=L))
    u_batch = rng.normal(0.0, spec.eps_batch_sd, size=T)
    v_batch_locus = rng.normal(0.0, spec.eps_locus_sd, size=(T, L))
    eps_mat = np.clip(spec.eps_base * np.exp(u_batch[:, None] + v_batch_locus), 1e-4, 0.14)

    depth = np.zeros((T, K, L), dtype=int)
    alt = np.zeros((T, K, L), dtype=int)
    for t in range(T):
        d_scale = spec.reg_depth_scale if t == 0 else 1.0
        for i in range(K):
            s = s_of(t, i)
            aliq_eff = float(np.exp(rng.normal(0.0, 0.22)))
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
            cur_d += int(rng.integers(6, 55))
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
                if rng.random() < 0.04:
                    jitter += int(rng.integers(-15, 16))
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
