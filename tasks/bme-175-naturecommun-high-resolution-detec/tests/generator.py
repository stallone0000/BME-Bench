"""Independent hidden synthetic scDNA chromosome panel generator for BME-Bench."""
import numpy as np

STATES = np.array(
    [[1, 0], [1, 1], [2, 0], [2, 1], [3, 0], [2, 2], [3, 1]],
    dtype=np.int64,
)
ALTERED_INDICES = np.array([0, 2, 3, 4, 5, 6], dtype=np.int64)
DROPOUT_RETENTION = 0.075

N_CELLS = 144
N_BINS = 1280
LINEAGE_SIZE = 8
N_LINEAGES = N_CELLS // LINEAGE_SIZE  # 18
PANELS_PER_REGIME = 3

# 12 distinct adversarial clinical/physical scDNA regimes strictly within CONTRACT.md
REGIMES = [
    {
        "id": "R01_baseline_balanced",
        "description": "Balanced diploid-majority scDNA panel with mixed focal/long events and moderate dropout",
        "base_exp": 115.0,
        "sigma_range": (0.16, 0.21),
        "error_range": (0.010, 0.020),
        "precision_range": (38.0, 58.0),
        "tau_lib": 0.18,
        "tau_loc": 0.14,
        "loc_phi": 0.90,
        "p_ado_enter": 0.008,
        "ado_mean_len": 3.5,
        "het_rate": 0.22,
        "p_desert": 0.08,
        "desert_mean_len": 4.0,
        "state_weights": [0.22, 0.18, 0.24, 0.12, 0.12, 0.12],
        "focal_prob": 0.42,
        "n_shared_per_lineage": (3, 4),
        "n_private_per_cell": (1, 2),
        "carrier_counts": [3, 4, 5, 6, 7, 8],
        "shuffle_groups": False,
        "neg_group_ids": False,
        "lineage_conflict_prob": 0.0,
    },
    {
        "id": "R02_persistent_dropout_storm",
        "description": "Severe persistent homolog dropout tracts mimicking deletions and CN-LOH",
        "base_exp": 120.0,
        "sigma_range": (0.16, 0.21),
        "error_range": (0.010, 0.018),
        "precision_range": (42.0, 62.0),
        "tau_lib": 0.18,
        "tau_loc": 0.14,
        "loc_phi": 0.88,
        "p_ado_enter": 0.016,
        "ado_mean_len": 7.5,
        "het_rate": 0.25,
        "p_desert": 0.07,
        "desert_mean_len": 3.5,
        "state_weights": [0.26, 0.20, 0.20, 0.12, 0.11, 0.11],
        "focal_prob": 0.40,
        "n_shared_per_lineage": (3, 4),
        "n_private_per_cell": (1, 2),
        "carrier_counts": [3, 4, 5, 6, 7, 8],
        "shuffle_groups": True,
        "neg_group_ids": False,
        "lineage_conflict_prob": 0.0,
    },
    {
        "id": "R03_strong_locus_wave",
        "description": "Severe spatially correlated panel-wide locus bias and strong cell library offsets",
        "base_exp": 120.0,
        "sigma_range": (0.16, 0.22),
        "error_range": (0.012, 0.022),
        "precision_range": (38.0, 56.0),
        "tau_lib": 0.34,
        "tau_loc": 0.28,
        "loc_phi": 0.94,
        "p_ado_enter": 0.008,
        "ado_mean_len": 4.0,
        "het_rate": 0.22,
        "p_desert": 0.09,
        "desert_mean_len": 4.5,
        "state_weights": [0.22, 0.16, 0.26, 0.12, 0.12, 0.12],
        "focal_prob": 0.40,
        "n_shared_per_lineage": (3, 4),
        "n_private_per_cell": (1, 2),
        "carrier_counts": [3, 4, 5, 6, 7, 8],
        "shuffle_groups": True,
        "neg_group_ids": False,
        "lineage_conflict_prob": 0.0,
    },
    {
        "id": "R04_cnloh_and_balanced_gain",
        "description": "Enriched for depth-ambiguous allelic states: (2,0) CN-LOH, (3,0) vs (2,1), (2,2) vs (3,1)",
        "base_exp": 115.0,
        "sigma_range": (0.16, 0.21),
        "error_range": (0.012, 0.022),
        "precision_range": (36.0, 56.0),
        "tau_lib": 0.20,
        "tau_loc": 0.16,
        "loc_phi": 0.90,
        "p_ado_enter": 0.010,
        "ado_mean_len": 4.5,
        "het_rate": 0.24,
        "p_desert": 0.08,
        "desert_mean_len": 3.5,
        "state_weights": [0.10, 0.28, 0.14, 0.18, 0.15, 0.15],
        "focal_prob": 0.40,
        "n_shared_per_lineage": (3, 4),
        "n_private_per_cell": (1, 2),
        "carrier_counts": [3, 4, 5, 6, 7, 8],
        "shuffle_groups": False,
        "neg_group_ids": True,
        "lineage_conflict_prob": 0.0,
    },
    {
        "id": "R05_focal_events_and_boundaries",
        "description": "High proportion of short focal alterations (3-8 bins) including chromosome boundary events",
        "base_exp": 135.0,
        "sigma_range": (0.14, 0.19),
        "error_range": (0.010, 0.018),
        "precision_range": (45.0, 65.0),
        "tau_lib": 0.18,
        "tau_loc": 0.15,
        "loc_phi": 0.88,
        "p_ado_enter": 0.008,
        "ado_mean_len": 3.5,
        "het_rate": 0.24,
        "p_desert": 0.06,
        "desert_mean_len": 3.0,
        "state_weights": [0.22, 0.20, 0.22, 0.12, 0.12, 0.12],
        "focal_prob": 0.65,
        "n_shared_per_lineage": (3, 5),
        "n_private_per_cell": (1, 2),
        "carrier_counts": [3, 4, 5, 6, 7, 8],
        "shuffle_groups": True,
        "neg_group_ids": False,
        "lineage_conflict_prob": 0.0,
    },
    {
        "id": "R06_low_coverage_poisson",
        "description": "Low fragment depth with pronounced Poisson shot noise and sparse allelic counts",
        "base_exp": 38.0,
        "sigma_range": (0.14, 0.20),
        "error_range": (0.010, 0.020),
        "precision_range": (40.0, 60.0),
        "tau_lib": 0.20,
        "tau_loc": 0.15,
        "loc_phi": 0.90,
        "p_ado_enter": 0.007,
        "ado_mean_len": 3.5,
        "het_rate": 0.34,
        "p_desert": 0.08,
        "desert_mean_len": 4.0,
        "state_weights": [0.22, 0.18, 0.24, 0.12, 0.12, 0.12],
        "focal_prob": 0.34,
        "n_shared_per_lineage": (3, 4),
        "n_private_per_cell": (1, 2),
        "carrier_counts": [3, 4, 5, 6, 7, 8],
        "shuffle_groups": False,
        "neg_group_ids": False,
        "lineage_conflict_prob": 0.0,
    },
    {
        "id": "R07_high_scatter_heterogeneous_qc",
        "description": "Wide cell-to-cell heterogeneity in sigma, precision, and haplotype error within each panel",
        "base_exp": 125.0,
        "sigma_range": (0.13, 0.30),
        "error_range": (0.008, 0.045),
        "precision_range": (20.0, 65.0),
        "tau_lib": 0.22,
        "tau_loc": 0.16,
        "loc_phi": 0.90,
        "p_ado_enter": 0.009,
        "ado_mean_len": 4.0,
        "het_rate": 0.23,
        "p_desert": 0.09,
        "desert_mean_len": 4.0,
        "state_weights": [0.22, 0.18, 0.24, 0.12, 0.12, 0.12],
        "focal_prob": 0.38,
        "n_shared_per_lineage": (3, 4),
        "n_private_per_cell": (1, 2),
        "carrier_counts": [3, 4, 5, 6, 7, 8],
        "shuffle_groups": True,
        "neg_group_ids": True,
        "lineage_conflict_prob": 0.0,
    },
    {
        "id": "R08_sparse_het_deserts",
        "description": "Contiguous germline homozygous deserts (TOTAL=0) forcing depth-allele fusion across gaps",
        "base_exp": 125.0,
        "sigma_range": (0.15, 0.20),
        "error_range": (0.010, 0.020),
        "precision_range": (40.0, 60.0),
        "tau_lib": 0.20,
        "tau_loc": 0.18,
        "loc_phi": 0.91,
        "p_ado_enter": 0.008,
        "ado_mean_len": 4.0,
        "het_rate": 0.24,
        "p_desert": 0.24,
        "desert_mean_len": 10.0,
        "state_weights": [0.24, 0.14, 0.26, 0.12, 0.12, 0.12],
        "focal_prob": 0.36,
        "n_shared_per_lineage": (3, 4),
        "n_private_per_cell": (1, 2),
        "carrier_counts": [3, 4, 5, 6, 7, 8],
        "shuffle_groups": False,
        "neg_group_ids": False,
        "lineage_conflict_prob": 0.0,
    },
    {
        "id": "R09_noisy_baf_high_error",
        "description": "Elevated haplotype assignment error and low beta-binomial precision (overdispersed BAF)",
        "base_exp": 125.0,
        "sigma_range": (0.15, 0.20),
        "error_range": (0.030, 0.055),
        "precision_range": (16.0, 28.0),
        "tau_lib": 0.18,
        "tau_loc": 0.15,
        "loc_phi": 0.89,
        "p_ado_enter": 0.009,
        "ado_mean_len": 4.5,
        "het_rate": 0.26,
        "p_desert": 0.08,
        "desert_mean_len": 4.0,
        "state_weights": [0.22, 0.18, 0.24, 0.12, 0.12, 0.12],
        "focal_prob": 0.36,
        "n_shared_per_lineage": (3, 4),
        "n_private_per_cell": (1, 2),
        "carrier_counts": [3, 4, 5, 6, 7, 8],
        "shuffle_groups": True,
        "neg_group_ids": False,
        "lineage_conflict_prob": 0.0,
    },
    {
        "id": "R10_subclonal_lineage_conflict",
        "description": "Partial-lineage subclones (3-5 of 8 cells), overlapping discordant sibling events, arbitrary group IDs",
        "base_exp": 120.0,
        "sigma_range": (0.16, 0.21),
        "error_range": (0.010, 0.020),
        "precision_range": (38.0, 58.0),
        "tau_lib": 0.20,
        "tau_loc": 0.16,
        "loc_phi": 0.90,
        "p_ado_enter": 0.009,
        "ado_mean_len": 4.5,
        "het_rate": 0.23,
        "p_desert": 0.08,
        "desert_mean_len": 4.0,
        "state_weights": [0.22, 0.18, 0.24, 0.12, 0.12, 0.12],
        "focal_prob": 0.42,
        "n_shared_per_lineage": (4, 5),
        "n_private_per_cell": (1, 2),
        "carrier_counts": [3, 3, 4, 4, 5],
        "shuffle_groups": True,
        "neg_group_ids": True,
        "lineage_conflict_prob": 0.45,
    },
    {
        "id": "R11_extreme_library_and_load",
        "description": "Large cell library offsets and elevated chromosome altered load (still diploid majority)",
        "base_exp": 115.0,
        "sigma_range": (0.16, 0.22),
        "error_range": (0.010, 0.022),
        "precision_range": (36.0, 56.0),
        "tau_lib": 0.42,
        "tau_loc": 0.20,
        "loc_phi": 0.92,
        "p_ado_enter": 0.009,
        "ado_mean_len": 4.5,
        "het_rate": 0.23,
        "p_desert": 0.08,
        "desert_mean_len": 4.0,
        "state_weights": [0.16, 0.16, 0.26, 0.14, 0.14, 0.14],
        "focal_prob": 0.34,
        "n_shared_per_lineage": (4, 6),
        "n_private_per_cell": (2, 3),
        "carrier_counts": [3, 4, 5, 6, 7, 8],
        "shuffle_groups": True,
        "neg_group_ids": False,
        "lineage_conflict_prob": 0.15,
    },
    {
        "id": "R12_coupled_adversarial_stress",
        "description": "Coupled stress: persistent dropout + strong locus waves + library offsets + subclones + deserts",
        "base_exp": 95.0,
        "sigma_range": (0.16, 0.24),
        "error_range": (0.014, 0.030),
        "precision_range": (28.0, 50.0),
        "tau_lib": 0.30,
        "tau_loc": 0.24,
        "loc_phi": 0.93,
        "p_ado_enter": 0.013,
        "ado_mean_len": 6.0,
        "het_rate": 0.25,
        "p_desert": 0.14,
        "desert_mean_len": 6.5,
        "state_weights": [0.22, 0.18, 0.22, 0.13, 0.12, 0.13],
        "focal_prob": 0.42,
        "n_shared_per_lineage": (3, 5),
        "n_private_per_cell": (1, 2),
        "carrier_counts": [3, 4, 5, 6],
        "shuffle_groups": True,
        "neg_group_ids": True,
        "lineage_conflict_prob": 0.25,
    },
]


def _sample_event_length(rng: np.random.Generator, focal_prob: float, max_len: int) -> int:
    u = rng.random()
    if u < focal_prob:
        # Focal events: 3 to 9 bins (heavy on 3-7)
        length = int(rng.choice([3, 4, 5, 6, 7, 8, 9], p=[0.18, 0.20, 0.18, 0.15, 0.12, 0.10, 0.07]))
    elif u < focal_prob + 0.55 * (1.0 - focal_prob):
        # Medium tracts: 10 to 28 bins
        length = int(rng.integers(10, 29))
    else:
        # Longer tracts: 29 to 78 bins
        length = int(rng.integers(29, 79))
    return max(3, min(length, max_len))


def _sample_start(rng: np.random.Generator, n_bins: int, length: int) -> int:
    u = rng.random()
    if u < 0.025:
        return 0
    if u < 0.050:
        return n_bins - length
    return int(rng.integers(0, n_bins - length + 1))


def _generate_ar1(rng: np.random.Generator, n_bins: int, tau: float, phi: float) -> np.ndarray:
    if tau <= 0.0:
        return np.zeros(n_bins, dtype=np.float64)
    z = rng.standard_normal(n_bins)
    out = np.empty(n_bins, dtype=np.float64)
    scale = tau * np.sqrt(max(1e-12, 1.0 - phi * phi))
    out[0] = tau * z[0]
    for j in range(1, n_bins):
        out[j] = phi * out[j - 1] + scale * z[j]
    return out


def _generate_desert_mask(
    rng: np.random.Generator, n_bins: int, p_desert: float, mean_len: float
) -> np.ndarray:
    if p_desert <= 0.0:
        return np.zeros(n_bins, dtype=bool)
    p_exit = 1.0 / max(1.0, mean_len)
    p_enter = p_desert * p_exit / max(1e-6, 1.0 - p_desert)
    p_enter = min(0.5, p_enter)
    mask = np.zeros(n_bins, dtype=bool)
    in_desert = rng.random() < p_desert
    for j in range(n_bins):
        mask[j] = in_desert
        if in_desert:
            if rng.random() < p_exit:
                in_desert = False
        else:
            if rng.random() < p_enter:
                in_desert = True
    return mask


def _generate_dropout_matrix(
    rng: np.random.Generator, n_cells: int, n_bins: int, p_enter: float, mean_len: float
) -> np.ndarray:
    """Markov chain over amplification state: 0=none, 1=suppress major, 2=suppress minor."""
    amp = np.zeros((n_cells, n_bins), dtype=np.int8)
    if p_enter <= 0.0:
        return amp
    p_exit = 1.0 / max(1.0, mean_len)
    pi_drop = p_enter / (p_enter + p_exit)
    u = rng.random((n_cells, n_bins))
    # Initial state from stationary distribution
    cur = np.zeros(n_cells, dtype=np.int8)
    init_drop = u[:, 0] < pi_drop
    cur[init_drop] = np.where(u[init_drop, 0] < 0.5 * pi_drop, 1, 2)
    amp[:, 0] = cur
    half_enter = 0.5 * p_enter
    for j in range(1, n_bins):
        r = u[:, j]
        is_zero = cur == 0
        nxt = cur.copy()
        # From 0 -> 1 or 2
        to_1 = is_zero & (r < half_enter)
        to_2 = is_zero & (r >= half_enter) & (r < p_enter)
        nxt[to_1] = 1
        nxt[to_2] = 2
        # From 1/2 -> 0
        to_0 = (~is_zero) & (r < p_exit)
        nxt[to_0] = 0
        cur = nxt
        amp[:, j] = cur
    return amp


def _simulate_observations(
    rng: np.random.Generator,
    state_mat: np.ndarray,
    group: np.ndarray,
    cfg: dict,
) -> dict:
    n_cells, n_bins = state_mat.shape

    # Per-cell calibrated QC parameters
    sigma = rng.uniform(cfg["sigma_range"][0], cfg["sigma_range"][1], size=n_cells).astype(np.float64)
    error = rng.uniform(cfg["error_range"][0], cfg["error_range"][1], size=n_cells).astype(np.float64)
    precision = rng.uniform(
        cfg["precision_range"][0], cfg["precision_range"][1], size=n_cells
    ).astype(np.float64)

    # Expected diploid depth EXP (cell coverage variation * bin mappability profile)
    cell_cov = np.exp(rng.normal(0.0, 0.18, size=n_cells))
    bin_map_raw = _generate_ar1(rng, n_bins, tau=0.20, phi=0.82)
    bin_map = np.clip(np.exp(bin_map_raw), 0.45, 2.0)
    expected = (cfg["base_exp"] * cell_cov[:, None] * bin_map[None, :]).astype(np.float64)

    # Unobserved cell-wide library offset alpha_c and spatially correlated locus bias beta_j
    alpha = rng.normal(0.0, cfg["tau_lib"], size=n_cells)
    # Multi-scale zero-mean spatial locus bias (smooth wave + faster local fluctuation)
    beta_slow = _generate_ar1(rng, n_bins, tau=cfg["tau_loc"] * 0.85, phi=cfg["loc_phi"])
    beta_fast = _generate_ar1(rng, n_bins, tau=cfg["tau_loc"] * 0.5268, phi=0.65)
    beta = beta_slow + beta_fast

    # Independent cell-bin amplification scatter epsilon ~ N(0, sigma_c^2)
    eps = rng.normal(0.0, 1.0, size=(n_cells, n_bins)) * sigma[:, None]

    # Amplification / homolog dropout Markov chain
    amp = _generate_dropout_matrix(
        rng, n_cells, n_bins, cfg["p_ado_enter"], cfg["ado_mean_len"]
    )

    # Surviving homolog dosages per CONTRACT.md
    c_maj = STATES[state_mat, 0].astype(np.float64)
    c_min = STATES[state_mat, 1].astype(np.float64)
    two_homolog = c_min > 0.0

    d_maj = np.where(two_homolog & (amp == 1), DROPOUT_RETENTION * c_maj, c_maj)
    d_min = np.where(two_homolog & (amp == 2), DROPOUT_RETENTION * c_min, c_min)
    d_tot = d_maj + d_min

    # Depth mean & Poisson observation
    log_mult = np.clip(alpha[:, None] + beta[None, :] + eps, -6.0, 6.0)
    mu_obs = expected * (d_tot * 0.5) * np.exp(log_mult)
    obs = rng.poisson(np.maximum(mu_obs, 1e-12)).astype(np.int64)

    # Allelic site totals: local heterozygosity * same depth & dosage factors
    desert = _generate_desert_mask(rng, n_bins, cfg["p_desert"], cfg["desert_mean_len"])
    het_bin = rng.gamma(shape=2.5, scale=cfg["het_rate"] / 2.5, size=n_bins)
    het_bin[desert] = 0.0
    mu_site = mu_obs * het_bin[None, :]
    total = rng.poisson(np.maximum(mu_site, 0.0)).astype(np.int64)
    total[:, desert] = 0

    # Random local phase orientation (A/B flips randomly across bins and cells)
    flip = rng.random((n_cells, n_bins)) < 0.5
    f_maj = d_maj / d_tot
    f_a = np.where(flip, 1.0 - f_maj, f_maj)
    e_col = error[:, None]
    q_a = (1.0 - e_col) * f_a + e_col * (1.0 - f_a)
    q_a = np.clip(q_a, 1e-6, 1.0 - 1e-6)

    kappa = precision[:, None]
    a_counts = np.zeros((n_cells, n_bins), dtype=np.int64)
    pos = total > 0
    if np.any(pos):
        p_a = rng.beta(kappa.repeat(n_bins, axis=1)[pos] * q_a[pos],
                       kappa.repeat(n_bins, axis=1)[pos] * (1.0 - q_a[pos]))
        a_counts[pos] = rng.binomial(total[pos], p_a)
    b_counts = total - a_counts

    return {
        "obs": obs,
        "expected": expected,
        "A": a_counts,
        "B": b_counts,
        "group": group.astype(np.int64),
        "sigma": sigma,
        "precision": precision,
        "error": error,
    }


def _place_truth_events(
    rng: np.random.Generator, n_cells: int, n_bins: int, lineage_size: int, cfg: dict
):
    """Generate truth state matrix and truth events strictly obeying CONTRACT.md."""
    n_lineages = n_cells // lineage_size
    # Build lineage membership and group IDs
    if cfg["neg_group_ids"]:
        base_ids = np.array(
            [int(x) for x in rng.choice(np.arange(-5000, 5000), size=n_lineages, replace=False)],
            dtype=np.int64,
        )
    else:
        base_ids = (100 + 17 * np.arange(n_lineages, dtype=np.int64))
    group = np.repeat(base_ids, lineage_size)
    if cfg["shuffle_groups"]:
        perm = rng.permutation(n_cells)
        group = group[perm]

    lineage_members = [np.flatnonzero(group == gid) for gid in base_ids]
    state_mat = np.ones((n_cells, n_bins), dtype=np.int64)
    weights = np.asarray(cfg["state_weights"], dtype=np.float64)
    weights = weights / weights.sum()

    truth_events = []  # list of (cell, start, end, major, minor, is_shared)

    # 1. Shared lineage events (same state & exact endpoints in 3..8 members of one lineage)
    lo_sh, hi_sh = cfg["n_shared_per_lineage"]
    for members in lineage_members:
        n_sh = int(rng.integers(lo_sh, hi_sh + 1))
        placed_shared = []
        for _ in range(n_sh):
            k = int(rng.choice(cfg["carrier_counts"]))
            k = max(3, min(k, len(members)))
            carriers = rng.choice(members, size=k, replace=False)
            st_idx = int(rng.choice(ALTERED_INDICES, p=weights))
            length = _sample_event_length(rng, cfg["focal_prob"], max_len=min(80, n_bins // 4))
            for _attempt in range(40):
                start = _sample_start(rng, n_bins, length)
                end = start + length - 1
                lo = max(0, start - 1)
                hi = min(n_bins, end + 2)
                if np.all(state_mat[carriers, lo:hi] == 1):
                    state_mat[carriers, start : end + 1] = st_idx
                    maj, mn = int(STATES[st_idx, 0]), int(STATES[st_idx, 1])
                    for c in carriers:
                        truth_events.append((int(c), int(start), int(end), maj, mn, True))
                    placed_shared.append((carriers, start, end, st_idx))
                    break

        # Optional discordant overlapping events in non-carrier siblings of same lineage
        conflict_p = cfg.get("lineage_conflict_prob", 0.0)
        if conflict_p > 0.0 and placed_shared:
            for carriers, sh_start, sh_end, sh_idx in placed_shared:
                non_carriers = [int(c) for c in members if c not in carriers]
                if non_carriers and rng.random() < conflict_p:
                    c_other = int(rng.choice(non_carriers))
                    other_states = [int(x) for x in ALTERED_INDICES if int(x) != sh_idx]
                    alt_idx = int(rng.choice(other_states))
                    shift = int(rng.integers(-3, 4))
                    alt_len = max(3, (sh_end - sh_start + 1) + int(rng.integers(-2, 5)))
                    alt_start = max(0, min(n_bins - alt_len, sh_start + shift))
                    alt_end = alt_start + alt_len - 1
                    lo = max(0, alt_start - 1)
                    hi = min(n_bins, alt_end + 2)
                    if np.all(state_mat[c_other, lo:hi] == 1):
                        state_mat[c_other, alt_start : alt_end + 1] = alt_idx
                        maj, mn = int(STATES[alt_idx, 0]), int(STATES[alt_idx, 1])
                        truth_events.append((c_other, int(alt_start), int(alt_end), maj, mn, False))

    # 2. Private single-cell events
    lo_pr, hi_pr = cfg["n_private_per_cell"]
    for c in range(n_cells):
        n_pr = int(rng.integers(lo_pr, hi_pr + 1))
        for _ in range(n_pr):
            st_idx = int(rng.choice(ALTERED_INDICES, p=weights))
            length = _sample_event_length(rng, cfg["focal_prob"], max_len=min(60, n_bins // 5))
            for _attempt in range(40):
                start = _sample_start(rng, n_bins, length)
                end = start + length - 1
                lo = max(0, start - 1)
                hi = min(n_bins, end + 2)
                if np.all(state_mat[c, lo:hi] == 1):
                    state_mat[c, start : end + 1] = st_idx
                    maj, mn = int(STATES[st_idx, 0]), int(STATES[st_idx, 1])
                    truth_events.append((int(c), int(start), int(end), maj, mn, False))
                    break

    # Sanity assertions guaranteeing generated truth strictly satisfies CONTRACT.md
    bg_frac = float(np.mean(state_mat == 1))
    assert bg_frac > 0.60, f"Background fraction too low: {bg_frac:.3f}"
    return state_mat, group, truth_events


def generate_graded_panel(regime_idx: int, panel_idx: int):
    """Generate one deterministic hidden graded panel (C=144, M=1280)."""
    cfg = REGIMES[regime_idx]
    seed = 948271 + regime_idx * 10037 + panel_idx * 1013
    rng = np.random.default_rng(seed)
    state_mat, group, truth_events = _place_truth_events(
        rng, N_CELLS, N_BINS, LINEAGE_SIZE, cfg
    )
    data = _simulate_observations(rng, state_mat, group, cfg)
    return data, state_mat, truth_events


def generate_probe_panel(kind: str):
    """Generate small deterministic probe panels for anti-bypass, determinism, and boundary tests."""
    if kind == "stage_a":
        rng = np.random.default_rng(419283)
        c, m = 16, 128
        state_mat = np.ones((c, m), dtype=np.int64)
        state_mat[0:8, 20:46] = 3  # (2,1) strong shared event
        state_mat[9, 70:90] = 2    # (2,0) strong private CN-LOH
        group = np.array([10] * 8 + [20] * 8, dtype=np.int64)
        cfg = dict(REGIMES[0])
        cfg.update(base_exp=180.0, sigma_range=(0.12, 0.14), tau_lib=0.05, tau_loc=0.05,
                   p_ado_enter=0.0, p_desert=0.0, het_rate=0.30, error_range=(0.01, 0.015),
                   precision_range=(60.0, 70.0))
        return _simulate_observations(rng, state_mat, group, cfg), state_mat

    if kind == "stage_b":
        rng = np.random.default_rng(528391)
        c, m = 16, 128
        state_mat = np.ones((c, m), dtype=np.int64)
        state_mat[8:16, 60:90] = 0  # (1,0) strong shared deletion
        state_mat[2, 10:30] = 5     # (2,2) strong private gain
        group = np.array([30] * 8 + [40] * 8, dtype=np.int64)
        cfg = dict(REGIMES[0])
        cfg.update(base_exp=180.0, sigma_range=(0.12, 0.14), tau_lib=0.05, tau_loc=0.05,
                   p_ado_enter=0.0, p_desert=0.0, het_rate=0.30, error_range=(0.01, 0.015),
                   precision_range=(60.0, 70.0))
        return _simulate_observations(rng, state_mat, group, cfg), state_mat

    if kind == "determinism":
        rng = np.random.default_rng(637492)
        cfg = dict(REGIMES[11])
        state_mat, group, _ = _place_truth_events(rng, 24, 256, 8, cfg)
        return _simulate_observations(rng, state_mat, group, cfg), state_mat

    if kind == "boundary":
        rng = np.random.default_rng(746583)
        c, m = 16, 192
        state_mat = np.ones((c, m), dtype=np.int64)
        # Boundary 3-bin events at left [0,2] and right [M-3, M-1], plus interior events
        state_mat[0:4, 0:3] = 0       # left-end 3-bin deletion
        state_mat[4:8, m - 3 : m] = 3 # right-end 3-bin gain
        state_mat[8:12, 50:70] = 2    # interior CN-LOH
        state_mat[12, 100:112] = 6    # interior (3,1)
        # Scrambled negative and positive non-contiguous group IDs (8 per lineage)
        group = np.array([-42, 901, -42, 901, -42, 901, -42, 901,
                          901, -42, 901, -42, 901, -42, 901, -42], dtype=np.int64)
        cfg = dict(REGIMES[0])
        cfg.update(base_exp=110.0, sigma_range=(0.15, 0.25), tau_lib=0.25, tau_loc=0.15,
                   p_ado_enter=0.01, ado_mean_len=4.0, p_desert=0.0, het_rate=0.25)
        data = _simulate_observations(rng, state_mat, group, cfg)
        # Inject explicit valid extreme boundary conditions per CONTRACT.md:
        # 1) Full contiguous allelic desert across all cells (TOTAL == 0)
        data["A"][:, 120:145] = 0
        data["B"][:, 120:145] = 0
        # 2) Entire cell with zero allelic reads on first half
        data["A"][0, :96] = 0
        data["B"][0, :96] = 0
        # 3) Explicit zero-OBS bins (valid nonnegative integer fragment count)
        data["obs"][3, 25] = 0
        data["obs"][11, 160] = 0
        data["obs"][:, 170] = 0
        # 4) Pure A=N, B=0 and A=0, B=N extremes
        data["A"][8, 55] = 40
        data["B"][8, 55] = 0
        data["A"][8, 56] = 0
        data["B"][8, 56] = 40
        return data, state_mat

    raise ValueError(f"Unknown probe kind: {kind}")
