"""Independent hidden cohort and probe generators for paired-state cis-eQTL verification."""
from __future__ import annotations

import numpy as np
from scipy.special import ndtri

P_LOCAL = 6
M_SCORED = 2560

CLASS_NULL = 0
CLASS_SHARED = 1
CLASS_RESTRICTED = 2
CLASS_REVERSED = 3

REGIME_SPECS = [
    {
        "name": "strong_linkage",
        "donors": [96, 100, 102, 104],
        "rho_range": (0.76, 0.88),
        "anc_af_sd": 0.28,
        "prog_anc_sd": 0.30,
        "prog_depth_sd": 0.22,
        "prog_bio_sd": 0.32,
        "count_mode": "balanced",
        "qual_amp": 0.40,
        "qual_depth_slope": 0.45,
        "qual_donor_sd": 0.24,
        "sigma_donor_range": (0.34, 0.45),
        "sigma_state_range": (0.095, 0.145),
        "sigma_cell_range": (0.45, 0.65),
        "noisy_lib_frac": 0.11,
        "noisy_lib_mult": (1.8, 2.4),
        "entry_burst_prob": 0.013,
        "cell_burst_prob": 0.022,
        "shared_swap_frac": 0.16,
        "better_retain": 0.64,
        "worse_retain": 0.34,
    },
    {
        "name": "population_structure",
        "donors": [98, 100, 102, 104],
        "rho_range": (0.44, 0.68),
        "anc_af_sd": 0.70,
        "prog_anc_sd": 0.70,
        "prog_depth_sd": 0.25,
        "prog_bio_sd": 0.34,
        "count_mode": "balanced",
        "qual_amp": 0.40,
        "qual_depth_slope": 0.45,
        "qual_donor_sd": 0.24,
        "sigma_donor_range": (0.34, 0.45),
        "sigma_state_range": (0.095, 0.145),
        "sigma_cell_range": (0.45, 0.65),
        "noisy_lib_frac": 0.11,
        "noisy_lib_mult": (1.8, 2.4),
        "entry_burst_prob": 0.013,
        "cell_burst_prob": 0.022,
        "shared_swap_frac": 0.16,
        "better_retain": 0.62,
        "worse_retain": 0.32,
    },
    {
        "name": "asymmetric_recovery",
        "donors": [96, 98, 100, 104],
        "rho_range": (0.40, 0.64),
        "anc_af_sd": 0.28,
        "prog_anc_sd": 0.30,
        "prog_depth_sd": 0.64,
        "prog_bio_sd": 0.32,
        "count_mode": "asymmetric",
        "qual_amp": 0.42,
        "qual_depth_slope": 0.55,
        "qual_donor_sd": 0.24,
        "sigma_donor_range": (0.33, 0.44),
        "sigma_state_range": (0.095, 0.145),
        "sigma_cell_range": (0.43, 0.61),
        "noisy_lib_frac": 0.11,
        "noisy_lib_mult": (1.7, 2.3),
        "entry_burst_prob": 0.013,
        "cell_burst_prob": 0.022,
        "shared_swap_frac": 0.16,
        "better_retain": 0.60,
        "worse_retain": 0.30,
    },
    {
        "name": "shifting_quality",
        "donors": [96, 100, 102, 104],
        "rho_range": (0.40, 0.64),
        "anc_af_sd": 0.28,
        "prog_anc_sd": 0.30,
        "prog_depth_sd": 0.32,
        "prog_bio_sd": 0.32,
        "count_mode": "balanced",
        "qual_amp": 0.88,
        "qual_depth_slope": 0.88,
        "qual_donor_sd": 0.48,
        "sigma_donor_range": (0.34, 0.45),
        "sigma_state_range": (0.095, 0.145),
        "sigma_cell_range": (0.45, 0.65),
        "noisy_lib_frac": 0.12,
        "noisy_lib_mult": (1.8, 2.4),
        "entry_burst_prob": 0.018,
        "cell_burst_prob": 0.032,
        "shared_swap_frac": 0.16,
        "better_retain": 0.60,
        "worse_retain": 0.30,
    },
    {
        "name": "correlated_manifest",
        "donors": [96, 98, 102, 104],
        "rho_range": (0.42, 0.66),
        "anc_af_sd": 0.30,
        "prog_anc_sd": 0.32,
        "prog_depth_sd": 0.28,
        "prog_bio_sd": 0.34,
        "count_mode": "balanced",
        "qual_amp": 0.42,
        "qual_depth_slope": 0.45,
        "qual_donor_sd": 0.26,
        "sigma_donor_range": (0.34, 0.45),
        "sigma_state_range": (0.095, 0.145),
        "sigma_cell_range": (0.45, 0.65),
        "noisy_lib_frac": 0.12,
        "noisy_lib_mult": (1.8, 2.4),
        "entry_burst_prob": 0.016,
        "cell_burst_prob": 0.025,
        "shared_swap_frac": 0.40,
        "better_retain": 0.54,
        "worse_retain": 0.22,
    },
    {
        "name": "variable_precision",
        "donors": [98, 100, 102, 104],
        "rho_range": (0.40, 0.64),
        "anc_af_sd": 0.28,
        "prog_anc_sd": 0.30,
        "prog_depth_sd": 0.28,
        "prog_bio_sd": 0.32,
        "count_mode": "balanced",
        "qual_amp": 0.42,
        "qual_depth_slope": 0.45,
        "qual_donor_sd": 0.26,
        "sigma_donor_range": (0.34, 0.45),
        "sigma_state_range": (0.105, 0.155),
        "sigma_cell_range": (0.44, 0.63),
        "noisy_lib_frac": 0.24,
        "noisy_lib_mult": (2.0, 2.6),
        "entry_burst_prob": 0.016,
        "cell_burst_prob": 0.028,
        "shared_swap_frac": 0.20,
        "better_retain": 0.58,
        "worse_retain": 0.28,
    },
]


def _derangement(rng: np.random.Generator, indices: np.ndarray) -> np.ndarray:
    """Return a derangement (no fixed points) of `indices` (len >= 2)."""
    k = len(indices)
    if k < 2:
        return indices.copy()
    perm = rng.permutation(indices)
    for i in range(k):
        if perm[i] == indices[i]:
            j = (i + 1) % k
            perm[i], perm[j] = perm[j], perm[i]
    if np.any(perm == indices):
        perm = np.roll(indices, 1)
    return perm


def _make_permutations(
    rng: np.random.Generator,
    d: int,
    shared_swap_frac: float,
    better_retain: float,
    worse_retain: float,
    heavy_state: int,
) -> np.ndarray:
    """Build (2, D) sample-sheet permutations where perm[s, r] = true donor d."""
    perm = np.vstack([np.arange(d, dtype=np.int64), np.arange(d, dtype=np.int64)])
    if shared_swap_frac <= 0 and better_retain >= 1.0 and worse_retain >= 1.0:
        return perm

    better_state = 1 - heavy_state
    order = rng.permutation(d)

    n_shared = int(round(shared_swap_frac * d))
    n_better_wrong = max(n_shared, int(round((1.0 - better_retain) * d)))
    n_worse_wrong = max(n_shared, int(round((1.0 - worse_retain) * d)))
    n_better_wrong = min(n_better_wrong, d)
    n_worse_wrong = min(n_worse_wrong, d)

    shared_idx = order[:n_shared]
    if len(shared_idx) >= 2:
        shared_map = _derangement(rng, shared_idx)
        perm[0, shared_idx] = shared_map
        perm[1, shared_idx] = shared_map

    n_extra_b = n_better_wrong - n_shared
    if n_extra_b >= 2:
        extra_b = order[n_shared : n_shared + n_extra_b]
        perm[better_state, extra_b] = _derangement(rng, extra_b)

    remaining = order[n_shared:]
    n_extra_w = min(len(remaining), n_worse_wrong - n_shared)
    if n_extra_w >= 2:
        extra_w = rng.choice(remaining, size=n_extra_w, replace=False)
        perm[heavy_state, extra_w] = _derangement(rng, extra_w)

    for s in (0, 1):
        assert np.array_equal(np.sort(perm[s]), np.arange(d)), "Invalid permutation"
    return perm


def _generate_dosages(
    rng: np.random.Generator,
    m: int,
    d: int,
    ancestry: np.ndarray,
    rho_range: tuple[float, float],
    anc_af_sd: float,
) -> np.ndarray:
    """Generate (M, 6, D) int8 dosages with within-panel LD and cross-panel population structure."""
    p = P_LOCAL
    k_anc = ancestry.shape[1]
    dosage = np.empty((m, p, d), dtype=np.int8)

    chunk = 256
    idx = np.arange(p)
    dist = np.abs(idx[:, None] - idx[None, :])

    for start in range(0, m, chunk):
        end = min(m, start + chunk)
        bs = end - start

        base_p = rng.uniform(0.18, 0.82, size=(bs, p))
        base_logit = np.log(base_p / (1.0 - base_p))
        anc_load = rng.normal(0.0, anc_af_sd, size=(bs, p, k_anc))
        logits = base_logit[:, :, None] + np.einsum("bpk,dk->bpd", anc_load, ancestry)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -3.5, 3.5)))
        probs = np.clip(probs, 0.06, 0.94)
        thresh = ndtri(probs)

        rhos = rng.uniform(rho_range[0], rho_range[1], size=bs)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(bs, p))

        corr = rhos[:, None, None] ** dist[None, :, :]
        corr = corr * (signs[:, :, None] * signs[:, None, :])
        corr[:, idx, idx] = 1.0 + 1e-6
        chol = np.linalg.cholesky(corr)

        z1 = np.einsum("bpq,bqd->bpd", chol, rng.standard_normal((bs, p, d)))
        z2 = np.einsum("bpq,bqd->bpd", chol, rng.standard_normal((bs, p, d)))
        g = (z1 < thresh).astype(np.int8) + (z2 < thresh).astype(np.int8)
        dosage[start:end] = g

    return dosage


def _generate_effects(
    rng: np.random.Generator,
    m: int,
    dosage: np.ndarray,
    active_probs: tuple[float, float, float] = (0.50, 0.38, 0.12),
) -> tuple[np.ndarray, np.ndarray]:
    """Generate true paired-state cis effects (M, 2, 6) and pair_class (M, 6)."""
    p = P_LOCAL
    beta_true = np.zeros((m, 2, p), dtype=np.float64)
    pair_class = np.full((m, p), CLASS_NULL, dtype=np.int8)

    var_g = dosage.var(axis=2)
    n_active_arr = rng.choice(np.array([0, 1, 2]), size=m, p=active_probs)

    for i in range(m):
        k_act = int(n_active_arr[i])
        if k_act == 0:
            continue
        valid = np.flatnonzero(var_g[i] > 0.06)
        if len(valid) == 0:
            continue
        k_act = min(k_act, len(valid))
        chosen = rng.choice(valid, size=k_act, replace=False)
        for j in chosen:
            mag = float(rng.uniform(0.20, 0.60))
            sgn = -1.0 if rng.random() < 0.5 else 1.0
            eff = sgn * mag
            u = rng.random()
            if u < 0.42:
                beta_true[i, 0, j] = eff
                beta_true[i, 1, j] = eff
                pair_class[i, j] = CLASS_SHARED
            elif u < 0.63:
                beta_true[i, 0, j] = eff
                beta_true[i, 1, j] = 0.0
                pair_class[i, j] = CLASS_RESTRICTED
            elif u < 0.84:
                beta_true[i, 0, j] = 0.0
                beta_true[i, 1, j] = eff
                pair_class[i, j] = CLASS_RESTRICTED
            else:
                beta_true[i, 0, j] = eff
                beta_true[i, 1, j] = -eff
                pair_class[i, j] = CLASS_REVERSED

    return beta_true, pair_class


def _generate_counts(
    rng: np.random.Generator,
    d: int,
    mode: str,
    low_state: int,
) -> np.ndarray:
    """Generate (2, D) int64 true cell counts in [2, 32]."""
    donor_factor = rng.normal(0.0, 0.28, size=d)
    counts = np.empty((2, d), dtype=np.int64)
    if mode == "asymmetric":
        high_state = 1 - low_state
        c_low = np.exp(np.log(4.5) + 0.35 * donor_factor + rng.normal(0.0, 0.35, size=d))
        c_high = np.exp(np.log(19.0) + 0.40 * donor_factor + rng.normal(0.0, 0.34, size=d))
        counts[low_state] = np.clip(np.rint(c_low).astype(np.int64), 2, 9)
        counts[high_state] = np.clip(np.rint(c_high).astype(np.int64), 9, 32)
    else:
        for s in (0, 1):
            c_s = np.exp(np.log(12.0) + 0.40 * donor_factor + rng.normal(0.0, 0.38, size=d))
            counts[s] = np.clip(np.rint(c_s).astype(np.int64), 2, 32)
    return counts


def generate_cohort(spec: dict, cohort_idx: int, seed: int, m: int = M_SCORED) -> dict:
    """Generate one complete synthetic cohort strictly following CONTRACT.md."""
    rng = np.random.default_rng(seed)
    d = int(spec["donors"][cohort_idx])
    h = 2 * d
    heavy_state = cohort_idx % 2

    # 1. Ancestry structure (D, 4)
    k_anc = 4
    if spec["name"] == "population_structure":
        centers = rng.normal(0.0, 1.30, size=(3, k_anc))
        weights = rng.dirichlet(np.array([0.65, 0.65, 0.65]), size=d)
        ancestry = weights @ centers + rng.normal(0.0, 0.45, size=(d, k_anc))
    else:
        ancestry = rng.normal(0.0, 1.0, size=(d, k_anc))
    ancestry = (ancestry - ancestry.mean(axis=0)) / (ancestry.std(axis=0) + 1e-8)

    # 2. Genotypes & true cis effects
    dosage = _generate_dosages(
        rng, m, d, ancestry, spec["rho_range"], spec["anc_af_sd"]
    )
    beta_true, pair_class = _generate_effects(rng, m, dosage)

    # 3. True cell counts & sample-sheet permutations
    counts_true = _generate_counts(rng, d, spec["count_mode"], low_state=heavy_state)
    perm = _make_permutations(
        rng,
        d,
        spec["shared_swap_frac"],
        spec["better_retain"],
        spec["worse_retain"],
        heavy_state=heavy_state,
    )

    # 4. Broad expression programs in true genotype order (H, 10)
    log_cnt = np.log(counts_true.astype(np.float64))
    log_cnt_z = (log_cnt - log_cnt.mean(axis=1, keepdims=True)) / (
        log_cnt.std(axis=1, keepdims=True) + 1e-8
    )

    anc_shared = np.vstack([ancestry, ancestry])          # (H, 4)
    anc_diff = np.vstack([ancestry[:, :2], -ancestry[:, :2]])  # (H, 2)
    depth_prog = np.zeros((h, 2), dtype=np.float64)
    depth_prog[:d, 0] = log_cnt_z[0]
    depth_prog[d:, 0] = log_cnt_z[1]
    depth_prog[:d, 1] = log_cnt_z[0]
    depth_prog[d:, 1] = -log_cnt_z[1]

    bio_donor = rng.normal(0.0, 1.0, size=(d, 2))
    bio_shared = np.vstack([bio_donor, bio_donor])        # (H, 2)
    bio_state = rng.normal(0.0, 1.0, size=(h, 2))         # (H, 2)

    prog_mats = [anc_shared, anc_diff, depth_prog, bio_shared, bio_state]
    prog_sds = [
        spec["prog_anc_sd"],
        spec["prog_anc_sd"] * 0.50,
        spec["prog_depth_sd"],
        spec["prog_bio_sd"],
        spec["prog_bio_sd"] * 0.50,
    ]
    factors = np.hstack(prog_mats)  # (H, 12)
    factors = (factors - factors.mean(axis=0)) / (factors.std(axis=0) + 1e-8)
    col_scales = np.concatenate(
        [np.full(mat.shape[1], sd) for mat, sd in zip(prog_mats, prog_sds)]
    )

    # 5. Cell-level layout in INPUT slot order (perm[s, r] = true donor d)
    counts_input = np.empty(h, dtype=np.int64)
    for s in (0, 1):
        counts_input[s * d : (s + 1) * d] = counts_true[s, perm[s]]
    n_cells = int(counts_input.sum())

    cell_true_group = np.empty(n_cells, dtype=np.int64)
    cell_state = np.empty(n_cells, dtype=np.int8)
    quality = np.empty(n_cells, dtype=np.float64)

    q_donor_shift = rng.normal(0.0, spec["qual_donor_sd"], size=(2, d))
    q_state_shift = np.array([-0.25, 0.25]) if spec["name"] == "shifting_quality" else np.array([-0.10, 0.10])

    lib_noise_mult = np.ones((2, d), dtype=np.float64)
    n_noisy = int(round(spec["noisy_lib_frac"] * h))
    noisy_flat = rng.choice(h, size=n_noisy, replace=False)
    for idx_h in noisy_flat:
        s_n, d_n = divmod(int(idx_h), d)
        lib_noise_mult[s_n, d_n] = float(rng.uniform(*spec["noisy_lib_mult"]))

    cell_lib_mult = np.empty(n_cells, dtype=np.float64)
    pos = 0
    for s in (0, 1):
        for r in range(d):
            d_true = int(perm[s, r])
            cnt = int(counts_true[s, d_true])
            sl = slice(pos, pos + cnt)
            cell_true_group[sl] = s * d + d_true
            cell_state[sl] = s
            q_mean = (
                spec["qual_depth_slope"] * log_cnt_z[s, d_true]
                + q_donor_shift[s, d_true]
                + q_state_shift[s]
            )
            quality[sl] = np.clip(rng.normal(q_mean, 0.78, size=cnt), -3.5, 3.5)
            cell_lib_mult[sl] = lib_noise_mult[s, d_true]
            pos += cnt

    q_basis = np.vstack(
        [
            quality,
            0.45 * (quality**2 - 1.0),
            np.tanh(0.85 * quality),
            0.70 * np.sin(0.95 * quality),
        ]
    )

    burst_cells = rng.random(n_cells) < spec["cell_burst_prob"]
    pos = 0
    for h_slot in range(h):
        cnt = int(counts_input[h_slot])
        if cnt <= 2 and burst_cells[pos : pos + cnt].all():
            burst_cells[pos + int(rng.integers(0, cnt))] = False
        pos += cnt
    cell_burst_sign = rng.choice(np.array([-1.0, 1.0]), size=n_cells)
    cell_burst_mag = rng.uniform(3.5, 7.5, size=n_cells)

    # 6. Build latent_mean (M, H) and y (M, N) in chunks
    latent_mean = np.empty((m, h), dtype=np.float64)
    y = np.empty((m, n_cells), dtype=np.float32)

    s0_mask = cell_state == 0
    s1_mask = ~s0_mask
    q_b0 = q_basis[:, s0_mask]
    q_b1 = q_basis[:, s1_mask]

    chunk = 256
    for start in range(0, m, chunk):
        end = min(m, start + chunk)
        bs = end - start

        base = rng.normal(0.8, 1.3, size=(bs, 1))
        state_shift = rng.normal(0.0, 0.55, size=(bs, 1))
        mu0 = base - 0.5 * state_shift
        mu1 = base + 0.5 * state_shift

        g_chunk = dosage[start:end].astype(np.float64)
        cis0 = np.einsum("bp,bpd->bd", beta_true[start:end, 0, :], g_chunk)
        cis1 = np.einsum("bp,bpd->bd", beta_true[start:end, 1, :], g_chunk)

        sig_d = rng.uniform(*spec["sigma_donor_range"], size=(bs, 1))
        sig_s = rng.uniform(*spec["sigma_state_range"], size=(bs, 1))
        u_donor = rng.normal(0.0, 1.0, size=(bs, d)) * sig_d
        v_s0 = rng.normal(0.0, 1.0, size=(bs, d)) * sig_s
        v_s1 = rng.normal(0.0, 1.0, size=(bs, d)) * sig_s

        loadings = rng.normal(0.0, 1.0, size=(bs, factors.shape[1])) * col_scales[None, :]
        load_mask = rng.random((bs, factors.shape[1])) < 0.72
        prog_contrib = (loadings * load_mask) @ factors.T

        lm = np.empty((bs, h), dtype=np.float64)
        lm[:, :d] = mu0 + cis0 + u_donor + v_s0 + prog_contrib[:, :d]
        lm[:, d:] = mu1 + cis1 + u_donor + v_s1 + prog_contrib[:, d:]
        latent_mean[start:end] = lm

        y_chunk = lm[:, cell_true_group]

        qa = spec["qual_amp"]
        coef0 = rng.normal(0.0, qa * np.array([0.65, 0.45, 0.50, 0.35]), size=(bs, 4))
        coef1 = coef0 * 0.55 + rng.normal(
            0.0, qa * np.array([0.55, 0.40, 0.45, 0.35]), size=(bs, 4)
        )
        y_chunk[:, s0_mask] += coef0 @ q_b0
        y_chunk[:, s1_mask] += coef1 @ q_b1

        sig_c = rng.uniform(*spec["sigma_cell_range"], size=(bs, 1))
        noise = rng.standard_normal((bs, n_cells)) * (sig_c * cell_lib_mult[None, :])
        y_chunk += noise

        if spec["entry_burst_prob"] > 0:
            eb_mask = rng.random((bs, n_cells)) < spec["entry_burst_prob"]
            n_eb = int(eb_mask.sum())
            if n_eb > 0:
                eb_vals = rng.choice(np.array([-1.0, 1.0]), size=n_eb) * rng.uniform(
                    3.2, 6.5, size=n_eb
                )
                y_chunk[eb_mask] += eb_vals

        if burst_cells.any():
            bc_idx = np.flatnonzero(burst_cells)
            gene_hit = rng.random((bs, len(bc_idx))) < 0.65
            burst_mat = (
                cell_burst_sign[bc_idx][None, :]
                * cell_burst_mag[bc_idx][None, :]
                * rng.uniform(0.6, 1.4, size=(bs, len(bc_idx)))
            )
            y_chunk[:, bc_idx] += burst_mat * gene_hit

        y[start:end] = y_chunk.astype(np.float32)

    return {
        "name": f"{spec['name']}_c{cohort_idx}",
        "regime": spec["name"],
        "cohort_idx": cohort_idx,
        "y": y,
        "dosage": dosage,
        "counts": counts_input,
        "quality": quality,
        "latent_mean": latent_mean,
        "beta_true": beta_true,
        "pair_class": pair_class,
        "perm": perm,
    }


def generate_probe_small(seed: int = 91001) -> dict:
    rng = np.random.default_rng(seed)
    m, d = 36, 32
    h = 2 * d
    counts = rng.integers(2, 9, size=h, dtype=np.int64)
    n = int(counts.sum())
    dosage = rng.binomial(2, 0.35, size=(m, P_LOCAL, d)).astype(np.int8)
    quality = rng.normal(0.0, 1.0, size=n)
    y = rng.normal(-14.0, 1.5, size=(m, n)).astype(np.float32)
    return dict(y=y, dosage=dosage, counts=counts, quality=quality)


def generate_probe_upper(seed: int = 91002) -> dict:
    rng = np.random.default_rng(seed)
    m, d = 96, 128
    h = 2 * d
    counts = rng.integers(2, 33, size=h, dtype=np.int64)
    counts[0] = 2
    counts[1] = 32
    counts[d] = 32
    counts[d + 1] = 2
    n = int(counts.sum())
    dosage = rng.binomial(2, 0.45, size=(m, P_LOCAL, d)).astype(np.int8)
    quality = rng.normal(0.0, 1.2, size=n)
    y = rng.normal(1.5, 1.2, size=(m, n)).astype(np.float32)
    return dict(y=y, dosage=dosage, counts=counts, quality=quality)


def generate_probe_degenerate(seed: int = 91003) -> dict:
    rng = np.random.default_rng(seed)
    m, d = 72, 64
    h = 2 * d
    counts = rng.integers(2, 16, size=h, dtype=np.int64)
    n = int(counts.sum())
    dosage = rng.binomial(2, 0.5, size=(m, P_LOCAL, d)).astype(np.int8)

    dosage[0:4, 0, :] = 0
    dosage[4:8, 1, :] = 1
    dosage[8:12, 2, :] = 2
    dosage[12:16, :, :] = 0
    dosage[16:24, 1, :] = dosage[16:24, 0, :]
    dosage[24:32, 3, :] = (2 - dosage[24:32, 2, :]).astype(np.int8)
    dosage[32:40, 4, :] = dosage[32:40, 0, :]
    dosage[32:40, 5, :] = dosage[32:40, 0, :]
    dosage[40:48, 0, :] = 0
    dosage[40:48, 0, 7] = 1
    dosage[48:56, 1, :] = 2
    dosage[48:56, 1, 13] = 1

    quality = rng.normal(0.0, 1.0, size=n)
    y = rng.normal(-20.0, 1.8, size=(m, n)).astype(np.float32)
    return dict(y=y, dosage=dosage, counts=counts, quality=quality)


def generate_probe_invariance(seed: int = 91004) -> dict:
    spec = {
        "name": "probe_invariance",
        "donors": [64],
        "rho_range": (0.35, 0.55),
        "anc_af_sd": 0.25,
        "prog_anc_sd": 0.28,
        "prog_depth_sd": 0.22,
        "prog_bio_sd": 0.28,
        "count_mode": "balanced",
        "qual_amp": 0.38,
        "qual_depth_slope": 0.40,
        "qual_donor_sd": 0.20,
        "sigma_donor_range": (0.32, 0.42),
        "sigma_state_range": (0.10, 0.14),
        "sigma_cell_range": (0.50, 0.68),
        "noisy_lib_frac": 0.12,
        "noisy_lib_mult": (1.9, 2.4),
        "entry_burst_prob": 0.015,
        "cell_burst_prob": 0.020,
        "shared_swap_frac": 0.0,
        "better_retain": 1.0,
        "worse_retain": 1.0,
    }
    return generate_cohort(spec, cohort_idx=0, seed=seed, m=96)


def generate_stage2_isolation_stats(seed: int = 91005) -> dict:
    rng = np.random.default_rng(seed)
    m, p, d = 128, P_LOCAL, 80
    h = 2 * d

    k_cov = np.zeros((h, h), dtype=np.float64)
    for i in range(d):
        k_cov[i, i] = 0.35
        k_cov[d + i, d + i] = 0.35
        k_cov[i, d + i] = 0.28
        k_cov[d + i, i] = 0.28
    counts = rng.integers(6, 18, size=h, dtype=np.int64)
    cov = k_cov + np.diag(1.0 / counts.astype(np.float64))
    w = np.linalg.inv(cov)

    nuis = np.column_stack([np.repeat(np.eye(2), d, axis=0), rng.normal(size=(h, 6))])
    b, s, _ = np.linalg.svd(nuis, full_matrices=False)
    b = b[:, s > s[0] * 1e-9]
    wb = w @ b
    w = w - wb @ np.linalg.solve(b.T @ wb, wb.T)
    w = 0.5 * (w + w.T)
    df = np.array(h - b.shape[1], dtype=np.int64)

    dosage = rng.binomial(2, 0.4, size=(m, p, d)).astype(np.int8)
    dosage[m - 16 : m - 8, 1, :] = dosage[m - 16 : m - 8, 0, :]
    dosage[m - 8 :, 2, :] = 0

    beta_true = np.zeros((m, 2, p), dtype=np.float64)
    for i in range(96):
        j = i % p
        if i % 4 == 0:
            beta_true[i, 0, j] = 0.45
            beta_true[i, 1, j] = 0.45
        elif i % 4 == 1:
            beta_true[i, 0, j] = -0.45
            beta_true[i, 1, j] = 0.0
        elif i % 4 == 2:
            beta_true[i, 0, j] = 0.0
            beta_true[i, 1, j] = 0.45
        else:
            beta_true[i, 0, j] = 0.45
            beta_true[i, 1, j] = -0.45

    chol = np.linalg.cholesky(cov)
    x = np.zeros((m, 2 * p, h), dtype=np.float64)
    x[:, :p, :d] = dosage
    x[:, p:, d:] = dosage
    z = np.einsum("msp,mpd->msd", beta_true, dosage.astype(np.float64)).reshape(m, h)
    z += rng.standard_normal((m, h)) @ chol.T

    xw = (x.reshape(-1, h) @ w).reshape(x.shape)
    gram = xw @ x.transpose(0, 2, 1)
    cross = (xw @ z[..., None])[..., 0]
    energy = ((z @ w) * z).sum(axis=1)

    return dict(
        gram=gram,
        cross=cross,
        energy=energy,
        df=df,
        beta_true=beta_true,
    )
