"""Hidden synthetic clinical population & edge-case cohort generators."""
import numpy as np
import torch
from reference import DIMS

MASTER_SEED = 20260731
NUM_POPULATIONS = 12
COHORTS_PER_POP = 16
GRADED_P = 256

POPULATION_SPECS = [
    ("pop_00_balanced_multicenter", "case_mix_multicenter"),
    ("pop_01_eight_center_shift", "case_mix_multicenter"),
    ("pop_02_heavy_censoring_ties", "followup_survival_extremes"),
    ("pop_03_sparse_late_high_hazard", "followup_survival_extremes"),
    ("pop_04_fragmented_cross_mask", "testing_access_topology"),
    ("pop_05_scarce_recorded_zeros", "testing_access_topology"),
    ("pop_06_heavy_tail_acquisition", "acquisition_cross_modal"),
    ("pop_07_modality_discordance", "acquisition_cross_modal"),
    ("pop_08_metastatic_miscalibrated", "pathology_calibration_shift"),
    ("pop_09_responder_bimodal_pdl1", "pathology_calibration_shift"),
    ("pop_10_high_leverage_outliers", "leverage_rank_coupled"),
    ("pop_11_rank_deficient_coupled", "leverage_rank_coupled"),
]


def _make_fresh_model(model_cls, seed, pop_id=0, hazard_bias_shift=0.0):
    torch.manual_seed(int(seed))
    model = model_cls(
        n_feats=list(DIMS),
        n_out=4,
        z_dim=12,
        hidden_dim=24,
        temperature=0.7,
    ).double().eval()

    with torch.no_grad():
        if pop_id == 8:
            model.head[-1].bias.copy_(torch.tensor([0.75, 0.45, -0.25, 0.30], dtype=torch.float64))
        elif pop_id == 9:
            model.head[-1].bias.copy_(torch.tensor([-0.30, 0.85, 0.40, -0.35], dtype=torch.float64))
        elif pop_id == 3:
            model.head[-1].weight[3].mul_(2.0)
        elif pop_id == 7:
            for p in model.attention.parameters():
                p.mul_(1.8)
        elif pop_id == 1:
            model.head[-1].bias.copy_(torch.tensor([0.15, -0.10, -0.30, 0.10], dtype=torch.float64))
        if hazard_bias_shift != 0.0:
            model.head[-1].bias[3] += float(hazard_bias_shift)
    return model


def _enforce_even_mask_counts(mask, rng):
    codes = (
        mask[:, 1].astype(np.int64)
        + 2 * mask[:, 2].astype(np.int64)
        + 4 * mask[:, 3].astype(np.int64)
    )
    odd_codes = [c for c in range(8) if int(np.sum(codes == c)) % 2 == 1]
    assert len(odd_codes) % 2 == 0
    for i in range(0, len(odd_codes), 2):
        c_from = odd_codes[i]
        c_to = odd_codes[i + 1]
        cand = np.where(codes == c_from)[0]
        idx = int(cand[int(rng.integers(0, len(cand)))])
        codes[idx] = c_to
        mask[idx, 1] = bool(c_to & 1)
        mask[idx, 2] = bool(c_to & 2)
        mask[idx, 3] = bool(c_to & 4)
    return mask, codes


def _finalize_cohort(rng, model, x0, x1, x2, x3, mask, months, death, dcr, P):
    N = 2 * P
    # Ensure missing rows are strictly zero
    x1 = x1.copy(); x2 = x2.copy(); x3 = x3.copy()
    x1[~mask[:, 1]] = 0.0
    x2[~mask[:, 2]] = 0.0
    x3[~mask[:, 3]] = 0.0
    months = np.maximum(months, 0.05)

    # Shuffle patient ordering, pair ordering, and left/right orientation
    perm = rng.permutation(N)
    inv_perm = np.empty(N, dtype=np.int64)
    inv_perm[perm] = np.arange(N)

    x0 = x0[perm]; x1 = x1[perm]; x2 = x2[perm]; x3 = x3[perm]
    mask = mask[perm]; months = months[perm]; death = death[perm]; dcr = dcr[perm]

    pairs = np.empty((P, 2), dtype=np.int64)
    for k in range(P):
        a = inv_perm[2 * k]
        b = inv_perm[2 * k + 1]
        if rng.random() < 0.5:
            pairs[k] = [a, b]
        else:
            pairs[k] = [b, a]
    pairs = pairs[rng.permutation(P)]

    # Self-verify all CONTRACT.md invariants
    assert mask.shape == (N, 4) and mask.dtype == np.bool_ and bool(np.all(mask[:, 0]))
    codes = mask[:, 1].astype(int) + 2 * mask[:, 2].astype(int) + 4 * mask[:, 3].astype(int)
    for c in range(8):
        assert int(np.sum(codes == c)) % 2 == 0
    assert bool(np.all(x0[pairs[:, 0], 0] == x0[pairs[:, 1], 0]))
    assert bool(np.all(dcr[pairs[:, 0]] == dcr[pairs[:, 1]]))
    assert bool(np.all(months > 0.0))

    x_t = [torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float64)) for arr in (x0, x1, x2, x3)]
    return (
        model,
        x_t,
        torch.from_numpy(np.ascontiguousarray(mask, dtype=np.bool_)),
        torch.from_numpy(np.ascontiguousarray(months, dtype=np.float64)),
        torch.from_numpy(np.ascontiguousarray(death, dtype=np.float64)),
        torch.from_numpy(np.ascontiguousarray(dcr, dtype=np.float64)),
        torch.from_numpy(np.ascontiguousarray(pairs, dtype=np.int64)),
    )


def generate_population_cohort(model_cls, pop_id, cohort_id, P=GRADED_P):
    """Deterministic hidden cohort generator for (pop_id, cohort_id)."""
    seed = MASTER_SEED + pop_id * 10007 + cohort_id * 131
    rng = np.random.default_rng(seed)
    model_seed = int(rng.integers(1, 2**31 - 1))
    model = _make_fresh_model(model_cls, model_seed, pop_id=pop_id)

    N = 2 * P
    n_centers = 8 if pop_id == 1 else 4
    centers_pair = rng.integers(0, n_centers, size=P)
    sex_pair = rng.integers(0, 2, size=P)
    if pop_id == 8:
        dcr_prob = 0.25
    elif pop_id == 9:
        dcr_prob = 0.75
    else:
        dcr_prob = 0.52
    dcr_pair = (rng.random(P) < dcr_prob).astype(np.float64)

    centers = np.repeat(centers_pair, 2)
    sex = np.repeat(sex_pair, 2)
    dcr = np.repeat(dcr_pair, 2)

    mask = np.ones((N, 4), dtype=np.bool_)
    if pop_id == 11:
        # Rank-deficient B: only 5 active mask patterns out of 8
        allowed = np.array([0, 1, 3, 5, 7], dtype=np.int64)
        codes_init = rng.choice(allowed, size=N)
        for m in range(3):
            mask[:, m + 1] = ((codes_init >> m) & 1).astype(np.bool_)
    else:
        if pop_id == 5:
            p_m = np.array([0.28, 0.24, 0.45])
        elif pop_id == 4:
            p_m = np.array([0.52, 0.50, 0.48])
        else:
            p_m = np.array([0.65, 0.55, 0.70])
        for m in range(3):
            mask[:, m + 1] = rng.random(N) < p_m[m]

    mask, codes = _enforce_even_mask_counts(mask, rng)

    # For pop_id == 4, elevate cross-mask pairs within matching strata (~75-80% cross-mask)
    if pop_id == 4:
        for k in range(P):
            if codes[2 * k] == codes[2 * k + 1] and rng.random() < 0.45:
                same_stratum = np.where(
                    (centers_pair == centers_pair[k])
                    & (sex_pair == sex_pair[k])
                    & (dcr_pair == dcr_pair[k])
                )[0]
                for k2 in same_stratum:
                    if codes[2 * k2] != codes[2 * k]:
                        mask[2 * k + 1], mask[2 * k2] = mask[2 * k2].copy(), mask[2 * k + 1].copy()
                        codes[2 * k + 1], codes[2 * k2] = codes[2 * k2], codes[2 * k + 1]
                        break

    # Clinical baseline features x[0] (N, 11)
    x0 = np.zeros((N, 11), dtype=np.float64)
    x0[:, 0] = sex
    if pop_id == 8:
        x0[:, 1] = rng.choice([0.0, 1.0, 2.0, 3.0], size=N, p=[0.10, 0.30, 0.35, 0.25])
    else:
        x0[:, 1] = rng.choice([0.0, 1.0, 2.0, 3.0], size=N, p=[0.35, 0.45, 0.15, 0.05])

    center_shift = rng.normal(0.0, 0.85 if pop_id == 1 else 0.20, size=(n_centers, 2))
    x0[:, 2] = rng.normal(0.0, 1.0, size=N) + center_shift[centers, 0] + (0.6 if pop_id == 8 else 0.0)
    x0[:, 3] = rng.normal(0.0, 1.0, size=N) + center_shift[centers, 1] + (0.5 if pop_id == 8 else 0.0)
    if pop_id == 9:
        smoke = rng.choice([0, 1, 2], size=N, p=[0.20, 0.35, 0.45])
    else:
        smoke = rng.choice([0, 1, 2], size=N, p=[0.30, 0.50, 0.20])
    x0[np.arange(N), 4 + smoke] = 1.0
    x0[:, 7] = rng.choice([0.0, 1.0, 2.0], size=N, p=[0.20, 0.30, 0.50] if pop_id == 9 else [0.35, 0.35, 0.30])
    met_p = [0.35, 0.35, 0.45] if pop_id == 8 else [0.15, 0.18, 0.25]
    for j in range(3):
        x0[:, 8 + j] = (rng.random(N) < met_p[j]).astype(np.float64)

    # Shared biological latent manifold coupled with clinical covariates
    lat = rng.normal(0.0, 1.0, size=(N, 5))
    lat[:, 0] += 0.50 * x0[:, 2] + 0.40 * x0[:, 1]
    lat[:, 1] += 0.45 * x0[:, 3] + 0.50 * (x0[:, 8] + x0[:, 9])
    lat[:, 2] += 0.45 * x0[:, 7] - 0.55 * dcr
    if pop_id == 10:
        # ~8% extreme-leverage clinical/imaging outliers
        out_idx = rng.choice(N, size=max(4, N // 12), replace=False)
        lat[out_idx] *= 2.8
        x0[out_idx, 2] += rng.choice([-2.2, 2.2], size=len(out_idx))
        x0[out_idx, 3] += rng.choice([-1.8, 1.8], size=len(out_idx))

    W1 = rng.normal(0.0, 0.72, size=(5, 128))
    W2 = rng.normal(0.0, 0.62, size=(5, 768))
    if pop_id == 6:
        # Heavy-tailed scanner/stain acquisition artifacts on correlated manifold
        x1 = lat @ W1 + rng.standard_t(df=4.5, size=(N, 128)) * 0.30
        x2 = lat @ W2 + rng.standard_t(df=4.5, size=(N, 768)) * 0.26
    elif pop_id == 7:
        # Cross-modal discordance (inverted/rotated biological projection + modality noise)
        lat_alt = np.column_stack([-lat[:, 0], lat[:, 2], -lat[:, 1], rng.normal(0.0, 0.75, size=(N, 2))])
        x1 = lat_alt @ W1 + rng.normal(0.0, 0.36, size=(N, 128))
        x2 = lat @ W2 + rng.normal(0.0, 0.36, size=(N, 768))
    elif pop_id == 1:
        c_ct = rng.normal(0.0, 0.45, size=(n_centers, 128))
        c_sl = rng.normal(0.0, 0.40, size=(n_centers, 768))
        x1 = lat @ W1 + c_ct[centers] + rng.normal(0.0, 0.28, size=(N, 128))
        x2 = lat @ W2 + c_sl[centers] + rng.normal(0.0, 0.28, size=(N, 768))
    else:
        x1 = lat @ W1 + rng.normal(0.0, 0.28, size=(N, 128))
        x2 = lat @ W2 + rng.normal(0.0, 0.28, size=(N, 768))

    if pop_id == 9:
        # Bimodal driver vs KRAS/TP53
        driver_sub = smoke == 2
        x3 = np.zeros((N, 4), dtype=np.float64)
        x3[:, 0] = (rng.random(N) < np.where(driver_sub, 0.55, 0.05)).astype(np.float64)
        x3[:, 1] = (rng.random(N) < np.where(driver_sub, 0.08, 0.42)).astype(np.float64)
        x3[:, 2] = (rng.random(N) < np.where(driver_sub, 0.25, 0.58)).astype(np.float64)
        x3[:, 3] = (rng.random(N) < np.where(driver_sub, 0.05, 0.22)).astype(np.float64)
    else:
        # Biologically coupled alteration probabilities (driver, KRAS, TP53, STK11)
        g_log = np.column_stack([
            -1.4 - 0.7 * lat[:, 0] + 0.8 * (smoke == 2),
            -0.8 + 0.6 * lat[:, 0] - 0.7 * (smoke == 2),
            -0.1 + 0.6 * lat[:, 1] + 0.4 * x0[:, 1],
            -1.6 + 0.6 * lat[:, 1] - 0.5 * dcr,
        ])
        g_prob = 1.0 / (1.0 + np.exp(-np.clip(g_log, -6.0, 6.0)))
        x3 = (rng.random((N, 4)) < g_prob).astype(np.float64)

    if pop_id == 5:
        # Deliberate recorded all-zero vectors with mask == True
        x3[rng.random(N) < 0.35] = 0.0
        zero_ct = mask[:, 1] & (rng.random(N) < 0.08)
        x1[zero_ct] = 0.0

    # Synthetic follow-up times & censoring
    lin_risk = 0.35 * x0[:, 1] + 0.25 * x0[:, 2] - 0.80 * dcr + 0.40 * x0[:, 8] + 0.30 * lat[:, 0]
    base_scale = 8.5 if pop_id == 8 else (22.0 if pop_id == 9 else 14.0)
    event_t = rng.exponential(scale=base_scale * np.exp(-0.4 * lin_risk)) + 0.15

    if pop_id == 2:
        # Heavy early censoring + discretized ties + exact landmark boundaries
        cens_t = rng.choice(
            [2.0, 4.0, 6.0, 9.0, 12.0, 18.0, 24.0, 30.0],
            size=N,
            p=[0.12, 0.15, 0.13, 0.12, 0.12, 0.12, 0.12, 0.12],
        )
        event_t = np.maximum(np.round(event_t * 2.0) / 2.0, 0.5)
        event_t[0] = 6.0; cens_t[0] = 30.0
        event_t[1] = 24.0; cens_t[1] = 30.0
        event_t[2] = 12.0; cens_t[2] = 30.0
        event_t[3] = 30.0; cens_t[3] = 6.0
        event_t[4] = 30.0; cens_t[4] = 24.0
    elif pop_id == 3:
        # Sparse late follow-up: some cohorts have zero deaths > 24m
        if cohort_id % 3 == 0:
            cens_t = rng.uniform(1.0, 23.8, size=N)
        else:
            cens_t = rng.uniform(1.0, 26.0, size=N)
    else:
        cens_t = rng.uniform(3.0, 42.0, size=N)

    death = (event_t <= cens_t).astype(np.float64)
    months = np.minimum(event_t, cens_t)

    return _finalize_cohort(rng, model, x0, x1, x2, x3, mask, months, death, dcr, P)


def generate_edge_case_cohorts(model_cls):
    """Return list of (name, cohort_tuple) targeting exact edge cases from CONTRACT.md."""
    cases = []
    P = 16
    N = 2 * P

    def base_arrays(seed, allowed_codes=None, hazard_shift=0.0):
        rng = np.random.default_rng(seed)
        model = _make_fresh_model(model_cls, int(rng.integers(1, 2**31 - 1)), hazard_bias_shift=hazard_shift)
        sex = np.repeat(rng.integers(0, 2, size=P), 2).astype(np.float64)
        dcr = np.repeat(rng.integers(0, 2, size=P), 2).astype(np.float64)
        x0 = np.zeros((N, 11), dtype=np.float64)
        x0[:, 0] = sex
        x0[:, 1] = rng.choice([0.0, 1.0, 2.0, 3.0], size=N)
        x0[:, 2:4] = rng.normal(0.0, 1.0, size=(N, 2))
        sm = rng.integers(0, 3, size=N)
        x0[np.arange(N), 4 + sm] = 1.0
        x0[:, 7] = rng.choice([0.0, 1.0, 2.0], size=N)
        x0[:, 8:11] = rng.integers(0, 2, size=(N, 3)).astype(np.float64)
        x1 = rng.normal(0.0, 1.0, size=(N, 128))
        x2 = rng.normal(0.0, 1.0, size=(N, 768))
        x3 = rng.integers(0, 2, size=(N, 4)).astype(np.float64)
        mask = np.ones((N, 4), dtype=np.bool_)
        if allowed_codes is not None:
            codes = rng.choice(allowed_codes, size=N)
            for m in range(3):
                mask[:, m + 1] = ((codes >> m) & 1).astype(np.bool_)
        else:
            for m in range(3):
                mask[:, m + 1] = rng.random(N) < 0.6
        mask, _ = _enforce_even_mask_counts(mask, rng)
        return rng, model, x0, x1, x2, x3, mask, dcr

    # 1. Exact landmark boundaries (T=6, 12, 24) + multi-way tied deaths + simultaneous censoring
    rng, model, x0, x1, x2, x3, mask, dcr = base_arrays(90001)
    months = rng.uniform(1.0, 36.0, size=N)
    death = rng.integers(0, 2, size=N).astype(np.float64)
    # Tied deaths and censorings at exact landmarks
    months[0:4] = 6.0; death[0:4] = [1.0, 1.0, 1.0, 0.0]
    months[4:7] = 12.0; death[4:7] = [1.0, 1.0, 0.0]
    months[7:11] = 24.0; death[7:11] = [1.0, 1.0, 0.0, 0.0]
    months[11:14] = [2.5, 5.9, 15.0]; death[11:14] = [0.0, 0.0, 0.0]
    months[14:16] = [2.5, 15.0]; death[14:16] = [1.0, 1.0]
    cases.append(("edge_landmarks_and_ties", _finalize_cohort(rng, model, x0, x1, x2, x3, mask, months, death, dcr, P)))

    # 2. Empty survival bands: zero deaths in (0, 6] and (24, inf)
    rng, model, x0, x1, x2, x3, mask, dcr = base_arrays(90002)
    months = rng.uniform(7.0, 23.0, size=N)
    death = rng.integers(0, 2, size=N).astype(np.float64)
    months[0:4] = [3.0, 5.0, 28.0, 35.0]; death[0:4] = [0.0, 0.0, 0.0, 0.0]
    cases.append(("edge_empty_survival_bands", _finalize_cohort(rng, model, x0, x1, x2, x3, mask, months, death, dcr, P)))

    # 3. Zero deaths total (all censored)
    rng, model, x0, x1, x2, x3, mask, dcr = base_arrays(90003)
    months = rng.uniform(1.0, 36.0, size=N)
    death = np.zeros(N, dtype=np.float64)
    cases.append(("edge_zero_deaths_all_censored", _finalize_cohort(rng, model, x0, x1, x2, x3, mask, months, death, dcr, P)))

    # 4. Recorded all-zero feature vectors (mask=True, x=0) + all-present & clinical-only masks
    rng, model, x0, x1, x2, x3, mask, dcr = base_arrays(90004, allowed_codes=[0, 7, 4, 5])
    # Force explicit recorded zero vectors on present rows
    for m_arr, m_col in [(x1, 1), (x2, 2), (x3, 3)]:
        present_idx = np.where(mask[:, m_col])[0]
        if len(present_idx) >= 2:
            m_arr[present_idx[:2]] = 0.0
    months = rng.uniform(1.0, 30.0, size=N)
    death = rng.integers(0, 2, size=N).astype(np.float64)
    cases.append(("edge_recorded_zero_vectors", _finalize_cohort(rng, model, x0, x1, x2, x3, mask, months, death, dcr, P)))

    # 5. Hazard shift stability (+25.0 shift on head log-hazard bias)
    rng, model, x0, x1, x2, x3, mask, dcr = base_arrays(90005, hazard_shift=25.0)
    months = rng.uniform(1.0, 32.0, size=N)
    death = (rng.random(N) < 0.65).astype(np.float64)
    cases.append(("edge_hazard_shift_pos25", _finalize_cohort(rng, model, x0, x1, x2, x3, mask, months, death, dcr, P)))

    # 6. Rank-0 B (all patients share identical mask)
    rng, model, x0, x1, x2, x3, mask, dcr = base_arrays(90006, allowed_codes=[7])
    months = rng.uniform(1.0, 32.0, size=N)
    death = (rng.random(N) < 0.55).astype(np.float64)
    cases.append(("edge_rank0_identical_masks", _finalize_cohort(rng, model, x0, x1, x2, x3, mask, months, death, dcr, P)))

    return cases
