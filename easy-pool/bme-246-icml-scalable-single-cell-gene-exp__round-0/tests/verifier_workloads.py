"""Hidden workload generator and exact CONTRACT.md scoring for partial-panel reconstruction."""

import math
import torch
from panel import checkpoint, profiles

POOLED_CEILINGS = {
    "lineage": 0.0218,
    "active": 0.0235,
    "resting": 0.0194,
    "ambient": 0.0935,
    "recon": 35.1,
    "boundary": 88.4,
}

REGIME_CEILINGS = {
    "lineage": 0.0308,
    "active": 0.0311,
    "resting": 0.0295,
    "ambient": 0.112,
    "recon": 51.8,
    "boundary": 106.0,
}

METRIC_KEYS = ("lineage", "active", "resting", "ambient", "recon", "boundary")

# Three separate frozen panel calibrations per regime, 3 independent bio samples each -> 9 fields/regime
PANEL_SEEDS = (4109, 5217, 6323)
N_BIO_SAMPLES = 3


def _sample_nb(mu: torch.Tensor, theta: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    mu = mu.clamp(min=1e-12)
    shape = theta.expand_as(mu)
    rate = torch._standard_gamma(shape, generator=gen) * (mu / shape)
    return torch.poisson(rate, generator=gen).to(torch.int64)


def _make_markov_tracks(
    B: int, L: int, K: int, stay_prob: float, pi: torch.Tensor, gen: torch.Generator
) -> torch.Tensor:
    T = torch.zeros((K, K), dtype=torch.float64)
    for i in range(K):
        other = pi.clone()
        other[i] = 0.0
        s = other.sum()
        if s > 0:
            other /= s
        else:
            other = torch.full((K,), 1.0 / (K - 1), dtype=torch.float64)
            other[i] = 0.0
        T[i] = (1.0 - stay_prob) * other
        T[i, i] = stay_prob
    return _make_matrix_tracks(B, L, K, T, pi, gen)


def _make_matrix_tracks(
    B: int, L: int, K: int, T: torch.Tensor, pi: torch.Tensor, gen: torch.Generator
) -> torch.Tensor:
    out = torch.empty((B, L), dtype=torch.int64)
    cdf_pi = pi.cumsum(0)
    cdf_T = T.cumsum(1)
    u0 = torch.rand((B,), generator=gen, dtype=torch.float64)
    out[:, 0] = torch.searchsorted(cdf_pi, u0).clamp(max=K - 1)
    for t in range(1, L):
        u = torch.rand((B,), generator=gen, dtype=torch.float64)
        cdfs = cdf_T[out[:, t - 1]]
        out[:, t] = (u.unsqueeze(1) > cdfs).sum(dim=1).clamp(max=K - 1)
    return out


def _make_ambient_tracks(
    B: int,
    L: int,
    jump_prob: float,
    lo: float,
    hi: float,
    drift_sd: float,
    jitter_sd: float,
    gen: torch.Generator,
    beta_a: float = 0.9,
    beta_b: float = 1.1,
) -> torch.Tensor:
    out = torch.empty((B, L), dtype=torch.float64)

    def draw_level(n: int) -> torch.Tensor:
        g1 = torch._standard_gamma(torch.full((n,), beta_a, dtype=torch.float64), generator=gen)
        g2 = torch._standard_gamma(torch.full((n,), beta_b, dtype=torch.float64), generator=gen)
        v = g1 / (g1 + g2).clamp(min=1e-12)
        return lo + (hi - lo) * v

    cur = draw_level(B)
    for t in range(L):
        if t > 0:
            if drift_sd > 0.0:
                cur = (cur + torch.randn((B,), generator=gen, dtype=torch.float64) * drift_sd).clamp(lo, hi)
            jump = torch.rand((B,), generator=gen, dtype=torch.float64) < jump_prob
            if jump.any():
                cur = cur.clone()
                cur[jump] = draw_level(int(jump.sum()))
        eps = torch.randn((B,), generator=gen, dtype=torch.float64) * jitter_sd
        out[:, t] = (cur + eps).clamp(0.0, 1.0)
    return out


def get_12_regimes() -> list[tuple[str, str, dict]]:
    """Return (regime_name, family_name, config) for all 12 hidden regimes."""
    return [
        # Family F4: Spatial & Ambient Dynamics
        (
            "R01_long_plateau_sparse",
            "F4_spatial_and_ambient_regimes",
            dict(
                B=12, L=64, stay_l=0.96, stay_r=0.955, jump_f=0.025,
                f_lo=0.02, f_hi=0.68, f_jitter=0.022, depths=[58.0, 110.0],
                eff_sd=0.50, exposure=6.0, mask_frac=0.31, amb_mode="mix",
                pi_l=[0.20] * 5, pi_r=[0.48, 0.26, 0.26], beta_a=0.85, beta_b=1.0,
            ),
        ),
        (
            "R04_extreme_multi_depth",
            "F4_spatial_and_ambient_regimes",
            dict(
                B=12, L=48, stay_l=0.945, stay_r=0.945, jump_f=0.03,
                f_lo=0.02, f_hi=0.69, f_jitter=0.022, depths=[22.0, 48.0, 118.0, 235.0],
                eff_sd=0.65, exposure=3.5, mask_frac=0.31, amb_mode="mix",
                pi_l=[0.20] * 5, pi_r=[0.46, 0.27, 0.27], beta_a=0.85, beta_b=1.05,
            ),
        ),
        (
            "R09_active_dominant_jumps",
            "F4_spatial_and_ambient_regimes",
            dict(
                B=12, L=48, stay_l=0.93, stay_r=0.925, jump_f=0.17,
                f_lo=0.01, f_hi=0.76, f_jitter=0.021, depths=[130.0, 230.0],
                eff_sd=0.50, exposure=6.0, mask_frac=0.29, amb_mode="state_mimic",
                pi_l=[0.08, 0.12, 0.18, 0.26, 0.36], pi_r=[0.28, 0.37, 0.35], beta_a=0.68, beta_b=0.80,
            ),
        ),
        (
            "R11_long_tracks_drift",
            "F4_spatial_and_ambient_regimes",
            dict(
                B=6, L=128, stay_l=0.95, stay_r=0.945, jump_f=0.03,
                f_lo=0.03, f_hi=0.71, f_drift=0.016, f_jitter=0.021, depths=[74.0, 145.0],
                eff_sd=0.58, exposure=3.5, mask_frac=0.33, amb_mode="state_mimic",
                pi_l=[0.20] * 5, pi_r=[0.45, 0.275, 0.275], beta_a=0.85, beta_b=1.05,
            ),
        ),
        # Family F5: Program Mimicry & Class Skew
        (
            "R02_strong_active_mimic",
            "F5_mimicry_and_skew_regimes",
            dict(
                B=12, L=48, stay_l=0.935, stay_r=0.935, jump_f=0.03,
                f_lo=0.03, f_hi=0.71, f_jitter=0.022, depths=[80.0, 154.0],
                eff_sd=0.50, exposure=5.0, mask_frac=0.31, amb_mode="active_mimic",
                pi_l=[0.20] * 5, pi_r=[0.48, 0.26, 0.26], beta_a=0.85, beta_b=1.05,
            ),
        ),
        (
            "R03_strong_lineage_mimic",
            "F5_mimicry_and_skew_regimes",
            dict(
                B=12, L=48, stay_l=0.935, stay_r=0.935, jump_f=0.03,
                f_lo=0.03, f_hi=0.71, f_jitter=0.022, depths=[82.0, 158.0],
                eff_sd=0.50, exposure=5.0, mask_frac=0.31, amb_mode="lineage_mimic",
                pi_l=[0.20] * 5, pi_r=[0.48, 0.26, 0.26], beta_a=0.85, beta_b=1.05,
            ),
        ),
        (
            "R08_skewed_rare_active",
            "F5_mimicry_and_skew_regimes",
            dict(
                B=16, L=48, stay_l=0.935, stay_r=0.95, stay_r_act=0.895, jump_f=0.035,
                f_lo=0.03, f_hi=0.66, f_jitter=0.022, depths=[92.0, 174.0],
                eff_sd=0.55, exposure=4.5, mask_frac=0.31, amb_mode="active_mimic",
                pi_l=[0.46, 0.22, 0.14, 0.11, 0.07], pi_r=[0.76, 0.13, 0.11],
                asym_r=True, beta_a=0.9, beta_b=1.05,
            ),
        ),
        (
            "R12_multi_stress",
            "F5_mimicry_and_skew_regimes",
            dict(
                B=12, L=48, stay_l=0.935, stay_r=0.935, jump_f=0.06,
                f_lo=0.03, f_hi=0.69, f_jitter=0.023, depths=[54.0, 110.0, 215.0],
                eff_sd=0.85, exposure=1.5, mask_frac=0.33, amb_mode="active_mimic",
                pi_l=[0.38, 0.24, 0.18, 0.12, 0.08], pi_r=[0.63, 0.20, 0.17],
                beta_a=0.85, beta_b=1.05,
            ),
        ),
        # Family F6: Capture Bias, Heavy Masking & Sharp Boundaries
        (
            "R05_severe_bias_low_exp",
            "F6_bias_masking_and_boundary_regimes",
            dict(
                B=16, L=32, stay_l=0.93, stay_r=0.93, jump_f=0.04,
                f_lo=0.03, f_hi=0.67, f_jitter=0.023, depths=[50.0, 108.0, 215.0],
                eff_sd=0.95, exposure=0.8, mask_frac=0.33, amb_mode="mix",
                pi_l=[0.20] * 5, pi_r=[0.46, 0.27, 0.27], beta_a=0.9, beta_b=1.05,
            ),
        ),
        (
            "R06_heavy_masking",
            "F6_bias_masking_and_boundary_regimes",
            dict(
                B=12, L=48, stay_l=0.945, stay_r=0.945, jump_f=0.03,
                f_lo=0.03, f_hi=0.66, f_jitter=0.022, depths=[96.0, 182.0],
                eff_sd=0.52, exposure=5.0, mask_frac=0.46, amb_mode="mix",
                pi_l=[0.20] * 5, pi_r=[0.46, 0.27, 0.27], beta_a=0.9, beta_b=1.05,
            ),
        ),
        (
            "R07_rapid_islands",
            "F6_bias_masking_and_boundary_regimes",
            dict(
                B=16, L=32, stay_l=0.76, stay_r=0.80, jump_f=0.18,
                f_lo=0.02, f_hi=0.72, f_jitter=0.022, depths=[290.0, 460.0],
                eff_sd=0.45, exposure=8.0, mask_frac=0.27, amb_mode="mix",
                pi_l=[0.20] * 5, pi_r=[0.46, 0.27, 0.27], asym_l=True, beta_a=0.72, beta_b=0.82,
            ),
        ),
        (
            "R10_short_tracks",
            "F6_bias_masking_and_boundary_regimes",
            dict(
                B=64, L=8, stay_l=0.86, stay_r=0.87, jump_f=0.08,
                f_lo=0.03, f_hi=0.68, f_jitter=0.023, depths=[145.0, 260.0],
                eff_sd=0.50, exposure=5.0, mask_frac=0.29, amb_mode="active_mimic",
                pi_l=[0.20] * 5, pi_r=[0.46, 0.27, 0.27], beta_a=0.85, beta_b=1.05,
            ),
        ),
    ]


def generate_field(cfg: dict, panel_seed: int, bio_seed: int, panel_cache: dict | None = None):
    """Generate a single synthetic assay field and ground truth strictly per CONTRACT.md."""
    if panel_cache is not None and panel_seed in panel_cache:
        dec, head, latent = panel_cache[panel_seed]
    else:
        with torch.no_grad():
            dec, head, latent = checkpoint(panel_seed)
        if panel_cache is not None:
            panel_cache[panel_seed] = (dec, head, latent)

    for attempt in range(20):
        gen = torch.Generator().manual_seed(bio_seed + attempt * 997)
        B, L = int(cfg["B"]), int(cfg["L"])
        N = B * L
        G = 96

        genes = torch.randperm(G, generator=gen, dtype=torch.int64) + 1
        with torch.no_grad():
            P, theta_mat = profiles(dec, head, latent, genes)
        theta = theta_mat[0]

        paths = torch.empty((3, B, L), dtype=torch.int64)
        for c in range(3):
            paths[c] = torch.randperm(N, generator=gen, dtype=torch.int64).reshape(B, L)

        # Channel 0: lineage
        pi_l = torch.tensor(cfg.get("pi_l", [0.2] * 5), dtype=torch.float64)
        pi_l /= pi_l.sum()
        if cfg.get("asym_l", False):
            s = float(cfg["stay_l"])
            T_l = torch.zeros((5, 5), dtype=torch.float64)
            for i in range(5):
                T_l[i, i] = s
                T_l[i, (i + 1) % 5] = (1.0 - s) * 0.50
                T_l[i, (i - 1) % 5] = (1.0 - s) * 0.30
                for j in range(5):
                    if j not in (i, (i + 1) % 5, (i - 1) % 5):
                        T_l[i, j] = (1.0 - s) * 0.10
            lin_track = _make_matrix_tracks(B, L, 5, T_l, pi_l, gen)
        else:
            lin_track = _make_markov_tracks(B, L, 5, float(cfg["stay_l"]), pi_l, gen)
        true_l = torch.empty((N,), dtype=torch.int64)
        true_l[paths[0].reshape(-1)] = lin_track.reshape(-1)

        # Channel 1: response
        pi_r = torch.tensor(cfg.get("pi_r", [0.46, 0.27, 0.27]), dtype=torch.float64)
        pi_r /= pi_r.sum()
        if cfg.get("asym_r", False):
            sr0 = float(cfg["stay_r"])
            sr1 = float(cfg.get("stay_r_act", sr0 - 0.08))
            T_r = torch.tensor(
                [
                    [sr0, (1.0 - sr0) * 0.55, (1.0 - sr0) * 0.45],
                    [(1.0 - sr1) * 0.80, sr1, (1.0 - sr1) * 0.20],
                    [(1.0 - sr1) * 0.80, (1.0 - sr1) * 0.20, sr1],
                ],
                dtype=torch.float64,
            )
            res_track = _make_matrix_tracks(B, L, 3, T_r, pi_r, gen)
        else:
            res_track = _make_markov_tracks(B, L, 3, float(cfg["stay_r"]), pi_r, gen)
        true_r = torch.empty((N,), dtype=torch.int64)
        true_r[paths[1].reshape(-1)] = res_track.reshape(-1)

        # Channel 2: ambient fraction
        amb_track = _make_ambient_tracks(
            B,
            L,
            float(cfg["jump_f"]),
            float(cfg["f_lo"]),
            float(cfg["f_hi"]),
            float(cfg.get("f_drift", 0.0)),
            float(cfg["f_jitter"]),
            gen,
            float(cfg.get("beta_a", 0.9)),
            float(cfg.get("beta_b", 1.1)),
        )
        true_f = torch.empty((N,), dtype=torch.float64)
        true_f[paths[2].reshape(-1)] = amb_track.reshape(-1)

        # Extracellular profile
        amb_mode = cfg.get("amb_mode", "mix")
        unif = torch.ones(G, dtype=torch.float64) / G
        if amb_mode == "mix":
            w_st = torch._standard_gamma(torch.ones(15, dtype=torch.float64) * 0.7, generator=gen)
            w_st /= w_st.sum()
            ambient = 0.75 * (w_st.unsqueeze(1) * P).sum(0) + 0.25 * unif
        elif amb_mode == "active_mimic":
            target_r = 1 if ((bio_seed + attempt) % 2 == 0) else 2
            w_l = torch._standard_gamma(torch.ones(5, dtype=torch.float64) * 1.5, generator=gen)
            w_l /= w_l.sum()
            p_act = (w_l.unsqueeze(1) * P[target_r::3]).sum(0)
            ambient = 0.88 * p_act + 0.12 * unif
        elif amb_mode == "lineage_mimic":
            target_l = (bio_seed + attempt) % 5
            w_r = torch.tensor([0.5, 0.25, 0.25], dtype=torch.float64)
            p_lin = (w_r.unsqueeze(1) * P[3 * target_l : 3 * target_l + 3]).sum(0)
            ambient = 0.88 * p_lin + 0.12 * unif
        elif amb_mode == "state_mimic":
            tl = (bio_seed + attempt) % 5
            tr = 1 + ((bio_seed + attempt) // 5) % 2
            ambient = 0.82 * P[3 * tl + tr] + 0.18 * unif
        elif amb_mode == "sparse_zeros":
            ambient = P[0].clone()
            ambient[:20] = 0.0
        else:
            ambient = unif.clone()
        ambient = ambient / ambient.sum()

        depths_list = cfg["depths"]
        idx = torch.randint(0, len(depths_list), (N,), generator=gen)
        depth = torch.tensor(depths_list, dtype=torch.float64)[idx]

        log_eff = torch.randn((G,), generator=gen, dtype=torch.float64) * float(cfg["eff_sd"])
        log_eff = log_eff - log_eff.mean()
        eff = torch.exp(log_eff)

        exposure = float(cfg["exposure"])
        spike = torch.poisson(exposure * eff, generator=gen).to(torch.int64)
        if cfg.get("force_zero_spikes", False):
            spike[:5] = 0

        true_k = 3 * true_l + true_r
        mix = (1.0 - true_f.unsqueeze(1)) * P[true_k] + true_f.unsqueeze(1) * ambient.unsqueeze(0)
        mu = depth.unsqueeze(1) * eff.unsqueeze(0) * mix
        counts = _sample_nb(mu, theta.unsqueeze(0), gen)

        if "n_unmeas" in cfg:
            n_unmeas = int(cfg["n_unmeas"])
        else:
            n_unmeas = max(1, min(G - 1, int(round(G * float(cfg["mask_frac"])))))
        unmeas = torch.randperm(G, generator=gen)[:n_unmeas]
        counts[:, unmeas] = -1

        has_act = bool((true_r > 0).any().item())
        has_rst = bool((true_r == 0).any().item())
        d0 = bool((true_l[paths[0][:, :-1]] != true_l[paths[0][:, 1:]]).any().item())
        d1 = bool((true_r[paths[1][:, :-1]] != true_r[paths[1][:, 1:]]).any().item())
        if cfg.get("allow_empty_pop", False) or (has_act and has_rst and (d0 or d1)):
            assay = dict(
                counts=counts,
                depth=depth,
                ambient=ambient,
                spike=spike,
                exposure=exposure,
                paths=paths,
            )
            truth = dict(l=true_l, r=true_r, f=true_f, P=P, theta=theta, eff=eff, unmeas=unmeas)
            return genes, assay, truth

    raise RuntimeError(f"Could not generate valid nonempty field for seed={bio_seed}")


def score_field(
    weights: torch.Tensor, fraction: torch.Tensor, assay: dict, truth: dict
) -> dict[str, float]:
    """Compute the exact six field losses defined in CONTRACT.md."""
    true_l = truth["l"]
    true_r = truth["r"]
    true_f = truth["f"]
    P = truth["P"]
    N = int(true_l.numel())

    w = weights.reshape(N, 5, 3)
    u = w.sum(dim=2)  # [N, 5]
    v = w.sum(dim=1)  # [N, 3]

    one_l = torch.zeros_like(u)
    one_l.scatter_(1, true_l.unsqueeze(1), 1.0)
    A = 0.5 * ((u - one_l) ** 2).sum(dim=1)

    one_r = torch.zeros_like(v)
    one_r.scatter_(1, true_r.unsqueeze(1), 1.0)
    R = 0.5 * ((v - one_r) ** 2).sum(dim=1)

    unmeas_mask = assay["counts"][0] == -1
    n_unmeas = int(unmeas_mask.sum().item())
    Q = weights @ P  # [N, 96]
    P_true = P[3 * true_l + true_r]
    H = 0.5 * (
        (
            torch.sqrt(Q[:, unmeas_mask].clamp(min=0.0))
            - torch.sqrt(P_true[:, unmeas_mask].clamp(min=0.0))
        )
        ** 2
    ).sum(dim=1)
    J = 1e6 * H / n_unmeas

    paths = assay["paths"]
    bnd = torch.zeros(N, dtype=torch.bool)
    p0 = paths[0]
    diff0 = true_l[p0[:, :-1]] != true_l[p0[:, 1:]]
    bnd[p0[:, :-1][diff0]] = True
    bnd[p0[:, 1:][diff0]] = True
    p1 = paths[1]
    diff1 = true_r[p1[:, :-1]] != true_r[p1[:, 1:]]
    bnd[p1[:, :-1][diff1]] = True
    bnd[p1[:, 1:][diff1]] = True

    active_mask = true_r > 0
    rest_mask = true_r == 0

    return {
        "lineage": float(A.mean().item()),
        "active": float(R[active_mask].mean().item()),
        "resting": float(R[rest_mask].mean().item()),
        "ambient": float(math.sqrt(((fraction - true_f) ** 2).mean().item())),
        "recon": float(J.mean().item()),
        "boundary": float(J[bnd].mean().item()),
    }
