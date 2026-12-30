"""Hidden workload generator and exact CONTRACT.md scoring for partial-panel reconstruction."""

import math
import torch
from panel import checkpoint, profiles

METRIC_KEYS = ("lineage", "active", "resting", "ambient", "split", "boundary")
POOLED_CEILINGS = dict(zip(METRIC_KEYS, [0.0366, 0.0371, 0.039, 0.1174, 59.7, 147.4]))
REGIME_CEILINGS = [dict(zip(METRIC_KEYS, row)) for row in (
    [0.0397, 0.0354, 0.0403, 0.1224, 62.8, 160.2],
    [0.0333, 0.038, 0.043, 0.1214, 59.9, 154.3],
    [0.0364, 0.0334, 0.0381, 0.1237, 58.4, 148.6],
    [0.0391, 0.0345, 0.038, 0.1238, 60.4, 165.3],
    [0.0433, 0.0394, 0.0439, 0.1084, 64.7, 128.8],
    [0.0334, 0.0477, 0.0364, 0.1223, 60.7, 148.8],
)]

START_SEED = 163117
N_FIELDS = 72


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


def regimes():
    # Independent changes in readout reliability, biology and chemistry.
    specs = [
        ("R1_index_dropout", "F4_registration", .908,.913,.085,.75,.18,.13, .08, "mix", .32, [33,76], .52, 2.5),
        ("R2_fast_reversals", "F4_registration", .923,.908,.092,.82,.32,.23, .16, "active_mimic", .31, [34,78], .47, 4.),
        ("R3_lot_contrast", "F5_chemistry", .91,.913,.105,1.02,.38,.12, .14, "lineage_mimic", .33, [34,78], .62, 1.2),
        ("R4_partial_panel", "F5_chemistry", .92,.925,.084,.69,.35,.18, .11, "mix", .43, [38,100], .58, 3.),
        ("R5_short_islands", "F6_tissue", .866,.873,.072,.78,.42,.11, .10, "active_mimic", .28, [44,95], .48, 2.),
        ("R6_depth_skew", "F6_tissue", .914,.919,.115,.89,.31,.14, .12, "state_mimic", .31, [19,62,135], .52, 1.8),
    ]
    for name, family, sl, sr, jump, lot, tags, h0, h1, mode, mask, depths, sd, spike in specs:
        cfg = dict(B=64, L=32, stay_l=sl, stay_r=sr, jump_f=jump, f_lo=.035,
                   f_hi=.64, f_jitter=.036, f_drift=.008, depths=depths,
                   eff_sd=sd, exposure=spike, mask_frac=mask, amb_mode=mode,
                   contrast=lot, read_rate=tags, switches=(h0,h1))
        if name.startswith('R5'):
            cfg.update(asym_l=True, pi_r=[.60,.23,.17])
        if name.startswith('R6'):
            cfg.update(pi_l=[.4,.22,.18,.12,.08], asym_r=True, stay_r_act=.876)
        yield name, family, cfg


def readout(B, L, cfg, gen):
    # Each cartridge runs two lanes. The split libraries may lose registration
    # independently. There is only one source for each observed molecule.
    C = B // 2
    pairs = torch.randperm(B*L, generator=gen).reshape(C, L, 2)
    band = torch.randperm(96, generator=gen) % 2
    lots = torch.randperm(C, generator=gen) % 3
    signatures = torch.randn(3, 96, dtype=torch.double, generator=gen)
    signatures -= signatures.mean(1, keepdim=True)
    signatures -= signatures.mean(0, keepdim=True)
    effect = torch.empty(B*L, 96, dtype=torch.double)
    effect[pairs] = (cfg.get("contrast", .72)*signatures[lots]).exp()[:, None, None]
    swaps = []
    for h in cfg.get("switches", (.12, .09)):
        # Unobserved excursions in the registration error rate.
        scale = torch.where(torch.rand(C, 2, generator=gen) < .5, .35, 1.65)
        hazard = h * scale[:, (2*torch.arange(L))//L]
        flips = torch.rand(C, L, generator=gen) < hazard
        flips[:,0] = torch.rand(C, generator=gen) < .5
        swaps.append(flips.long().cumsum(1)%2)
    swaps = torch.stack(swaps, 2)
    right = torch.arange(2) == swaps.unsqueeze(-1)
    tags = torch.poisson(cfg.get("read_rate", .35) * torch.where(right, .84, .16), generator=gen).long()
    return pairs, band, effect, swaps, tags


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
        pairs, band, effect, swaps, tags = readout(B, L, cfg, gen)
        idx = torch.empty(N, dtype=torch.long)
        idx[pairs] = torch.randint(0, len(depths_list), (*pairs.shape[:2], 1), generator=gen)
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
        mu = effect * depth.unsqueeze(1) * eff.unsqueeze(0) * mix
        counts = _sample_nb(mu, theta.unsqueeze(0), gen)

        for b in (0, 1):
            left, right = pairs[swaps[..., b].bool()].unbind(1)
            cols = torch.where(band == b)[0]
            a, z = left[:, None], right[:, None]
            counts[a, cols], counts[z, cols] = counts[z, cols], counts[a, cols]
        split = torch.zeros(N, dtype=torch.bool)
        split[pairs[swaps[..., 0] != swaps[..., 1]]] = True

        if "n_unmeas" in cfg:
            n_unmeas = int(cfg["n_unmeas"])
        else:
            n_unmeas = max(1, min(G - 1, int(round(G * float(cfg["mask_frac"])))))
        # Balanced restriction across probe families. IDs have no fixed meaning.
        family = dec.gene_embedding.weight[genes, :12].argmax(1)
        shuffled = torch.randperm(G, generator=gen)
        ranks = family[shuffled].argsort(stable=True)
        if torch.all(family.bincount(minlength=12) == 8):
            by_family = shuffled[ranks].reshape(12, 8)
            unmeas = by_family[torch.randperm(12, generator=gen)].T.flatten()[:n_unmeas]
        else:
            unmeas = shuffled[:n_unmeas]
        counts[:, unmeas] = -1

        has_act = bool((true_r > 0).any().item())
        has_rst = bool((true_r == 0).any().item())
        d0 = bool((true_l[paths[0][:, :-1]] != true_l[paths[0][:, 1:]]).any().item())
        d1 = bool((true_r[paths[1][:, :-1]] != true_r[paths[1][:, 1:]]).any().item())
        if cfg.get("allow_empty_pop", False) or (split.any() and has_act and has_rst and (d0 or d1)):
            assay = dict(
                counts=counts,
                depth=depth,
                ambient=ambient,
                spike=spike,
                exposure=exposure,
                paths=paths, pairs=pairs, band=band, tags=tags,
            )
            truth = dict(split=split, l=true_l, r=true_r, f=true_f, P=P, theta=theta, eff=eff, unmeas=unmeas)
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
        "split": float(J[truth["split"]].mean().item()),
        "boundary": float(J[bnd].mean().item()),
    }
