"""Independent hidden assay and physical regime generator for blind verification.

Strictly implements the physical capture, routing, index-tag, and track model
specified in CONTRACT.md.
"""

from __future__ import annotations

import numpy as np
import torch
import panel


REGIME_SPECS = {
    "sparse_index": dict(
        seed_base=110000,
        panel_base=410000,
        depths=(92.0, 144.0, 208.0),
        n_unmeas=(26, 36),
        pL=(0.895, 0.935),
        pR=(0.885, 0.925),
        f_jump=0.12,
        f_step=0.054,
        f_hi=0.71,
        amb_mix=(0.55, 0.80),
        e_sd=0.36,
        m_sd=0.30,
        g_sd=0.32,
        exposure=(16.0, 34.0),
        p_u=(0.04, 0.15),
        p_s_base=(0.03, 0.11),
        burst_prob=0.0,
        burst_flip=(0.0, 0.0),
        lam=(0.14, 0.38),
        island_prob=0.0,
    ),
    "clock_bursts": dict(
        seed_base=220000,
        panel_base=520000,
        depths=(82.0, 128.0, 188.0),
        n_unmeas=(26, 36),
        pL=(0.885, 0.925),
        pR=(0.875, 0.915),
        f_jump=0.13,
        f_step=0.056,
        f_hi=0.72,
        amb_mix=(0.55, 0.80),
        e_sd=0.36,
        m_sd=0.30,
        g_sd=0.32,
        exposure=(16.0, 34.0),
        p_u=(0.09, 0.24),
        p_s_base=(0.03, 0.08),
        burst_prob=0.28,
        burst_flip=(0.35, 0.48),
        lam=(0.55, 1.25),
        island_prob=0.0,
    ),
    "spectral_shift": dict(
        seed_base=330000,
        panel_base=630000,
        depths=(88.0, 136.0, 198.0),
        n_unmeas=(26, 36),
        pL=(0.895, 0.935),
        pR=(0.885, 0.925),
        f_jump=0.12,
        f_step=0.054,
        f_hi=0.71,
        amb_mix=(0.66, 0.88),
        e_sd=0.54,
        m_sd=0.62,
        g_sd=0.55,
        exposure=(5.0, 12.0),
        p_u=(0.05, 0.16),
        p_s_base=(0.04, 0.12),
        burst_prob=0.0,
        burst_flip=(0.0, 0.0),
        lam=(0.70, 1.45),
        island_prob=0.0,
    ),
    "fragmented_tissue": dict(
        seed_base=440000,
        panel_base=740000,
        depths=(110.0, 168.0, 240.0),
        n_unmeas=(26, 36),
        pL=(0.835, 0.880),
        pR=(0.835, 0.880),
        f_jump=0.11,
        f_step=0.052,
        f_hi=0.70,
        amb_mix=(0.52, 0.78),
        e_sd=0.35,
        m_sd=0.28,
        g_sd=0.30,
        exposure=(18.0, 36.0),
        p_u=(0.05, 0.16),
        p_s_base=(0.04, 0.12),
        burst_prob=0.0,
        burst_flip=(0.0, 0.0),
        lam=(0.65, 1.35),
        island_prob=0.02,
    ),
}

# Valid (B, L) layouts with B even, L even, C = B//2, N = B*L in [768, 960].
SCORED_LAYOUTS = [
    (24, 32),  # N=768, C=12
    (28, 32),  # N=896, C=14
    (30, 32),  # N=960, C=15
    (16, 48),  # N=768, C=8
    (20, 48),  # N=960, C=10
    (32, 24),  # N=768, C=16
    (36, 24),  # N=864, C=18
    (40, 24),  # N=960, C=20
    (20, 40),  # N=800, C=10
    (24, 40),  # N=960, C=12
]


def _draw_markov_tracks(rng: np.random.Generator, B: int, L: int, K: int, p_stay: float, island_prob: float) -> np.ndarray:
    mat = np.empty((B, L), dtype=np.int64)
    # Slightly varied stationary initial weights per field
    probs = rng.dirichlet(np.full(K, 4.0))
    for b in range(B):
        mat[b, 0] = rng.choice(K, p=probs)
        for t in range(1, L):
            if rng.random() < p_stay:
                mat[b, t] = mat[b, t - 1]
            else:
                other = np.delete(np.arange(K), mat[b, t - 1])
                p_oth = probs[other]
                p_oth = p_oth / p_oth.sum()
                mat[b, t] = rng.choice(other, p=p_oth)
        # Optional short 1-2 cell islands for fragmented tissue
        if island_prob > 0.0 and L >= 6:
            t = 1
            while t < L - 2:
                if rng.random() < island_prob:
                    span = 1 if rng.random() < 0.65 else 2
                    alt = (mat[b, t] + int(rng.integers(1, K))) % K
                    mat[b, t : min(t + span, L - 1)] = alt
                    t += span + 1
                else:
                    t += 1
    return mat


def _draw_ambient_tracks(rng: np.random.Generator, B: int, L: int, f_jump: float, f_step: float, f_hi: float) -> np.ndarray:
    f_mat = np.empty((B, L), dtype=np.float64)
    for b in range(B):
        cur = rng.uniform(0.03, f_hi)
        drift = rng.normal(0.0, f_step * 0.25)
        for t in range(L):
            if t > 0:
                if rng.random() < f_jump:
                    cur = rng.uniform(0.02, f_hi)
                    drift = rng.normal(0.0, f_step * 0.25)
                elif rng.random() < 0.35:
                    # Plateau step (no change)
                    pass
                else:
                    cur = float(np.clip(cur + drift + rng.normal(0.0, f_step), 0.015, min(0.85, f_hi + 0.06)))
            f_mat[b, t] = cur
    return f_mat


def _draw_mask_trajectories(
    rng: np.random.Generator,
    C: int,
    H: int,
    p_s_base: tuple[float, float],
    burst_prob: float,
    burst_flip: tuple[float, float],
) -> np.ndarray:
    """Return s of shape [C, H, 2] with values in {0, 1, 2, 3}."""
    s = np.zeros((C, H, 2), dtype=np.int64)
    base_rates = rng.uniform(p_s_base[0], p_s_base[1], size=(2, 2))  # [b, k]
    for c in range(C):
        bits = rng.integers(0, 2, size=(2, 2))
        s[c, 0, 0] = bits[0, 0] + 2 * bits[0, 1]
        s[c, 0, 1] = bits[1, 0] + 2 * bits[1, 1]
        burst_left = 0
        burst_rate = 0.0
        for h in range(1, H):
            if burst_prob > 0.0:
                if burst_left > 0:
                    p_mat = np.full((2, 2), burst_rate)
                    burst_left -= 1
                elif rng.random() < burst_prob:
                    burst_left = int(rng.integers(1, 4))
                    burst_rate = float(rng.uniform(burst_flip[0], burst_flip[1]))
                    p_mat = np.full((2, 2), burst_rate)
                    burst_left -= 1
                else:
                    p_mat = base_rates
            else:
                # Mild time-varying flip probability strictly < 0.5
                jitter = rng.uniform(0.7, 1.35, size=(2, 2))
                p_mat = np.clip(base_rates * jitter, 0.005, 0.35)
            flips = (rng.random((2, 2)) < p_mat).astype(np.int64)
            bits = bits ^ flips
            s[c, h, 0] = bits[0, 0] + 2 * bits[0, 1]
            s[c, h, 1] = bits[1, 0] + 2 * bits[1, 1]
    return s


def generate_field(
    regime_name: str,
    field_idx: int,
    *,
    layout_override: tuple[int, int] | None = None,
    n_unmeas_override: int | None = None,
    seed_override: int | None = None,
    panel_seed_override: int | None = None,
    require_nonempty: bool = True,
) -> dict:
    """Generate one complete synthetic field and ground-truth record."""
    cfg = REGIME_SPECS[regime_name]
    base_seed = seed_override if seed_override is not None else (cfg["seed_base"] + field_idx * 97 + 13)
    panel_seed = panel_seed_override if panel_seed_override is not None else (cfg["panel_base"] + field_idx * 37 + 7)
    rng = np.random.default_rng(base_seed)

    G = 96
    with torch.no_grad():
        dec, head, latent = panel.checkpoint(panel_seed)

    for attempt in range(32):
        if layout_override is not None:
            B, L = layout_override
        else:
            B, L = SCORED_LAYOUTS[int(rng.integers(0, len(SCORED_LAYOUTS)))]
        N = B * L
        C = B // 2
        H = L // 2

        genes_np = rng.permutation(np.arange(1, G + 1, dtype=np.int64))
        genes = torch.from_numpy(genes_np)
        with torch.no_grad():
            P_t, theta_t = panel.profiles(dec, head, latent, genes)
        P = P_t.numpy()       # [15, 96]
        theta = theta_t[0].numpy()  # [96]

        # Readout band assignment: exact 48 zeros and 48 ones before masking.
        band_np = np.concatenate([np.zeros(48, dtype=np.int64), np.ones(48, dtype=np.int64)])
        rng.shuffle(band_np)

        # Biological tracks (independent permutations of 0..N-1).
        pL = float(rng.uniform(*cfg["pL"]))
        pR = float(rng.uniform(*cfg["pR"]))
        lin_track = _draw_markov_tracks(rng, B, L, 5, pL, cfg["island_prob"])
        resp_track = _draw_markov_tracks(rng, B, L, 3, pR, cfg["island_prob"])
        f_track = _draw_ambient_tracks(rng, B, L, cfg["f_jump"], cfg["f_step"], cfg["f_hi"])

        p0 = rng.permutation(N)
        p1 = rng.permutation(N)
        p2 = rng.permutation(N)
        paths_np = np.stack([p0.reshape(B, L), p1.reshape(B, L), p2.reshape(B, L)], axis=0).astype(np.int64)

        l_cell = np.empty(N, dtype=np.int64)
        l_cell[p0] = lin_track.ravel()
        r_cell = np.empty(N, dtype=np.int64)
        r_cell[p1] = resp_track.ravel()
        f_cell = np.empty(N, dtype=np.float64)
        f_cell[p2] = f_track.ravel()
        k_cell = 3 * l_cell + r_cell

        # Extracellular ambient profile resembling a genuine cellular program.
        amb_k = int(rng.integers(0, 15))
        amb_w = float(rng.uniform(*cfg["amb_mix"]))
        bg = rng.dirichlet(np.full(G, 2.0))
        ambient_np = amb_w * P[amb_k] + (1.0 - amb_w) * bg
        ambient_np = np.clip(ambient_np, 0.0, None)
        ambient_np /= ambient_np.sum()

        # Cartridge pairs: independent permutation of 0..N-1.
        pairs_np = rng.permutation(N).reshape(C, L, 2).astype(np.int64)

        # Capture parameters: e[j], m[z, j], g[j], u[c, h], z[c], depth.
        log_e = rng.normal(0.0, cfg["e_sd"], size=G)
        log_e -= log_e.mean() * 0.5  # fluctuates around zero
        e = np.exp(log_e)

        exposure = float(rng.uniform(*cfg["exposure"]))
        spike_np = rng.poisson(exposure * e).astype(np.int64)

        log_m = rng.normal(0.0, cfg["m_sd"], size=(3, G))
        log_m -= log_m.mean(axis=0, keepdims=True)
        log_m -= log_m.mean(axis=1, keepdims=True)
        m = np.exp(log_m)  # [3, G]
        z_c = rng.integers(0, 3, size=C)

        g = rng.normal(0.0, cfg["g_sd"], size=G)
        g -= g.mean()

        p_u = float(rng.uniform(*cfg["p_u"]))
        u = np.zeros((C, H), dtype=np.int64)
        for c in range(C):
            cur_u = int(rng.integers(0, 2))
            u[c, 0] = cur_u
            for h in range(1, H):
                if rng.random() < p_u:
                    cur_u ^= 1
                u[c, h] = cur_u

        w = rng.integers(0, 2, size=C, dtype=np.int64)
        v = u ^ w[:, None]  # [C, H]

        # Routing masks s[c, h, b].
        s = _draw_mask_trajectories(rng, C, H, cfg["p_s_base"], cfg["burst_prob"], cfg["burst_flip"])

        # Depth settings (up to 3 settings per field, constant within 4-cell packet).
        n_depth_settings = int(rng.choice([2, 3], p=[0.25, 0.75]))
        depth_choices = np.array(cfg["depths"][:n_depth_settings], dtype=np.float64)
        depth_choices = depth_choices * rng.uniform(0.92, 1.08, size=n_depth_settings)
        depth_np = np.empty(N, dtype=np.float64)
        mult = np.empty((N, G), dtype=np.float64)
        for c in range(C):
            m_c = m[z_c[c]]
            for h in range(H):
                ids = pairs_np[c, 2 * h : 2 * h + 2, :].reshape(4)
                depth_np[ids] = depth_choices[int(rng.integers(0, n_depth_settings))]
                buf_mult = np.exp((1 - 2 * int(u[c, h])) * g)
                mult[ids] = e * m_c * buf_mult

        # Unmeasured columns (ensure both bands have measured & unmeasured genes).
        if n_unmeas_override is not None:
            n_u = n_unmeas_override
        else:
            n_u = int(rng.integers(cfg["n_unmeas"][0], cfg["n_unmeas"][1] + 1))
        b0_cols = np.where(band_np == 0)[0]
        b1_cols = np.where(band_np == 1)[0]
        n_u0 = min(max(1 if n_u >= 2 else 0, n_u // 2 + int(rng.integers(-2, 3))), min(47, n_u))
        n_u0 = max(0, min(n_u0, len(b0_cols) - 1))
        n_u1 = n_u - n_u0
        if n_u1 >= len(b1_cols):
            n_u1 = len(b1_cols) - 1
            n_u0 = n_u - n_u1
        unmeas_idx = np.concatenate([
            rng.choice(b0_cols, size=n_u0, replace=False) if n_u0 > 0 else np.empty(0, dtype=np.int64),
            rng.choice(b1_cols, size=n_u1, replace=False) if n_u1 > 0 else np.empty(0, dtype=np.int64),
        ])
        unmeas_mask = np.zeros(G, dtype=bool)
        unmeas_mask[unmeas_idx] = True

        # Check nonempty scoring populations before generating NB counts if required.
        has_active = bool(np.any(r_cell > 0))
        has_resting = bool(np.any(r_cell == 0))
        disc_packets = (v == 1) & (s[:, :, 0] != s[:, :, 1])
        has_disc = bool(np.any(disc_packets))

        # Boundary mask: union of endpoints of ch0 edges with l[u]!=l[v] and ch1 edges with r[u]!=r[v].
        bnd_mask = np.zeros(N, dtype=bool)
        p0_2d = paths_np[0]
        p1_2d = paths_np[1]
        if L > 1:
            diff_l = l_cell[p0_2d[:, :-1]] != l_cell[p0_2d[:, 1:]]
            bnd_mask[p0_2d[:, :-1][diff_l]] = True
            bnd_mask[p0_2d[:, 1:][diff_l]] = True
            diff_r = r_cell[p1_2d[:, :-1]] != r_cell[p1_2d[:, 1:]]
            bnd_mask[p1_2d[:, :-1][diff_r]] = True
            bnd_mask[p1_2d[:, 1:][diff_r]] = True
        has_bnd = bool(np.any(bnd_mask))

        if require_nonempty and not (has_active and has_resting and has_disc and has_bnd):
            continue

        # Draw latent NB counts X[i, j] ~ NB(mu, theta).
        comp = (1.0 - f_cell[:, None]) * P[k_cell] + f_cell[:, None] * ambient_np[None, :]
        mu = depth_np[:, None] * mult * comp
        # Gamma-Poisson draw for Negative Binomial(mean=mu, inv_disp=theta)
        # Guard tiny mu == 0 safely
        rate = np.zeros_like(mu)
        pos = mu > 0.0
        rate[pos] = rng.gamma(shape=np.broadcast_to(theta[None, :], mu.shape)[pos], scale=(mu / theta[None, :])[pos])
        X = rng.poisson(rate).astype(np.int64)

        # Apply packet-level routing permutations counts[i(a), j] = X[i(a ^ s[c,h,b]), j].
        counts_np = np.empty_like(X)
        meas_b0 = (~unmeas_mask) & (band_np == 0)
        meas_b1 = (~unmeas_mask) & (band_np == 1)
        idx_a = np.arange(4, dtype=np.int64)
        for c in range(C):
            for h in range(H):
                ids = pairs_np[c, 2 * h : 2 * h + 2, :].reshape(4)
                s0 = int(s[c, h, 0])
                s1 = int(s[c, h, 1])
                counts_np[np.ix_(ids, meas_b0)] = X[np.ix_(ids[idx_a ^ s0], meas_b0)]
                counts_np[np.ix_(ids, meas_b1)] = X[np.ix_(ids[idx_a ^ s1], meas_b1)]
        counts_np[:, unmeas_mask] = -1

        # Generate tag counts: tags[c, 2*h + k, b, y].
        lam = float(rng.uniform(*cfg["lam"]))
        tags_np = np.empty((C, L, 2, 2), dtype=np.int64)
        # Vectorized expected rates for all [C, H, 2(k), 2(b), 2(y)]
        bit0 = (s & 1)  # [C, H, 2]
        bit1 = ((s >> 1) & 1)  # [C, H, 2]
        bits_ckb = np.stack([bit0, bit1], axis=2)  # [C, H, 2(k), 2(b)]
        expected_y = bits_ckb ^ v[:, :, None, None]  # [C, H, 2, 2]
        rates = np.empty((C, H, 2, 2, 2), dtype=np.float64)
        rates[..., 0] = np.where(expected_y == 0, lam * 0.84, lam * 0.16)
        rates[..., 1] = np.where(expected_y == 1, lam * 0.84, lam * 0.16)
        tags_np = rng.poisson(rates).reshape(C, L, 2, 2).astype(np.int64)

        # Build discordant cell mask.
        disc_mask = np.zeros(N, dtype=bool)
        for c in range(C):
            for h in range(H):
                if disc_packets[c, h]:
                    ids = pairs_np[c, 2 * h : 2 * h + 2, :].reshape(4)
                    disc_mask[ids] = True

        assay = {
            "counts": torch.from_numpy(counts_np),
            "depth": torch.from_numpy(depth_np),
            "ambient": torch.from_numpy(ambient_np),
            "spike": torch.from_numpy(spike_np),
            "exposure": float(exposure),
            "paths": torch.from_numpy(paths_np),
            "pairs": torch.from_numpy(pairs_np),
            "band": torch.from_numpy(band_np),
            "tags": torch.from_numpy(tags_np),
        }

        truth = {
            "l_cell": l_cell,
            "r_cell": r_cell,
            "k_cell": k_cell,
            "f_cell": f_cell,
            "P": P,
            "unmeas_mask": unmeas_mask,
            "disc_mask": disc_mask,
            "bnd_mask": bnd_mask,
            "N": N,
            "B": B,
            "L": L,
            "C": C,
        }

        return {
            "panel_seed": panel_seed,
            "genes": genes,
            "assay": assay,
            "truth": truth,
        }

    raise RuntimeError(f"Failed to generate nonempty field for {regime_name}[{field_idx}]")
