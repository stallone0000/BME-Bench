"""Independent hidden regime definitions, physics simulator, and replay builders."""
import math
import pathlib
import numpy as np

GEOM_PATH = pathlib.Path(__file__).resolve().parent / "geometry.csv"
_GEOM_CACHE = None


def load_geometry():
    global _GEOM_CACHE
    if _GEOM_CACHE is None:
        data = np.loadtxt(GEOM_PATH, delimiter=",")
        _GEOM_CACHE = (
            data[:, :2].astype(np.float64),
            data[:, 2].astype(np.int64),
        )
    return _GEOM_CACHE


def phi(v: np.ndarray) -> np.ndarray:
    return np.stack(
        [np.ones_like(v), np.sin(6.0 * v), np.cos(6.0 * v), np.sin(12.0 * v)],
        axis=-1,
    )


def apply_shear(xy: np.ndarray, theta: np.ndarray) -> np.ndarray:
    x = xy[:, 0]
    y = xy[:, 1]
    xp = x + phi(y) @ theta[0]
    yp = y + phi(xp) @ theta[1]
    return np.stack([xp, yp], axis=-1)


def illum_fraction(Y: np.ndarray, P: np.ndarray, w: float) -> np.ndarray:
    d2 = np.sum((Y - P) ** 2, axis=-1)
    return 0.15 + 0.85 * np.exp(-d2 / (2.0 * (w ** 2)))


def contact_loss(F: np.ndarray, R: np.ndarray) -> float:
    q = len(R)

    def top8(coords: np.ndarray) -> np.ndarray:
        diff = coords[:, None, :] - coords[None, :, :]
        d2 = np.sum(diff * diff, axis=-1)
        np.fill_diagonal(d2, np.inf)
        # stable sort breaks exact ties by smaller query index
        return np.argsort(d2, axis=1, kind="stable")[:, :8]

    df = top8(F)
    dr = top8(R)
    matches = 0
    for i in range(q):
        matches += len(set(df[i].tolist()).intersection(dr[i].tolist()))
    return float(1.0 - matches / (8.0 * q))


def make_mix(n: int, pair_frac: float, p_lo: float, p_hi: float, rng: np.random.Generator) -> np.ndarray:
    mat = np.eye(n, dtype=np.float64)
    perm = rng.permutation(n)
    n_pairs = min(int(round((n * pair_frac) / 2.0)), n // 2)
    for k in range(n_pairs):
        i = int(perm[2 * k])
        j = int(perm[2 * k + 1])
        p = float(rng.uniform(p_lo, p_hi))
        mat[i, i] = 1.0 - p
        mat[j, j] = 1.0 - p
        mat[i, j] = p
        mat[j, i] = p
    return mat


def draw_capture(meta: dict, Y: np.ndarray, V: np.ndarray, L: np.ndarray, rng: np.random.Generator, previous=None):
    q = len(Y)
    e = meta["efficiency"] * V * L
    diff = Y[:, None, :] - Y[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    S = meta["rate"] * (e[:, None] * e[None, :]) * np.exp(-d2 / (2.0 * (meta["radius"] ** 2)))
    np.fill_diagonal(S, 0.0)
    T = meta["mix"]
    memory = S if previous is None else S + meta["carry"] * previous
    lam = meta["ambient"] + T @ memory @ T.T
    phase = 2 * np.pi / meta["period"] * (Y * meta["axis"]).sum(1)
    fringe = T @ np.column_stack([np.cos(phase), np.sin(phase)])
    fringe += rng.normal(0, meta["scatter"], size=(q, 2))
    n_bins = int(meta["bins"])
    prob = np.clip(-np.expm1(-lam / float(n_bins)), 0.0, 1.0)
    iu = np.triu_indices(q, 1)
    c_upper = rng.binomial(n_bins, prob[iu]).astype(np.int64)
    count = np.zeros((q, q), dtype=np.int64)
    count[iu] = c_upper
    count[iu[1], iu[0]] = c_upper
    return {
        "count": count,
        "fringe": fringe.astype(np.float64),
        "axis": meta["axis"].astype(np.float64).copy(),
        **{k: np.array(meta[k], dtype=np.float64) for k in ("carry", "scatter", "period")},
        "bins": np.array(n_bins, dtype=np.int64),
        "efficiency": meta["efficiency"].astype(np.float64).copy(),
        "rate": np.array(meta["rate"], dtype=np.float64),
        "ambient": np.array(meta["ambient"], dtype=np.float64),
        "radius": np.array(meta["radius"], dtype=np.float64),
        "mix": meta["mix"].astype(np.float64).copy(),
        "scan": meta["scan"].astype(np.float64).copy(),
        "slip": np.array(meta["slip"], dtype=np.float64),
        "recoil": np.array(meta["recoil"], dtype=np.float64),
    }, memory


def evaluate_section(P8: np.ndarray, P5: np.ndarray, P2: np.ndarray, F: np.ndarray, latent: dict) -> dict:
    A = illum_fraction(latent["R"], P8, float(latent["focus"]))
    return {
        "illumination_loss": float(np.mean(1.0 - A)),
        "broad_tracking": float(np.linalg.norm(P5 - latent["B"], axis=1).mean()),
        "recoil_tracking": float(np.linalg.norm(P2 - latent["C"], axis=1).mean()),
        "reference_localization": float(np.linalg.norm(F - latent["R"], axis=1).mean()),
        "contact_loss": float(contact_loss(F, latent["R"])),
    }


# Six distinct adversarial biomedical/physical regimes calibrated independently from CONTRACT.md
PROFILES = [
    (
        "R1_anisotropic_tag_void",
        dict(
            recoil_class="low",
            M_lo=74, M_hi=88, Q_lo=106, Q_hi=118, G_lo=104, G_hi=122,
            geom_scale=(0.92, 1.12), target_rad=(0.38, 0.43),
            tag_loss="void", tag_strength=1.20,
            drop_anchor_kinds=2, n_lanes=5, drop_anchor_lane=True,
            warp_aspect=(1.75, 2.25), scale0=(0.24, 0.28), scale1=(0.065, 0.085),
            amp0=(0.88, 1.04), amp1=(0.48, 0.60), amp_kind=(0.55, 0.75), amp_lane=(0.45, 0.65),
            noise=(0.64, 0.76), read=(0.24, 0.30),
            panel_pair_frac=0.45, panel_mix_p=(0.14, 0.26),
            slip=(0.032, 0.039), recoil=(1.05, 1.25), focus=(0.036, 0.040), drive=(0.048, 0.062),
            eff1=(0.80, 1.25), eff2=(0.80, 1.25),
            cap1_pair_frac=0.45, cap1_mix_p=(0.14, 0.26),
            cap2_pair_frac=0.45, cap2_mix_p=(0.14, 0.26),
            bins1=(240, 320), bins2=(240, 320),
            rate1=(155.0, 200.0), rate2=(430.0, 540.0),
            amb1=(0.12, 0.18), amb2=(0.10, 0.16),
            rad1=(0.145, 0.165), rad2=(0.105, 0.120),
        ),
    ),
    (
        "R2_heavy_barcode_spill",
        dict(
            recoil_class="low",
            M_lo=74, M_hi=88, Q_lo=106, Q_hi=118, G_lo=104, G_hi=122,
            geom_scale=(0.94, 1.08), target_rad=(0.38, 0.43),
            tag_loss="gradient", tag_strength=1.05,
            drop_anchor_kinds=2, n_lanes=5, drop_anchor_lane=False,
            warp_aspect=(1.20, 1.60), scale0=(0.24, 0.28), scale1=(0.065, 0.085),
            amp0=(0.88, 1.04), amp1=(0.48, 0.60), amp_kind=(0.50, 0.70), amp_lane=(0.40, 0.60),
            noise=(0.58, 0.70), read=(0.27, 0.35),
            panel_pair_frac=0.78, panel_mix_p=(0.25, 0.35),
            slip=(0.032, 0.039), recoil=(1.05, 1.25), focus=(0.036, 0.040), drive=(0.048, 0.062),
            eff1=(0.80, 1.25), eff2=(0.80, 1.25),
            cap1_pair_frac=0.78, cap1_mix_p=(0.25, 0.35),
            cap2_pair_frac=0.70, cap2_mix_p=(0.24, 0.34),
            bins1=(260, 340), bins2=(320, 420),
            rate1=(245.0, 315.0), rate2=(760.0, 940.0),
            amb1=(0.14, 0.20), amb2=(0.12, 0.18),
            rad1=(0.145, 0.165), rad2=(0.115, 0.130),
        ),
    ),
    (
        "R3_confounded_class_lane",
        dict(
            recoil_class="low",
            M_lo=72, M_hi=86, Q_lo=108, Q_hi=120, G_lo=104, G_hi=122,
            geom_scale=(0.90, 1.12), target_rad=(0.38, 0.43),
            tag_loss="gradient", tag_strength=1.20,
            drop_anchor_kinds=3, n_lanes=6, drop_anchor_lane=True,
            warp_aspect=(1.30, 1.80), scale0=(0.25, 0.30), scale1=(0.060, 0.075),
            amp0=(0.88, 1.04), amp1=(0.48, 0.60), amp_kind=(0.85, 1.15), amp_lane=(0.80, 1.10),
            noise=(0.63, 0.75), read=(0.23, 0.29),
            panel_pair_frac=0.50, panel_mix_p=(0.16, 0.28),
            slip=(0.032, 0.039), recoil=(1.05, 1.25), focus=(0.036, 0.040), drive=(0.048, 0.062),
            eff1=(0.80, 1.25), eff2=(0.80, 1.25),
            cap1_pair_frac=0.50, cap1_mix_p=(0.16, 0.28),
            cap2_pair_frac=0.50, cap2_mix_p=(0.16, 0.28),
            bins1=(240, 320), bins2=(240, 320),
            rate1=(145.0, 190.0), rate2=(335.0, 425.0),
            amb1=(0.12, 0.18), amb2=(0.10, 0.16),
            rad1=(0.145, 0.165), rad2=(0.105, 0.120),
        ),
    ),
    (
        "R4_saturated_ambient_skew",
        dict(
            recoil_class="low",
            M_lo=76, M_hi=92, Q_lo=104, Q_hi=116, G_lo=100, G_hi=118,
            geom_scale=(0.94, 1.08), target_rad=(0.38, 0.43),
            tag_loss="void", tag_strength=1.05,
            drop_anchor_kinds=2, n_lanes=5, drop_anchor_lane=False,
            warp_aspect=(1.20, 1.70), scale0=(0.24, 0.28), scale1=(0.065, 0.085),
            amp0=(0.88, 1.04), amp1=(0.48, 0.60), amp_kind=(0.55, 0.75), amp_lane=(0.45, 0.65),
            noise=(0.66, 0.78), read=(0.25, 0.31),
            panel_pair_frac=0.50, panel_mix_p=(0.15, 0.28),
            slip=(0.032, 0.039), recoil=(1.05, 1.25), focus=(0.036, 0.040), drive=(0.040, 0.056),
            eff1=(0.65, 1.40), eff2=(0.65, 1.40),
            cap1_pair_frac=0.50, cap1_mix_p=(0.15, 0.28),
            cap2_pair_frac=0.50, cap2_mix_p=(0.15, 0.28),
            bins1=(80, 110), bins2=(85, 115),
            rate1=(155.0, 205.0), rate2=(380.0, 490.0),
            amb1=(0.35, 0.55), amb2=(0.28, 0.45),
            rad1=(0.150, 0.170), rad2=(0.110, 0.125),
        ),
    ),
    (
        "R5_high_recoil_shear",
        dict(
            recoil_class="high",
            M_lo=74, M_hi=88, Q_lo=106, Q_hi=118, G_lo=104, G_hi=122,
            geom_scale=(0.94, 1.08), target_rad=(0.38, 0.43),
            tag_loss="gradient", tag_strength=1.05,
            drop_anchor_kinds=2, n_lanes=5, drop_anchor_lane=True,
            warp_aspect=(1.30, 1.80), scale0=(0.24, 0.28), scale1=(0.065, 0.085),
            amp0=(0.88, 1.04), amp1=(0.48, 0.60), amp_kind=(0.55, 0.75), amp_lane=(0.45, 0.65),
            noise=(0.63, 0.75), read=(0.24, 0.30),
            panel_pair_frac=0.50, panel_mix_p=(0.15, 0.28),
            slip=(0.037, 0.042), recoil=(1.55, 1.75), focus=(0.035, 0.039), drive=(0.060, 0.070),
            eff1=(0.80, 1.25), eff2=(0.80, 1.25),
            cap1_pair_frac=0.50, cap1_mix_p=(0.15, 0.28),
            cap2_pair_frac=0.50, cap2_mix_p=(0.15, 0.28),
            bins1=(280, 360), bins2=(380, 480),
            rate1=(200.0, 260.0), rate2=(1020.0, 1260.0),
            amb1=(0.12, 0.18), amb2=(0.10, 0.16),
            rad1=(0.155, 0.175), rad2=(0.125, 0.140),
        ),
    ),
    (
        "R6_coupled_depletion_recoil",
        dict(
            recoil_class="high",
            M_lo=74, M_hi=88, Q_lo=106, Q_hi=120, G_lo=104, G_hi=124,
            geom_scale=(0.92, 1.10), target_rad=(0.38, 0.43),
            tag_loss="void", tag_strength=1.15,
            drop_anchor_kinds=2, n_lanes=5, drop_anchor_lane=True,
            warp_aspect=(1.40, 1.90), scale0=(0.24, 0.28), scale1=(0.065, 0.085),
            amp0=(0.88, 1.04), amp1=(0.48, 0.60), amp_kind=(0.60, 0.80), amp_lane=(0.50, 0.70),
            noise=(0.62, 0.74), read=(0.25, 0.32),
            panel_pair_frac=0.65, panel_mix_p=(0.20, 0.32),
            slip=(0.037, 0.042), recoil=(1.55, 1.75), focus=(0.035, 0.039), drive=(0.056, 0.068),
            eff1=(0.75, 1.30), eff2=(0.75, 1.30),
            cap1_pair_frac=0.65, cap1_mix_p=(0.20, 0.32),
            cap2_pair_frac=0.65, cap2_mix_p=(0.20, 0.32),
            bins1=(260, 340), bins2=(380, 480),
            rate1=(245.0, 315.0), rate2=(1080.0, 1320.0),
            amb1=(0.14, 0.22), amb2=(0.12, 0.18),
            rad1=(0.155, 0.175), rad2=(0.125, 0.140),
        ),
    ),
]


# Stratified acquisition programs. Each pair alternates profiles, so the
# presence of a stress condition does not depend on random profile draws.
HIDDEN_REGIMES = [
    ("R1_tag_deficit", (0, 2)),
    ("R2_barcode_spill", (1,)),
    ("R3_saturation", (3,)),
    ("R4_large_recoil", (4, 5)),
]


def sample_section(cfg: dict, section_seed: int) -> tuple[dict, dict]:
    geom_xy, geom_kind = load_geometry()
    rng = np.random.default_rng(section_seed)

    M = int(rng.integers(cfg["M_lo"], cfg["M_hi"] + 1))
    Q = int(rng.integers(cfg["Q_lo"], cfg["Q_hi"] + 1))
    G = int(rng.integers(cfg["G_lo"], cfg["G_hi"] + 1))
    N = M + Q
    assert 72 <= M <= 92 and 104 <= Q <= 120 and 100 <= G <= 124

    idx = rng.choice(len(geom_xy), size=N, replace=False)
    xy = geom_xy[idx].copy()
    kind = geom_kind[idx].copy()

    ang = float(rng.uniform(0.0, 2.0 * np.pi))
    c, s = math.cos(ang), math.sin(ang)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    scale_x = float(rng.uniform(*cfg["geom_scale"]))
    scale_y = float(rng.uniform(*cfg["geom_scale"]))
    xy = (xy @ rot.T) * np.array([scale_x, scale_y], dtype=np.float64)
    xy = xy - xy.mean(axis=0, keepdims=True)
    max_r = float(np.abs(xy).max())
    target_rad = float(rng.uniform(*cfg["target_rad"]))
    if max_r > 0.0:
        xy = xy * (target_rad / max_r)
    xy = xy + rng.uniform(-0.04, 0.04, size=(1, 2))

    mode = cfg["tag_loss"]
    if mode == "gradient":
        u = rng.normal(size=2)
        u /= np.linalg.norm(u)
        proj = xy @ u
        logits = cfg["tag_strength"] * (proj / (float(proj.std()) + 1e-6))
    elif mode == "void":
        center = rng.uniform(-0.22, 0.22, size=(1, 2))
        dist = np.linalg.norm(xy - center, axis=1)
        logits = cfg["tag_strength"] * ((dist - float(np.median(dist))) / (float(dist.std()) + 1e-6))
    else:
        logits = np.zeros(N, dtype=np.float64)

    probs = 1.0 / (1.0 + np.exp(-logits))
    drop_k = int(cfg.get("drop_anchor_kinds", 0))
    if drop_k > 0:
        uniq, cnts = np.unique(kind, return_counts=True)
        cands = uniq[(cnts >= 3) & (cnts <= 14)]
        if len(cands) > 0:
            dropped = rng.choice(cands, size=min(drop_k, len(cands)), replace=False)
            for dk in dropped:
                probs[kind == dk] = 0.0
    if probs.sum() <= 0.0 or np.count_nonzero(probs > 0.0) < M:
        probs = np.ones(N, dtype=np.float64)
    probs = probs / probs.sum()

    anchor_idx = rng.choice(N, size=M, replace=False, p=probs)
    is_anchor = np.zeros(N, dtype=bool)
    is_anchor[anchor_idx] = True
    query_idx = np.where(~is_anchor)[0]
    rng.shuffle(anchor_idx)
    rng.shuffle(query_idx)
    order = np.concatenate([anchor_idx, query_idx])
    Z = xy[order]
    kind = kind[order].astype(np.int64)

    n_lanes = int(cfg.get("n_lanes", 5))
    lane = rng.integers(0, n_lanes, size=N, dtype=np.int64)
    if cfg.get("drop_anchor_lane", False):
        lane[:M] = rng.integers(0, n_lanes - 1, size=M, dtype=np.int64)

    anchor = Z[:M].copy()
    R = Z[M:].copy()

    ang_w = float(rng.uniform(0.0, np.pi))
    cw, sw = math.cos(ang_w), math.sin(ang_w)
    rw = np.array([[cw, -sw], [sw, cw]], dtype=np.float64)
    aspect = float(rng.uniform(*cfg["warp_aspect"]))
    warp = rw @ np.diag([math.sqrt(aspect), 1.0 / math.sqrt(aspect)]) @ rw.T

    scales = np.array(
        [rng.uniform(*cfg["scale0"]), rng.uniform(*cfg["scale1"])],
        dtype=np.float64,
    )
    amp = np.array(
        [
            rng.uniform(*cfg["amp0"]),
            rng.uniform(*cfg["amp1"]),
            rng.uniform(*cfg["amp_kind"]),
            rng.uniform(*cfg["amp_lane"]),
        ],
        dtype=np.float64,
    )
    noise = rng.uniform(*cfg["noise"], size=N).astype(np.float64)
    read = rng.uniform(*cfg["read"], size=N).astype(np.float64)
    mix_panel = make_mix(N, cfg["panel_pair_frac"], *cfg["panel_mix_p"], rng)

    Zw = Z @ warp
    diff = Zw[:, None, :] - Zw[None, :, :]
    h2 = np.sum(diff * diff, axis=-1)
    K = (
        (amp[0] ** 2) * np.exp(-h2 / (2.0 * (scales[0] ** 2)))
        + (amp[1] ** 2) * np.exp(-h2 / (2.0 * (scales[1] ** 2)))
        + (amp[2] ** 2) * (kind[:, None] == kind[None, :]).astype(np.float64)
        + (amp[3] ** 2) * (lane[:, None] == lane[None, :]).astype(np.float64)
        + np.diag(noise ** 2)
    )
    L_K = np.linalg.cholesky(K)
    X = L_K @ rng.normal(size=(N, G))
    x = mix_panel @ X + rng.normal(size=(N, G)) * read[:, None]

    sigma = float(rng.uniform(*cfg["slip"]))
    recoil = float(rng.uniform(*cfg["recoil"]))
    focus = float(rng.uniform(*cfg["focus"]))
    drive = float(rng.uniform(*cfg["drive"]))
    assert 0.04 <= drive <= 0.07

    is_high_recoil = (math.sqrt(2.0) * recoil * sigma) > (2.0 * focus)
    expected_high = cfg["recoil_class"] == "high"
    assert is_high_recoil == expected_high, (
        f"Recoil regime mismatch: sqrt(2)*{recoil}*{sigma} vs 2*{focus} (expected high={expected_high})"
    )

    for _ in range(200):
        U = rng.normal(0.0, sigma, size=(Q, 2))
        theta1 = rng.uniform(-drive, drive, size=(2, 4))
        theta2 = rng.uniform(-drive, drive, size=(2, 4))
        theta3 = rng.uniform(-drive, drive, size=(2, 4))
        W = rng.normal(0.0, 0.032, size=(Q, 2))
        B = apply_shear(R + U, theta1)
        C = apply_shear(R - recoil * U + W, theta2)
        D = apply_shear(R + 0.4 * U - 1.25 * W, theta3)
        if np.abs(B).max() <= 0.94 and max(np.abs(C).max(), np.abs(D).max()) <= 0.94:
            break
    else:
        raise RuntimeError("Failed to generate in-bounds displaced positions B, C")

    assert np.abs(anchor).max() <= 1.0 and np.abs(R).max() <= 1.0
    assert np.abs(B).max() <= 1.0 and np.abs(C).max() <= 1.0

    grid = np.linspace(-0.6, 0.6, 24, dtype=np.float64)
    Phi_grid = phi(grid)
    scan1 = (
        np.stack([Phi_grid @ theta1[0], Phi_grid @ theta1[1]], axis=-1)
        + rng.normal(0.0, 0.004, size=(24, 2))
    )
    scan2 = (
        np.stack([Phi_grid @ theta2[0], Phi_grid @ theta2[1]], axis=-1)
        + rng.normal(0.0, 0.004, size=(24, 2))
    )

    V = np.exp(rng.normal(0.0, 0.28, size=Q))

    eff1 = rng.uniform(*cfg["eff1"], size=Q).astype(np.float64)
    eff2 = rng.uniform(*cfg["eff2"], size=Q).astype(np.float64)
    mix1 = make_mix(Q, cfg["cap1_pair_frac"], *cfg["cap1_mix_p"], rng)
    mix2 = make_mix(Q, cfg["cap2_pair_frac"], *cfg["cap2_mix_p"], rng)

    bins1 = int(rng.integers(cfg["bins1"][0], cfg["bins1"][1] + 1))
    bins2 = int(rng.integers(cfg["bins2"][0], cfg["bins2"][1] + 1))
    rate1 = float(rng.uniform(*cfg["rate1"]))
    rate2 = float(rng.uniform(*cfg["rate2"]))
    amb1 = float(rng.uniform(*cfg["amb1"]))
    amb2 = float(rng.uniform(*cfg["amb2"]))
    rad1 = float(rng.uniform(*cfg["rad1"]))
    rad2 = float(rng.uniform(*cfg["rad2"]))

    init_seed = int(rng.integers(1, 2**31 - 1))

    section = {
        "anchor": anchor,
        "x": x,
        "kind": kind,
        "lane": lane,
        "noise": noise,
        "amp": amp,
        "scales": scales,
        "warp": warp,
        "mix": mix_panel,
        "read": read,
        "focus": np.array(focus, dtype=np.float64),
        "seed": np.array(init_seed, dtype=np.int64),
    }
    latent = {
        "R": R,
        "B": B,
        "C": C,
        "D": D,
        "U": U,
        "theta1": theta1,
        "theta2": theta2,
        "V": V,
        "sigma": sigma,
        "recoil": recoil,
        "focus": focus,
        "is_high_recoil": is_high_recoil,
        "broad_meta": {
            "bins": bins1,
            "efficiency": eff1,
            "rate": rate1,
            "ambient": amb1,
            "radius": rad1,
            "mix": mix1,
            "scan": scan1,
            "slip": sigma,
            "recoil": recoil,
        },
        "narrow_meta": {
            "bins": bins2,
            "efficiency": eff2,
            "rate": rate2,
            "ambient": amb2,
            "radius": rad2,
            "mix": mix2,
            "scan": scan2,
            "slip": sigma,
            "recoil": recoil,
        },
    }
    latent["recovery_meta"] = dict(
        bins=bins2, efficiency=rng.uniform(*cfg["eff2"],size=Q),
        rate=rate2*1.8, radius=rad2, ambient=amb2,
        mix=make_mix(Q, cfg["cap2_pair_frac"], *cfg["cap2_mix_p"], rng),
        scan=Phi_grid @ theta3.T + rng.normal(0., .004, size=(24,2)),
        slip=sigma, recoil=recoil)
    for name, carry in zip(("broad", "narrow", "recovery"), (0., .24, .34)):
        cap = latent[name + "_meta"]
        angle = rng.uniform(-np.pi, np.pi, size=Q)
        cap.update(carry=carry, axis=np.column_stack((np.cos(angle),np.sin(angle))),
                   period=rng.uniform(.14, .18), scatter=rng.uniform(.12, .16))
    return section, latent


def rename_kind_lane(section: dict) -> dict:
    """Apply a nontrivial one-to-one renaming of kind and lane IDs."""
    out = {k: v.copy() for k, v in section.items()}
    out["kind"] = (10000 - 37 * out["kind"]).astype(np.int64)
    out["lane"] = (-500 + 19 * out["lane"]).astype(np.int64)
    return out


def reverse_section_and_captures(section: dict, broad: dict, narrow: dict, recovery: dict):
    """Independently reverse anchor order and query order with matching permutations."""
    M = len(section["anchor"])
    N = len(section["x"])
    Q = N - M
    a_perm = np.arange(M - 1, -1, -1, dtype=np.int64)
    q_perm = np.arange(Q - 1, -1, -1, dtype=np.int64)
    n_perm = np.concatenate([a_perm, M + q_perm])

    sec_rev = {
        "anchor": section["anchor"][a_perm].copy(),
        "x": section["x"][n_perm].copy(),
        "kind": section["kind"][n_perm].copy(),
        "lane": section["lane"][n_perm].copy(),
        "noise": section["noise"][n_perm].copy(),
        "amp": section["amp"].copy(),
        "scales": section["scales"].copy(),
        "warp": section["warp"].copy(),
        "mix": section["mix"][np.ix_(n_perm, n_perm)].copy(),
        "read": section["read"][n_perm].copy(),
        "focus": section["focus"].copy(),
        "seed": section["seed"].copy(),
    }

    def perm_cap(cap: dict) -> dict:
        return {
            "axis": cap["axis"][q_perm].copy(),
            "fringe": cap["fringe"][q_perm].copy(),
            **{k: cap[k].copy() for k in ("period", "scatter", "carry")},
            "count": cap["count"][np.ix_(q_perm, q_perm)].copy(),
            "bins": cap["bins"].copy(),
            "efficiency": cap["efficiency"][q_perm].copy(),
            "rate": cap["rate"].copy(),
            "ambient": cap["ambient"].copy(),
            "radius": cap["radius"].copy(),
            "mix": cap["mix"][np.ix_(q_perm, q_perm)].copy(),
            "scan": cap["scan"].copy(),
            "slip": cap["slip"].copy(),
            "recoil": cap["recoil"].copy(),
        }

    return sec_rev, perm_cap(broad), perm_cap(narrow), perm_cap(recovery)
