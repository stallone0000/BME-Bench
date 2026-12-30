"""Independent hidden workload generator for BME-238 verification.

Generates six equally weighted instrument regimes (160 cells each; two biological
panels of 80 cells each) strictly adhering to CONTRACT.md.
"""
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn


N_FEAT = 24
T_STEPS = 5
DEGREE = 8
HIST_LEN = 128
AMP_SD = 0.52
HIST_NOISE_SD = 0.006
GROSS_OUTLIER_SD = 0.43
N_GENES = 144
N_PEAKS = 288
CELLS_PER_PANEL = 80


@dataclass(frozen=True)
class PanelSpec:
    regime_id: str
    panel_id: str
    seed: int
    k_s: int
    k_pr: int
    k_pa: int
    sd_rna_range: tuple[float, float]
    sd_atac_range: tuple[float, float]
    p_mon_range: tuple[float, float]
    cp_range: tuple[int, int]
    depth_mean: float
    depth_cv: float
    disp_rna: float
    acc_shift: float
    n_clusters: int
    cR: float
    cA: float
    gR: float
    gA: float
    steps: tuple[int, int, int, int, int]


REGIME_NAMES = [
    "R1_balanced",
    "R2_asymmetric_rna_noisy",
    "R3_asymmetric_atac_noisy",
    "R4_shared_heavy",
    "R5_private_heavy",
    "R6_simultaneous_stress",
]


PANEL_SPECS: list[PanelSpec] = [
    # Regime 1: Balanced precision & balanced modes
    PanelSpec(
        regime_id="R1_balanced",
        panel_id="R1_P1",
        seed=238101,
        k_s=3, k_pr=1, k_pa=2,
        sd_rna_range=(0.017, 0.021), sd_atac_range=(0.017, 0.021),
        p_mon_range=(0.045, 0.055), cp_range=(36, 64),
        depth_mean=2500.0, depth_cv=0.25, disp_rna=8.0, acc_shift=0.0, n_clusters=4,
        cR=0.30, cA=0.28, gR=0.8, gA=0.8,
        steps=(520, 290, 135, 42, 6),
    ),
    PanelSpec(
        regime_id="R1_balanced",
        panel_id="R1_P2",
        seed=238102,
        k_s=3, k_pr=2, k_pa=1,
        sd_rna_range=(0.017, 0.021), sd_atac_range=(0.017, 0.021),
        p_mon_range=(0.045, 0.055), cp_range=(38, 66),
        depth_mean=4800.0, depth_cv=0.20, disp_rna=12.0, acc_shift=0.25, n_clusters=5,
        cR=-0.32, cA=0.26, gR=-0.8, gA=0.8,
        steps=(440, 240, 110, 34, 4),
    ),
    # Regime 2: Asymmetric readout precision (RNA noisy, ATAC precise)
    PanelSpec(
        regime_id="R2_asymmetric_rna_noisy",
        panel_id="R2_P1",
        seed=238201,
        k_s=3, k_pr=2, k_pa=1,
        sd_rna_range=(0.024, 0.029), sd_atac_range=(0.016, 0.019),
        p_mon_range=(0.048, 0.060), cp_range=(34, 68),
        depth_mean=1200.0, depth_cv=0.30, disp_rna=5.0, acc_shift=-0.25, n_clusters=3,
        cR=0.34, cA=-0.24, gR=0.8, gA=-0.8,
        steps=(600, 330, 155, 48, 8),
    ),
    PanelSpec(
        regime_id="R2_asymmetric_rna_noisy",
        panel_id="R2_P2",
        seed=238202,
        k_s=3, k_pr=1, k_pa=2,
        sd_rna_range=(0.024, 0.029), sd_atac_range=(0.016, 0.019),
        p_mon_range=(0.048, 0.060), cp_range=(36, 70),
        depth_mean=3200.0, depth_cv=0.25, disp_rna=9.0, acc_shift=0.10, n_clusters=6,
        cR=-0.22, cA=-0.36, gR=-0.8, gA=-0.8,
        steps=(340, 195, 92, 30, 3),
    ),
    # Regime 3: Asymmetric readout precision (ATAC noisy, RNA precise)
    PanelSpec(
        regime_id="R3_asymmetric_atac_noisy",
        panel_id="R3_P1",
        seed=238301,
        k_s=3, k_pr=1, k_pa=2,
        sd_rna_range=(0.016, 0.019), sd_atac_range=(0.024, 0.029),
        p_mon_range=(0.048, 0.060), cp_range=(34, 68),
        depth_mean=5500.0, depth_cv=0.22, disp_rna=14.0, acc_shift=-0.30, n_clusters=4,
        cR=0.32, cA=0.36, gR=0.8, gA=0.8,
        steps=(560, 310, 145, 45, 5),
    ),
    PanelSpec(
        regime_id="R3_asymmetric_atac_noisy",
        panel_id="R3_P2",
        seed=238302,
        k_s=3, k_pr=2, k_pa=1,
        sd_rna_range=(0.016, 0.019), sd_atac_range=(0.024, 0.029),
        p_mon_range=(0.048, 0.060), cp_range=(36, 70),
        depth_mean=1400.0, depth_cv=0.28, disp_rna=6.0, acc_shift=0.30, n_clusters=5,
        cR=-0.35, cA=0.22, gR=-0.8, gA=0.8,
        steps=(380, 215, 100, 32, 2),
    ),
    # Regime 4: Shared-heavy drift
    PanelSpec(
        regime_id="R4_shared_heavy",
        panel_id="R4_P1",
        seed=238401,
        k_s=4, k_pr=1, k_pa=1,
        sd_rna_range=(0.018, 0.023), sd_atac_range=(0.018, 0.023),
        p_mon_range=(0.050, 0.060), cp_range=(40, 72),
        depth_mean=2800.0, depth_cv=0.25, disp_rna=8.5, acc_shift=-0.10, n_clusters=4,
        cR=0.40, cA=0.30, gR=0.8, gA=-0.8,
        steps=(480, 270, 125, 38, 5),
    ),
    PanelSpec(
        regime_id="R4_shared_heavy",
        panel_id="R4_P2",
        seed=238402,
        k_s=4, k_pr=2, k_pa=1,
        sd_rna_range=(0.018, 0.023), sd_atac_range=(0.018, 0.023),
        p_mon_range=(0.050, 0.060), cp_range=(42, 74),
        depth_mean=1600.0, depth_cv=0.30, disp_rna=6.5, acc_shift=0.20, n_clusters=6,
        cR=-0.30, cA=-0.40, gR=-0.8, gA=-0.8,
        steps=(640, 360, 170, 52, 7),
    ),
    # Regime 5: Private-heavy drift
    PanelSpec(
        regime_id="R5_private_heavy",
        panel_id="R5_P1",
        seed=238501,
        k_s=2, k_pr=2, k_pa=2,
        sd_rna_range=(0.018, 0.023), sd_atac_range=(0.018, 0.023),
        p_mon_range=(0.050, 0.060), cp_range=(40, 72),
        depth_mean=4200.0, depth_cv=0.22, disp_rna=10.0, acc_shift=-0.20, n_clusters=3,
        cR=0.28, cA=-0.38, gR=0.8, gA=-0.8,
        steps=(300, 175, 85, 25, 3),
    ),
    PanelSpec(
        regime_id="R5_private_heavy",
        panel_id="R5_P2",
        seed=238502,
        k_s=2, k_pr=2, k_pa=2,
        sd_rna_range=(0.018, 0.023), sd_atac_range=(0.018, 0.023),
        p_mon_range=(0.050, 0.060), cp_range=(42, 74),
        depth_mean=2200.0, depth_cv=0.28, disp_rna=7.5, acc_shift=0.15, n_clusters=5,
        cR=-0.42, cA=0.15, gR=-0.8, gA=0.8,
        steps=(500, 280, 130, 40, 6),
    ),
    # Regime 6: Simultaneous stress (high noise, high outlier rate, late changepoint, 7 modes, strong coupling)
    PanelSpec(
        regime_id="R6_simultaneous_stress",
        panel_id="R6_P1",
        seed=238601,
        k_s=4, k_pr=1, k_pa=2,
        sd_rna_range=(0.023, 0.029), sd_atac_range=(0.023, 0.029),
        p_mon_range=(0.062, 0.075), cp_range=(56, 80),
        depth_mean=1000.0, depth_cv=0.35, disp_rna=4.5, acc_shift=-0.35, n_clusters=5,
        cR=0.45, cA=-0.34, gR=0.8, gA=0.8,
        steps=(680, 380, 175, 55, 9),
    ),
    PanelSpec(
        regime_id="R6_simultaneous_stress",
        panel_id="R6_P2",
        seed=238602,
        k_s=3, k_pr=2, k_pa=2,
        sd_rna_range=(0.023, 0.029), sd_atac_range=(0.023, 0.029),
        p_mon_range=(0.062, 0.075), cp_range=(58, 80),
        depth_mean=3600.0, depth_cv=0.25, disp_rna=9.0, acc_shift=0.35, n_clusters=6,
        cR=-0.34, cA=0.45, gR=-0.8, gA=-0.8,
        steps=(460, 255, 118, 36, 4),
    ),
]


def _haar_orthonormal(rng: np.random.Generator, n: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    return q * d[None, :]


def _make_pair_64(rng: np.random.Generator, target_dot: float) -> tuple[np.ndarray, np.ndarray]:
    u = rng.standard_normal(64)
    u = u / np.linalg.norm(u)
    v = rng.standard_normal(64)
    v = v - np.dot(u, v) * u
    v = v / np.linalg.norm(v)
    alpha = rng.uniform(0.6, 1.5)
    beta = rng.uniform(0.3, 1.2)
    w1 = alpha * u
    w2 = (target_dot / alpha) * u + beta * v
    return w1, w2


def make_block_weights(rng: np.random.Generator, cR: float, cA: float, gR: float, gA: float) -> dict[str, torch.Tensor]:
    wqr, wka = _make_pair_64(rng, cR * 8.0)
    wqa, wkr = _make_pair_64(rng, cA * 8.0)
    wtr, wva = _make_pair_64(rng, gR)
    wta, wvr = _make_pair_64(rng, gA)
    return {
        "q_rna.weight": torch.from_numpy(wqr[:, None].copy()),
        "k_atac.weight": torch.from_numpy(wka[:, None].copy()),
        "q_atac.weight": torch.from_numpy(wqa[:, None].copy()),
        "k_rna.weight": torch.from_numpy(wkr[:, None].copy()),
        "trans_rna.weight": torch.from_numpy(wtr[None, :].copy()),
        "v_atac.weight": torch.from_numpy(wva[:, None].copy()),
        "trans_atac.weight": torch.from_numpy(wta[None, :].copy()),
        "v_rna.weight": torch.from_numpy(wvr[:, None].copy()),
    }


def load_block_weights(block, state: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        block.q_rna.weight.copy_(state["q_rna.weight"])
        block.k_atac.weight.copy_(state["k_atac.weight"])
        block.q_atac.weight.copy_(state["q_atac.weight"])
        block.k_rna.weight.copy_(state["k_rna.weight"])
        block.trans_rna.weight.copy_(state["trans_rna.weight"])
        block.v_atac.weight.copy_(state["v_atac.weight"])
        block.trans_atac.weight.copy_(state["trans_atac.weight"])
        block.v_rna.weight.copy_(state["v_rna.weight"])


class PanelResources:
    """Fixed per-panel diagnostic heads, tied biological model, and block parameters."""

    def __init__(self, spec: PanelSpec, decoder_cls):
        self.spec = spec
        rng = np.random.default_rng(spec.seed)

        # Fixed held-out linear diagnostic heads per CONTRACT.md
        H_R = rng.standard_normal((N_GENES, N_FEAT))
        H_R = H_R / np.linalg.norm(H_R, axis=0, keepdims=True) * (0.7 * np.sqrt(N_GENES / N_FEAT))
        b_R = rng.normal(0.0, 0.4, size=N_GENES)

        H_A = rng.standard_normal((N_PEAKS, N_FEAT))
        H_A = H_A / np.linalg.norm(H_A, axis=0, keepdims=True) * (0.7 * np.sqrt(N_PEAKS / N_FEAT))
        b_A = rng.normal(-2.0, 0.5, size=N_PEAKS)

        self.H_R = H_R
        self.b_R = b_R
        self.H_A = H_A
        self.b_A = b_A
        # Pseudo-inverses for tied encoder embeddings from observed counts & peaks
        self.pinv_R = np.linalg.pinv(H_R)
        self.pinv_A = np.linalg.pinv(H_A)

        head_r = nn.Linear(N_FEAT, N_GENES).double()
        head_a = nn.Linear(N_FEAT, N_PEAKS).double()
        with torch.no_grad():
            head_r.weight.copy_(torch.from_numpy(H_R))
            head_r.bias.copy_(torch.from_numpy(b_R))
            head_a.weight.copy_(torch.from_numpy(H_A))
            head_a.bias.copy_(torch.from_numpy(b_A))
        self.decoder = decoder_cls({"rna": head_r, "atac": head_a})

        # Shared biological latent programs & cell mixture
        n_prog = 8
        self.prog_R = rng.standard_normal((N_FEAT, n_prog)) / np.sqrt(n_prog)
        self.prog_A = rng.standard_normal((N_FEAT, n_prog)) / np.sqrt(n_prog)
        self.cluster_centers = rng.normal(0.0, 1.35, size=(spec.n_clusters, n_prog))
        weights = rng.dirichlet(np.full(spec.n_clusters, 1.5))
        self.cluster_probs = weights

        # Live block weights
        self.block_state = make_block_weights(rng, spec.cR, spec.cA, spec.gR, spec.gA)
        self.steps = torch.tensor(spec.steps, dtype=torch.int64)


def _sample_instrument_setting(rng: np.random.Generator, k_s: int, k_pr: int, k_pa: int):
    qr = _haar_orthonormal(rng, N_FEAT)
    qa = _haar_orthonormal(rng, N_FEAT)
    alphas = rng.uniform(0.35, 0.65, size=k_s)

    U_s = np.zeros((k_s, 2, N_FEAT), dtype=np.float64)
    for j in range(k_s):
        U_s[j, 0] = np.sqrt(alphas[j]) * qr[:, j]
        U_s[j, 1] = np.sqrt(1.0 - alphas[j]) * qa[:, j]

    U_pr = np.zeros((k_pr, 2, N_FEAT), dtype=np.float64)
    for j in range(k_pr):
        U_pr[j, 0] = qr[:, k_s + j]

    U_pa = np.zeros((k_pa, 2, N_FEAT), dtype=np.float64)
    for j in range(k_pa):
        U_pa[j, 1] = qa[:, k_s + j]

    return U_s, U_pr, U_pa


def _draw_offsets(rng: np.random.Generator, U_s, U_pr, U_pa, n: int):
    z_s = rng.normal(0.0, AMP_SD, size=(n, U_s.shape[0]))
    z_pr = rng.normal(0.0, AMP_SD, size=(n, U_pr.shape[0]))
    z_pa = rng.normal(0.0, AMP_SD, size=(n, U_pa.shape[0]))
    S = np.einsum("nk,kmd->nmd", z_s, U_s)
    P = np.einsum("nk,kmd->nmd", z_pr, U_pr) + np.einsum("nk,kmd->nmd", z_pa, U_pa)
    return S, P


def _corrupt_measurements(rng: np.random.Generator, X: np.ndarray, sd_pair: np.ndarray, p_out: float) -> np.ndarray:
    noise = rng.normal(0.0, 1.0, size=X.shape) * sd_pair[None, :, None]
    out_mask = rng.random(X.shape) < p_out
    gross = rng.normal(0.0, GROSS_OUTLIER_SD, size=X.shape) * out_mask
    return X + noise + gross


def generate_cell(panel: PanelResources, cell_idx: int) -> dict:
    """Deterministically generate one complete cell challenge from (panel, cell_idx)."""
    spec = panel.spec
    cell_seed = spec.seed * 1009 + cell_idx * 97 + 17
    rng = np.random.default_rng(cell_seed)

    # 1. Instrument technical control history & monitors
    cp = int(rng.integers(spec.cp_range[0], spec.cp_range[1] + 1))
    U1 = _sample_instrument_setting(rng, spec.k_s, spec.k_pr, spec.k_pa)
    U2 = _sample_instrument_setting(rng, spec.k_s, spec.k_pr, spec.k_pa)

    S1, P1 = _draw_offsets(rng, *U1, cp)
    S2, P2 = _draw_offsets(rng, *U2, HIST_LEN - cp)
    hist_clean = np.concatenate([S1 + P1, S2 + P2], axis=0)  # (128, 2, 24)

    S_cell, P_cell = _draw_offsets(rng, *U2, 1)
    S_cell = S_cell[0]  # (2, 24)
    P_cell = P_cell[0]  # (2, 24)

    sd_rna = float(rng.uniform(*spec.sd_rna_range))
    sd_atac = float(rng.uniform(*spec.sd_atac_range))
    sd_mon = np.array([sd_rna, sd_atac], dtype=np.float64)
    sd_hist = np.array([HIST_NOISE_SD, HIST_NOISE_SD], dtype=np.float64)

    p_mon = float(rng.uniform(*spec.p_mon_range))
    p_hist = p_mon + 0.08

    history = _corrupt_measurements(rng, hist_clean, sd_hist, p_hist)
    mon_clean = np.stack([S_cell + P_cell, S_cell + P_cell], axis=0)  # (2, 2, 24)
    monitors = _corrupt_measurements(rng, mon_clean, sd_mon, p_mon)

    # 2. Biological paired cell: shared latent programs -> overdispersed RNA counts & binary ATAC peaks -> tied embeddings
    cl = int(rng.choice(spec.n_clusters, p=panel.cluster_probs))
    prog = panel.cluster_centers[cl] + rng.normal(0.0, 0.85, size=panel.cluster_centers.shape[1])
    z_lat_R = panel.prog_R @ prog + rng.normal(0.0, 1.0, size=N_FEAT)
    z_lat_A = panel.prog_A @ prog + rng.normal(0.0, 1.0, size=N_FEAT)

    # Overdispersed RNA counts (Negative Binomial via Gamma-Poisson)
    eta_R = panel.H_R @ z_lat_R + panel.b_R
    eta_R_shift = eta_R - eta_R.max()
    probs_R = np.exp(eta_R_shift)
    probs_R /= probs_R.sum()
    depth_scale = rng.lognormal(mean=np.log(spec.depth_mean), sigma=spec.depth_cv)
    mu_R = np.maximum(depth_scale * probs_R, 1e-9)
    gamma_rate = rng.gamma(shape=spec.disp_rna, scale=mu_R / spec.disp_rna)
    counts_R = rng.poisson(gamma_rate)
    s_obs = float(max(1, int(counts_R.sum())))

    # Binary chromatin peak calls
    eta_A = panel.H_A @ z_lat_A + panel.b_A + spec.acc_shift
    p_A = 1.0 / (1.0 + np.exp(-np.clip(eta_A, -30.0, 30.0)))
    peaks_A = rng.binomial(1, p_A).astype(np.float64)

    # Tied encoder embeddings in encoder units (~1.7–2.1 per-coordinate SD)
    y_R = np.log((counts_R + 0.5) / (s_obs + 0.5 * N_GENES)) - panel.b_R
    y_R -= y_R.mean()
    Z_R = panel.pinv_R @ y_R
    # Normalize extreme cell outlier scaling softly while preserving natural embedding variation
    z_r_std = float(np.std(Z_R))
    if z_r_std > 1e-6:
        Z_R = Z_R * (1.85 / max(z_r_std, 0.9))

    p_A0 = 1.0 / (1.0 + np.exp(-(panel.b_A + spec.acc_shift)))
    y_A = (peaks_A - p_A0) / np.maximum(p_A0 * (1.0 - p_A0), 0.08)
    y_A = np.clip(y_A, -6.0, 6.0)
    Z_A = panel.pinv_A @ y_A
    z_a_std = float(np.std(Z_A))
    if z_a_std > 1e-6:
        Z_A = Z_A * (1.85 / max(z_a_std, 0.9))

    # Fixed Gaussian noise draws for diffusion paths
    noise_R = rng.standard_normal(N_FEAT)
    noise_A = rng.standard_normal(N_FEAT)

    return {
        "history": torch.from_numpy(history),
        "monitors": torch.from_numpy(monitors),
        "sd": torch.from_numpy(sd_mon),
        "S_true": torch.from_numpy(S_cell),
        "P_true": torch.from_numpy(P_cell),
        "Z_R": torch.from_numpy(Z_R),
        "Z_A": torch.from_numpy(Z_A),
        "noise_R": torch.from_numpy(noise_R),
        "noise_A": torch.from_numpy(noise_A),
        "s_obs": s_obs,
    }


def make_feasible_W(rng: np.random.Generator, N: int, degree: int) -> torch.Tensor:
    """Build an independently supplied asymmetric feasible W of shape (2, N, N)."""
    supp = np.zeros((N, N), dtype=bool)
    for i in range(N):
        for d in range(degree):
            supp[i, (i + d) % N] = True
    # Permute rows and columns deterministically to break circulant symmetry while keeping exact degree
    rperm = rng.permutation(N)
    cperm = rng.permutation(N)
    supp = supp[rperm][:, cperm]
    vals0 = rng.uniform(0.05, 1.0, size=(N, N)) * supp
    vals1 = rng.uniform(0.05, 1.0, size=(N, N)) * supp
    W0 = vals0 / vals0.sum(axis=1, keepdims=True)
    W1 = vals1 / vals1.sum(axis=0, keepdims=True)
    return torch.from_numpy(np.stack([W0, W1], axis=0))
