"""Independent hidden 5-regime EEG phantom session generator & reference differentiator (Role B).

All physical laws, coordinate conventions, dimensions, and bounds strictly follow
/workspace/CONTRACT.md.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import scipy.linalg as sla
import torch

from b_crlb import (
    apply_contact,
    compute_prefix_crlb_norms,
    contract_vgrad,
    p_car,
)


@dataclass(frozen=True)
class SessionSpec:
    regime: str
    session_id: str
    sensor_seed: int
    data_seed: int
    C: int
    P: int
    K: int
    G: int
    H: int
    S: int
    R: int
    M_list: tuple[int, int, int, int, int]
    L_list: tuple[int, int, int, int, int]
    # Regime physics knobs
    w_corr: float
    u_w_corr: float
    mask_frac: float
    h_target_range: tuple[float, float]
    rho_range: tuple[float, float]
    tail_scale: float
    u_persist: float
    cond_range: tuple[float, float]
    fast_transients: bool
    target_snr: float


SESSION_SPECS: tuple[SessionSpec, ...] = (
    # Regime 1: synchronous_drives
    SessionSpec(
        regime="synchronous_drives", session_id="synchronous_drives_s0",
        sensor_seed=1001, data_seed=51001,
        C=15, P=4, K=768, G=120, H=6, S=16, R=5,
        M_list=(60, 34, 33, 35, 34), L_list=(0, 6, 5, 6, 5),
        w_corr=0.86, u_w_corr=0.52, mask_frac=0.25,
        h_target_range=(0.16, 0.23), rho_range=(0.76, 0.85),
        tail_scale=0.85, u_persist=0.20, cond_range=(22.0, 48.0),
        fast_transients=False, target_snr=58.0,
    ),
    SessionSpec(
        regime="synchronous_drives", session_id="synchronous_drives_s1",
        sensor_seed=1002, data_seed=51002,
        C=16, P=5, K=768, G=136, H=7, S=18, R=5,
        M_list=(64, 36, 35, 37, 36), L_list=(0, 6, 7, 5, 6),
        w_corr=0.88, u_w_corr=0.55, mask_frac=0.24,
        h_target_range=(0.15, 0.22), rho_range=(0.75, 0.86),
        tail_scale=0.90, u_persist=0.22, cond_range=(24.0, 52.0),
        fast_transients=False, target_snr=60.0,
    ),
    # Regime 2: contact_dropout
    SessionSpec(
        regime="contact_dropout", session_id="contact_dropout_s0",
        sensor_seed=2001, data_seed=52001,
        C=16, P=4, K=768, G=128, H=6, S=15, R=5,
        M_list=(62, 34, 32, 33, 35), L_list=(0, 8, 7, 8, 7),
        w_corr=0.45, u_w_corr=0.38, mask_frac=0.35,
        h_target_range=(0.27, 0.31), rho_range=(0.78, 0.87),
        tail_scale=1.10, u_persist=0.25, cond_range=(20.0, 46.0),
        fast_transients=False, target_snr=56.0,
    ),
    SessionSpec(
        regime="contact_dropout", session_id="contact_dropout_s1",
        sensor_seed=2002, data_seed=52002,
        C=18, P=5, K=768, G=140, H=7, S=17, R=6,
        M_list=(66, 37, 36, 35, 37), L_list=(0, 7, 8, 7, 8),
        w_corr=0.48, u_w_corr=0.40, mask_frac=0.36,
        h_target_range=(0.27, 0.31), rho_range=(0.76, 0.86),
        tail_scale=1.15, u_persist=0.22, cond_range=(22.0, 48.0),
        fast_transients=False, target_snr=58.0,
    ),
    # Regime 3: ocular_memory
    SessionSpec(
        regime="ocular_memory", session_id="ocular_memory_s0",
        sensor_seed=3001, data_seed=53001,
        C=14, P=5, K=768, G=116, H=8, S=15, R=5,
        M_list=(58, 34, 33, 35, 34), L_list=(0, 6, 5, 6, 6),
        w_corr=0.42, u_w_corr=0.48, mask_frac=0.26,
        h_target_range=(0.17, 0.24), rho_range=(0.89, 0.93),
        tail_scale=2.35, u_persist=0.45, cond_range=(20.0, 42.0),
        fast_transients=False, target_snr=58.0,
    ),
    SessionSpec(
        regime="ocular_memory", session_id="ocular_memory_s1",
        sensor_seed=3002, data_seed=53002,
        C=16, P=4, K=768, G=132, H=8, S=16, R=5,
        M_list=(62, 36, 35, 36, 35), L_list=(0, 5, 6, 7, 6),
        w_corr=0.46, u_w_corr=0.50, mask_frac=0.27,
        h_target_range=(0.18, 0.24), rho_range=(0.89, 0.93),
        tail_scale=2.45, u_persist=0.48, cond_range=(24.0, 48.0),
        fast_transients=False, target_snr=60.0,
    ),
    # Regime 4: crowded_fast_transients
    SessionSpec(
        regime="crowded_fast_transients", session_id="crowded_fast_transients_s0",
        sensor_seed=4001, data_seed=54001,
        C=17, P=5, K=768, G=152, H=7, S=20, R=6,
        M_list=(68, 37, 38, 37, 38), L_list=(0, 6, 7, 6, 7),
        w_corr=0.52, u_w_corr=0.40, mask_frac=0.26,
        h_target_range=(0.17, 0.24), rho_range=(0.76, 0.86),
        tail_scale=0.95, u_persist=0.20, cond_range=(25.0, 55.0),
        fast_transients=True, target_snr=64.0,
    ),
    SessionSpec(
        regime="crowded_fast_transients", session_id="crowded_fast_transients_s1",
        sensor_seed=4002, data_seed=54002,
        C=18, P=4, K=768, G=156, H=8, S=21, R=6,
        M_list=(68, 38, 38, 38, 38), L_list=(0, 7, 6, 7, 6),
        w_corr=0.55, u_w_corr=0.42, mask_frac=0.25,
        h_target_range=(0.16, 0.23), rho_range=(0.75, 0.85),
        tail_scale=0.95, u_persist=0.22, cond_range=(22.0, 50.0),
        fast_transients=True, target_snr=66.0,
    ),
    # Regime 5: correlated_line_interference
    SessionSpec(
        regime="correlated_line_interference", session_id="correlated_line_interference_s0",
        sensor_seed=5001, data_seed=55001,
        C=15, P=4, K=768, G=124, H=6, S=16, R=6,
        M_list=(60, 35, 34, 36, 35), L_list=(0, 6, 6, 5, 6),
        w_corr=0.44, u_w_corr=0.38, mask_frac=0.26,
        h_target_range=(0.17, 0.24), rho_range=(0.77, 0.86),
        tail_scale=1.00, u_persist=0.22, cond_range=(185.0, 232.0),
        fast_transients=False, target_snr=58.0,
    ),
    SessionSpec(
        regime="correlated_line_interference", session_id="correlated_line_interference_s1",
        sensor_seed=5002, data_seed=55002,
        C=17, P=5, K=768, G=144, H=7, S=18, R=7,
        M_list=(66, 37, 38, 37, 38), L_list=(0, 6, 7, 6, 7),
        w_corr=0.48, u_w_corr=0.40, mask_frac=0.27,
        h_target_range=(0.18, 0.25), rho_range=(0.76, 0.87),
        tail_scale=1.05, u_persist=0.25, cond_range=(195.0, 236.0),
        fast_transients=False, target_snr=60.0,
    ),
)

REGIME_NAMES = (
    "synchronous_drives",
    "contact_dropout",
    "ocular_memory",
    "crowded_fast_transients",
    "correlated_line_interference",
)


def ref_pullback(model: torch.nn.Module, embedded: torch.Tensor, probes: torch.Tensor) -> torch.Tensor:
    """Independent float32 autograd reference for TransformerEncoder.pullback."""
    M = probes.shape[0]
    with torch.enable_grad():
        emb = embedded.detach().clone().requires_grad_(True)
        out = model.encoder(emb)[0]
        rows = []
        for m in range(M):
            g = torch.autograd.grad(out, emb, probes[m], retain_graph=(m < M - 1))[0][0]
            rows.append(g)
        return torch.stack(rows, dim=0).detach()


def ref_vgrad(
    model: torch.nn.Module,
    pilot: torch.Tensor,
    mask: torch.Tensor,
    cotangent: torch.Tensor,
) -> torch.Tensor:
    """Independent float32 autograd reference for voltage gradient of PatchEmbedding."""
    M = cotangent.shape[0]
    with torch.enable_grad():
        p = pilot.detach().clone().requires_grad_(True)
        emb = model.patch_embedding(p / 100.0, mask)[0]
        rows = []
        for m in range(M):
            g = torch.autograd.grad(emb, p, cotangent[m], retain_graph=(m < M - 1))[0][0]
            rows.append(g)
        return torch.stack(rows, dim=0).detach()


def ref_transfer_from_vgrad(vgrad32: torch.Tensor, basis32: torch.Tensor) -> torch.Tensor:
    """Promote float32 voltage gradient to float64 before contracting with basis."""
    M = vgrad32.shape[0]
    D = basis32.shape[0]
    vg64 = vgrad32.to(torch.float64).reshape(M, -1)
    b64 = basis32.to(torch.float64).reshape(D, -1)
    return vg64 @ b64.T


def _make_electrodes(C: int, rng: np.random.Generator) -> np.ndarray:
    """Fibonacci-spiral scalp electrode coordinates on upper hemisphere (z >= 0.08)."""
    idx = np.arange(C, dtype=np.float64) + 0.5
    z = 0.08 + 0.90 * (idx / C)
    r = np.sqrt(np.maximum(1.0 - z * z, 1e-6))
    golden = np.pi * (3.0 - np.sqrt(5.0))
    theta = golden * idx + rng.uniform(0.0, 2.0 * np.pi)
    pts = np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=1)
    # Slight realistic montage perturbation
    pts += rng.normal(scale=0.03, size=pts.shape)
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    return pts


def _make_dipole_leadfields(elec: np.ndarray, G: int, rng: np.random.Generator) -> np.ndarray:
    """Build [G, C, 3] CAR-referenced quasi-static spherical dipole leadfields."""
    C = elec.shape[0]
    # Place G dipoles inside cortical shell r in [0.60, 0.82], z >= 0.04
    raw = rng.normal(size=(G, 3))
    raw[:, 2] = np.abs(raw[:, 2]) + 0.08
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    radii = rng.uniform(0.60, 0.82, size=(G, 1))
    pos = raw * radii  # [G, 3]

    # diff[g, c, :] = elec[c] - pos[g]
    diff = elec[None, :, :] - pos[:, None, :]  # [G, C, 3]
    dist = np.linalg.norm(diff, axis=-1, keepdims=True)  # [G, C, 1]
    lead = diff / np.maximum(dist ** 3, 1e-6)  # [G, C, 3]
    # Enforce CAR across C electrodes
    lead = lead - lead.mean(axis=1, keepdims=True)
    # Normalize each dipole's 3-axis leadfield block for balanced RMS
    for g in range(G):
        for ax in range(3):
            nrm = np.linalg.norm(lead[g, :, ax])
            if nrm > 1e-12:
                lead[g, :, ax] *= (np.sqrt(C) / nrm)
    return lead


def _make_cortical_waveforms(G: int, P: int, fast_transients: bool, rng: np.random.Generator) -> np.ndarray:
    """Build [G, P, 200] temporal waveforms with shared template pools."""
    T = P * 200
    t = np.arange(T, dtype=np.float64) / 200.0
    n_templates = max(G // 2 + 12, int(0.65 * G))
    templates = np.zeros((n_templates, T), dtype=np.float64)
    for k in range(n_templates):
        w = np.zeros(T, dtype=np.float64)
        n_comp = 4 if fast_transients else 3
        for _ in range(n_comp):
            t0 = rng.uniform(0.10, P - 0.10)
            if fast_transients:
                width = rng.uniform(0.015, 0.065)
                freq = rng.uniform(14.0, 48.0)
            else:
                width = rng.uniform(0.05, 0.22)
                freq = rng.uniform(3.5, 22.0)
            phase = rng.uniform(0.0, 2.0 * np.pi)
            amp = rng.uniform(0.6, 1.4)
            env = np.exp(-0.5 * ((t - t0) / width) ** 2)
            w += amp * env * np.cos(2.0 * np.pi * freq * (t - t0) + phase)
        if fast_transients:
            # Add sharp biphasic cortical spike transient
            ts = rng.uniform(0.15, P - 0.15)
            ws = rng.uniform(0.008, 0.022)
            w += 1.35 * ((t - ts) / ws) * np.exp(-0.5 * ((t - ts) / ws) ** 2)
        w /= max(np.sqrt(np.mean(w * w)), 1e-8)
        templates[k] = w

    # Assign templates so some sites share waveforms
    assign = np.empty(G, dtype=np.int64)
    assign[:n_templates] = np.arange(n_templates)
    assign[n_templates:] = rng.integers(0, n_templates, size=G - n_templates)
    rng.shuffle(assign)
    return templates[assign].reshape(G, P, 200)


def _make_nuisance_and_tail(
    elec: np.ndarray,
    H: int,
    P: int,
    tail_scale: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Build [H, C, P, 200] ocular/muscle O fields and relaxation TAIL fields (CAR)."""
    C = elec.shape[0]
    T = P * 200
    t = np.arange(T, dtype=np.float64) / 200.0

    O = np.zeros((H, C, T), dtype=np.float64)
    TAIL = np.zeros((H, C, T), dtype=np.float64)
    for h in range(H):
        if h < H // 2:
            # Ocular: frontal/anterior spatial pattern (high y, low z)
            center = np.array([rng.uniform(-0.45, 0.45), rng.uniform(0.65, 0.95), rng.uniform(0.05, 0.35)])
            center /= np.linalg.norm(center)
            topo = np.exp(-2.2 * np.sum((elec - center[None, :]) ** 2, axis=1))
            topo += rng.normal(scale=0.12, size=C)
            # Slow blink / saccade waveform
            t0 = rng.uniform(0.25, P - 0.35)
            wd = rng.uniform(0.14, 0.35)
            wf = np.exp(-0.5 * ((t - t0) / wd) ** 2) - 0.35 * np.exp(-0.5 * ((t - (t0 + 0.25)) / (1.4 * wd)) ** 2)
            # Slow polarization relaxation tail
            tau = rng.uniform(0.6, 2.2)
            wf_tail = np.exp(-t / tau) * (0.7 + 0.3 * np.cos(2.0 * np.pi * rng.uniform(0.5, 2.5) * t + rng.uniform(0, 6.28)))
        else:
            # Muscle EMG: temporal/lateral/occipital topography
            side = 1.0 if (h % 2 == 0) else -1.0
            center = np.array([side * rng.uniform(0.7, 0.95), rng.uniform(-0.5, 0.3), rng.uniform(0.05, 0.3)])
            center /= np.linalg.norm(center)
            topo = np.exp(-2.6 * np.sum((elec - center[None, :]) ** 2, axis=1))
            topo += rng.normal(scale=0.15, size=C)
            # Higher-frequency muscle burst
            t0 = rng.uniform(0.2, P - 0.2)
            wd = rng.uniform(0.12, 0.40)
            env = np.exp(-0.5 * ((t - t0) / wd) ** 2)
            wf = env * (
                np.sin(2.0 * np.pi * rng.uniform(22.0, 45.0) * t + rng.uniform(0, 6.28))
                + 0.6 * np.sin(2.0 * np.pi * rng.uniform(45.0, 75.0) * t + rng.uniform(0, 6.28))
            )
            tau = rng.uniform(0.5, 1.8)
            wf_tail = np.exp(-t / tau) * np.cos(2.0 * np.pi * rng.uniform(1.5, 6.0) * t + rng.uniform(0, 6.28))

        topo = topo - topo.mean()
        topo *= np.sqrt(C) / max(np.linalg.norm(topo), 1e-8)

        # Tail topography overlaps strongly with O topography (same electrodes relaxing!) plus small shift
        topo_tail = 0.82 * topo + 0.57 * rng.normal(size=C)
        topo_tail = topo_tail - topo_tail.mean()
        topo_tail *= np.sqrt(C) / max(np.linalg.norm(topo_tail), 1e-8)

        wf /= max(np.sqrt(np.mean(wf * wf)), 1e-8)
        wf_tail /= max(np.sqrt(np.mean(wf_tail * wf_tail)), 1e-8)

        O[h] = topo[:, None] * wf[None, :]
        TAIL[h] = tail_scale * (topo_tail[:, None] * wf_tail[None, :])

    # Scale to realistic µV per coefficient (around 4.5 µV RMS)
    O = O.reshape(H, C, P, 200) * 4.5
    TAIL = TAIL.reshape(H, C, P, 200) * 4.5
    return O, TAIL


def _make_pilot(C: int, P: int, rng: np.random.Generator) -> np.ndarray:
    """Build [1, C, P, 200] CAR-referenced background EEG pilot (~18 µV RMS)."""
    T = P * 200
    t = np.arange(T, dtype=np.float64) / 200.0
    # Smooth colored EEG background (alpha/theta/beta + 1/f noise)
    raw = rng.normal(size=(C, T))
    freqs = np.fft.rfftfreq(T, d=1.0 / 200.0)
    spec = np.fft.rfft(raw, axis=-1)
    shaping = 1.0 / np.maximum(freqs, 1.0) ** 0.7
    shaping += 1.5 * np.exp(-0.5 * ((freqs - 10.0) / 2.2) ** 2)
    shaping += 0.6 * np.exp(-0.5 * ((freqs - 20.0) / 4.0) ** 2)
    shaping[0] = 0.0
    sig = np.fft.irfft(spec * shaping[None, :], n=T, axis=-1)
    # Add mild spatial mixing
    mix = rng.normal(size=(C, C)) / np.sqrt(C)
    sig = mix @ sig
    sig = sig - sig.mean(axis=0, keepdims=True)
    sig *= 18.0 / max(np.sqrt(np.mean(sig * sig)), 1e-8)
    return sig.reshape(1, C, P, 200).astype(np.float32)


def _make_mask_and_readout(
    C: int,
    P: int,
    M: int,
    mask_frac: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate boolean mask [1, C, P] and readout [M, C, P, 200] supported on masked patches."""
    n_patches = C * P
    n_mask = int(round(n_patches * mask_frac))
    n_mask = max(12, min(n_mask, n_patches - max(20, n_patches // 2)))
    mask = np.zeros(n_patches, dtype=bool)
    chosen = rng.choice(n_patches, size=n_mask, replace=False)
    mask[chosen] = True
    mask = mask.reshape(1, C, P)

    # Readout rows supported strictly on masked patches
    readout = np.zeros((M, C, P, 200), dtype=np.float32)
    raw = rng.normal(size=(M, n_mask * 200))
    # Orthogonalize rows slightly for good conditioning while keeping random projections
    Q_r, _ = sla.qr(raw.T, mode="economic")  # [n_mask*200, M]
    # Mildly vary row norms in [0.85, 1.15]
    scales = rng.uniform(0.85, 1.15, size=(M, 1))
    rows = (Q_r.T * scales).astype(np.float32)
    readout[:, mask[0], :] = rows.reshape(M, n_mask, 200)
    return mask, readout


def _make_contact_modes(C: int, L: int, rng: np.random.Generator) -> np.ndarray:
    """Build [C, L] float64 orthonormal zero-mean columns Q_e."""
    if L == 0:
        return np.zeros((C, 0), dtype=np.float64)
    A = rng.normal(size=(C, L + 4))
    A -= A.mean(axis=0, keepdims=True)
    Q, _ = sla.qr(A, mode="economic")
    # Re-project out any numerical mean drift and re-orthonormalize
    Q = Q[:, :L]
    Q -= Q.mean(axis=0, keepdims=True)
    Q, _ = sla.qr(Q, mode="economic")
    return Q[:, :L].astype(np.float64)


def _make_covariance(M: int, cond_target: float, rng: np.random.Generator) -> np.ndarray:
    """Build [M, M] float64 SPD covariance with exact condition number and mean(diag)=1."""
    A = rng.normal(size=(M, M))
    U, _ = sla.qr(A, mode="full")
    # Geometric spectrum from 1 to cond_target
    eigs = np.geomspace(1.0, cond_target, M)
    Sigma = (U * eigs[None, :]) @ U.T
    Sigma = 0.5 * (Sigma + Sigma.T)
    # Normalize so mean(diag(Sigma)) == 1.0 (preserves condition number exactly!)
    scale = float(np.mean(np.diag(Sigma)))
    Sigma /= scale
    return Sigma


def _make_correlated_drives(S: int, K: int, w_corr: float, rng: np.random.Generator) -> np.ndarray:
    """Build full-row-rank [S, K] replay drives W with realistic correlation structure."""
    # Construct cluster / Toeplitz + factor correlation matrix
    idx = np.arange(S)
    # Block-correlated + global synchronous factor
    C_mat = np.full((S, S), 0.35 * w_corr, dtype=np.float64)
    # Pairwise/cluster strong correlations
    for i in range(S):
        for j in range(S):
            if i == j:
                C_mat[i, j] = 1.0
            elif (i // 4) == (j // 4):
                C_mat[i, j] = w_corr
            elif abs(i - j) == 1:
                C_mat[i, j] = max(C_mat[i, j], 0.75 * w_corr)
    # Ensure strict positive definiteness
    eigs, V = sla.eigh(C_mat)
    eigs = np.maximum(eigs, 0.035)
    C_spd = (V * eigs[None, :]) @ V.T
    d_inv = 1.0 / np.sqrt(np.diag(C_spd))
    C_spd = C_spd * np.outer(d_inv, d_inv)
    L_w = sla.cholesky(C_spd, lower=True)
    W = L_w @ rng.normal(size=(S, K))
    # Vary group RMS strengths modestly in [0.95, 1.45]
    gains = rng.uniform(0.95, 1.45, size=(S, 1))
    W = W * gains
    # Clip extreme tails lightly so max |X_e| stays comfortably below 25
    W = np.clip(W, -5.0, 5.0)
    return W


def _make_corrupt_rows(
    M: int,
    R: int,
    K: int,
    Y_clean: np.ndarray,
    N_e: np.ndarray,
    Sigma_e: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Select R corrupt row indices and generate adversarial additive corruption F_e."""
    corrupt_idx = np.sort(rng.choice(M, size=R, replace=False))
    healthy_idx = np.setdiff1d(np.arange(M), corrupt_idx)
    max_healthy_norm = float(np.max(np.linalg.norm(N_e[healthy_idx], axis=1)))

    # Also compute whitened noise scale to ensure stealthy + clear separation
    F_e = np.zeros((M, K), dtype=np.float64)
    # Build low-rank basis from Y_clean via tiny [M, M] Gram eigendecomposition
    M_y = Y_clean.shape[0]
    G_y = Y_clean @ Y_clean.T
    evals, evecs = sla.eigh(G_y)
    n_top = min(8, M_y)
    top_u = evecs[:, -n_top:]  # [M, n_top]
    top_v = top_u.T @ Y_clean  # [n_top, K]
    top_v, _ = sla.qr(top_v.T, mode="economic")
    top_v = top_v.T  # [n_top, K] orthonormal rows

    for idx_pos, m in enumerate(corrupt_idx):
        kind = idx_pos % 3
        if kind == 0:
            # Crosstalk + colored interference (strong both along signal and orthogonal to it)
            coeff = rng.normal(size=(top_v.shape[0],))
            coh = coeff @ top_v
            coh /= max(np.linalg.norm(coh), 1e-12)
            ind = rng.normal(size=K)
            ind = ind - (ind @ top_v.T) @ top_v
            ind /= max(np.linalg.norm(ind), 1e-12)
            pat = 0.45 * coh + 0.90 * ind
        elif kind == 1:
            # Sparse heavy burst affecting ~20% of slots
            pat = np.zeros(K, dtype=np.float64)
            burst_slots = rng.choice(K, size=max(K // 5, 32), replace=False)
            pat[burst_slots] = rng.normal(size=len(burst_slots))
        else:
            # Colored structured interference across slots
            pat = rng.normal(size=K)
            pat = 0.6 * pat + 0.4 * np.roll(pat, 1)
        pat /= max(np.linalg.norm(pat), 1e-12)
        # Scale between 7.0x and 20.0x of max healthy noise row norm
        mult = rng.uniform(7.5, 20.0) if idx_pos > 0 else rng.uniform(7.0, 10.5)
        # Choose sign aligned with N_e[m] so F_e[m] + N_e[m] doesn't cancel
        if np.dot(pat, N_e[m]) < 0:
            pat = -pat
        F_e[m] = mult * max_healthy_norm * pat

    return corrupt_idx, F_e


def generate_session(spec: SessionSpec, model: torch.nn.Module) -> dict:
    """Generate one complete 5-trigger hidden session with exact reference physics & CRLB."""
    rng = np.random.default_rng(spec.data_seed)
    C, P, K, G, H, S, R = spec.C, spec.P, spec.K, spec.G, spec.H, spec.S, spec.R
    D = 3 * G + H

    # 1. Fixed session geometry & basis fields (CAR-referenced, float32)
    elec = _make_electrodes(C, rng)
    lead = _make_dipole_leadfields(elec, G, rng)  # [G, C, 3]
    wf = _make_cortical_waveforms(G, P, spec.fast_transients, rng)  # [G, P, 200]

    B64 = np.zeros((3 * G, C, P, 200), dtype=np.float64)
    for g in range(G):
        for ax in range(3):
            # Scale ~2.2 µV per unit so active sum across S~18 sources has peak ~30-60 µV << 100 µV
            B64[3 * g + ax] = 2.2 * lead[g, :, ax][:, None, None] * wf[g][None, :, :]

    O64, TAIL64 = _make_nuisance_and_tail(elec, H, P, spec.tail_scale, rng)

    basis_np = np.concatenate([B64, O64], axis=0).astype(np.float32)
    # Re-enforce exact float32 CAR
    basis_np = (basis_np - basis_np.mean(axis=1, keepdims=True)).astype(np.float32)
    tail_np = TAIL64.astype(np.float32)
    tail_np = (tail_np - tail_np.mean(axis=1, keepdims=True)).astype(np.float32)

    # Promote the exact float32 basis/tail back to float64 for physics (matches CONTRACT.md!)
    basis64 = basis_np.astype(np.float64)
    B64 = basis64[: 3 * G]
    O64 = basis64[3 * G :]
    TAIL64 = tail_np.astype(np.float64)

    basis_t = torch.from_numpy(basis_np)
    tail_t = torch.from_numpy(tail_np)

    # 2. Active groups, fixed dipoles d_g, fixed replay drives W
    active_idx = np.sort(rng.choice(G, size=S, replace=False))
    d_active = rng.normal(size=(S, 3))
    d_active /= np.linalg.norm(d_active, axis=1, keepdims=True)
    W_active = _make_correlated_drives(S, K, spec.w_corr, rng)

    # Extract active B64: [3S, C, P, 200]
    act_rows = np.concatenate([np.arange(3 * g, 3 * g + 3) for g in active_idx])
    B_active64 = B64[act_rows]

    # Check peak missing voltage safety across all patches before triggers
    # Precompute B_active @ X_unit to verify max amplitude
    X_unit_act = np.zeros((3 * S, K), dtype=np.float64)
    for s in range(S):
        X_unit_act[3 * s : 3 * s + 3] = d_active[s][:, None] * W_active[s][None, :]
    # Check max sample voltage of nominal B X_unit across entire cap/time
    # Shape: [3S, C*P*200].T @ [3S, K] -> evaluate per-patch max cheaply via chunks
    peak_v = 0.0
    for c_i in range(C):
        fld = np.tensordot(X_unit_act, B_active64[:, c_i, :, :], axes=([0], [0]))  # [K, P, 200]
        peak_v = max(peak_v, float(np.max(np.abs(fld))))
    # Keep worst-case (1.18 * peak_v) <= 68 µV (generous headroom below 100 µV!)
    if 1.18 * peak_v > 68.0:
        shrink = 64.0 / (1.18 * peak_v)
        W_active *= shrink
        X_unit_act *= shrink

    # 3. Generate triggers e = 0..4
    triggers = []
    V_prev = np.zeros((H, K), dtype=np.float64)
    U_prev = np.zeros((H, K), dtype=np.float64)
    sigma = None
    prev_beta_dir = None

    for e in range(5):
        M_e = spec.M_list[e]
        L_e = spec.L_list[e]

        pilot_np = _make_pilot(C, P, rng)
        mask_np, readout_np = _make_mask_and_readout(C, P, M_e, spec.mask_frac, rng)

        pilot_t = torch.from_numpy(pilot_np)
        mask_t = torch.from_numpy(mask_np)
        readout_t = torch.from_numpy(readout_np)

        with torch.no_grad():
            emb0 = model.patch_embedding(pilot_t / 100.0, mask_t)
            probes = readout_t @ model.proj_out[0].weight
        cot_ref = ref_pullback(model, emb0, probes)
        vgrad_ref32 = ref_vgrad(model, pilot_t, mask_t, cot_ref)
        resp_ref = ref_transfer_from_vgrad(vgrad_ref32, basis_t)
        vgrad64 = vgrad_ref32.numpy().astype(np.float64)

        # Stimulus a_e
        if e == 0:
            a_e = np.ones(G, dtype=np.float64)
            rho_e = 0.0
            Q_e = np.zeros((C, 0), dtype=np.float64)
            beta_e = np.zeros((0,), dtype=np.float64)
            h_e = np.zeros((C,), dtype=np.float64)
            Sigma_e = np.eye(M_e, dtype=np.float64)
        else:
            a_e = rng.uniform(0.66, 1.16, size=G).astype(np.float64)
            rho_e = float(rng.uniform(spec.rho_range[0], spec.rho_range[1]))
            Q_e = _make_contact_modes(C, L_e, rng)
            # Generate abruptly jumping beta_e
            beta_raw = rng.normal(size=L_e)
            if prev_beta_dir is not None and len(prev_beta_dir) == L_e:
                # Encourage strong jump / reversal
                beta_raw = -0.6 * prev_beta_dir + rng.normal(size=L_e)
            h_raw = Q_e @ beta_raw
            h_target = float(rng.uniform(spec.h_target_range[0], spec.h_target_range[1]))
            scale_h = h_target / max(float(np.max(np.abs(h_raw))), 1e-12)
            beta_e = beta_raw * scale_h
            h_e = Q_e @ beta_e
            assert np.max(np.abs(h_e)) <= 0.319, f"h_e exceeded bound: {np.max(np.abs(h_e))}"
            prev_beta_dir = beta_raw / max(np.linalg.norm(beta_raw), 1e-12)
            cond_t = float(rng.uniform(spec.cond_range[0], spec.cond_range[1]))
            Sigma_e = _make_covariance(M_e, cond_t, rng)
            assert np.linalg.cond(Sigma_e) <= 240.5

        a_active = a_e[active_idx]

        # True X_e [3G, K] and active X_e_act [3S, K]
        X_e = np.zeros((3 * G, K), dtype=np.float64)
        X_e_act = np.zeros((3 * S, K), dtype=np.float64)
        for s, g in enumerate(active_idx):
            blk = a_e[g] * d_active[s][:, None] * W_active[s][None, :]
            X_e[3 * g : 3 * g + 3, :] = blk
            X_e_act[3 * s : 3 * s + 3, :] = blk

        # True U_e [H, K] correlated with W and optionally persistent across triggers
        # Project W onto H random directions for realistic neural-nuisance correlation
        W_norm = W_active / np.maximum(np.std(W_active, axis=1, keepdims=True), 1e-8)
        proj = rng.normal(size=(H, S))
        proj /= np.maximum(np.linalg.norm(proj, axis=1, keepdims=True), 1e-8)
        u_from_w = proj @ W_norm
        u_indep = rng.normal(size=(H, K))
        if e == 0:
            U_e = spec.u_w_corr * u_from_w + np.sqrt(max(1.0 - spec.u_w_corr ** 2, 0.1)) * u_indep
        else:
            u_mix = spec.u_w_corr * u_from_w + np.sqrt(max(1.0 - spec.u_w_corr ** 2, 0.1)) * u_indep
            U_e = spec.u_persist * U_prev + np.sqrt(max(1.0 - spec.u_persist ** 2, 0.1)) * u_mix
        u_gains = rng.uniform(1.1, 1.8, size=(H, 1))
        U_e = np.clip(U_e * u_gains, -16.0, 16.0)

        # Clean noiseless measurements: T_e(D_e(B X_e + O U_e + TAIL V_{e-1}))
        # Use exact adjoint D_e^*(g) = g + h_e * P_car(g) for speed & low RAM
        if L_e > 0:
            vg_D = vgrad64 + p_car(vgrad64) * h_e.reshape(1, C, 1, 1)
        else:
            vg_D = vgrad64
        fields_act = np.concatenate(
            [B_active64.reshape(3 * S, -1), O64.reshape(H, -1), TAIL64.reshape(H, -1)],
            axis=0,
        )
        T_D_all = vg_D.reshape(M_e, -1) @ fields_act.T
        T_DB = T_D_all[:, : 3 * S]
        T_DO = T_D_all[:, 3 * S : 3 * S + H]
        T_DT = T_D_all[:, 3 * S + H :]

        Y_clean = T_DB @ X_e_act + T_DO @ U_e + T_DT @ V_prev

        if e == 0:
            # Calibrate constant session noise scale sigma from survey signal RMS
            sig_rms = float(np.sqrt(np.mean(Y_clean ** 2)))
            sigma = sig_rms / spec.target_snr

        # Correlated Gaussian noise N_e ~ N(0, sigma^2 Sigma_e) per slot
        L_Sigma = sla.cholesky(Sigma_e, lower=True)
        N_e = sigma * (L_Sigma @ rng.normal(size=(M_e, K)))

        # Corrupt R rows
        corrupt_idx, F_e = _make_corrupt_rows(M_e, R, K, Y_clean, N_e, Sigma_e, rng)
        healthy_idx = np.setdiff1d(np.arange(M_e), corrupt_idx)

        data_e = Y_clean + F_e + N_e

        # Contract sanity assertions at truth
        assert np.max(np.abs(X_e)) <= 20.0
        assert np.max(np.abs(U_e)) <= 32.0
        # Check truth passes Hard Check 3
        res_truth = data_e - Y_clean
        row_norms = np.linalg.norm(res_truth, axis=1)
        top_r = sorted(range(M_e), key=lambda m: (-float(row_norms[m]), m))[:R]
        assert set(top_r) == set(int(i) for i in corrupt_idx), "Truth failed Hard Check 3!"

        tr_entry = {
            "index": e,
            "pilot": pilot_t,
            "mask": mask_t,
            "readout": readout_t,
            "cot_ref": cot_ref,
            "resp_ref": resp_ref,
            "vgrad64": vgrad64,
            "a": a_e,
            "a_active": a_active,
            "rho": rho_e,
            "Q": Q_e,
            "beta": beta_e,
            "h": h_e,
            "Sigma": Sigma_e,
            "X_true": X_e,
            "X_true_act": X_e_act,
            "U_true": U_e,
            "V_prev": V_prev.copy(),
            "Y_clean": Y_clean,
            "corrupt_idx": corrupt_idx,
            "healthy_idx": healthy_idx,
            "data": torch.from_numpy(data_e.astype(np.float64)),
            "T_DB": T_DB,
            "T_DO": T_DO,
            "T_DT": T_DT,
            "mask_np": mask_np[0],
        }
        triggers.append(tr_entry)

        # Compute exact prefix CRLB denominators for triggers 0..e (reuses per-trigger cache!)
        tr_entry["mask"] = mask_t  # keep tensor for acquire
        crlb_inputs = []
        for t in triggers:
            if "_crlb_view" not in t:
                t["_crlb_view"] = {
                    "vgrad64": t["vgrad64"],
                    "mask": t["mask_np"],
                    "a_active": t["a_active"],
                    "rho": t["rho"],
                    "Q": t["Q"],
                    "beta": t["beta"],
                    "Sigma": t["Sigma"],
                    "healthy_idx": t["healthy_idx"],
                    "U": t["U_true"],
                    "V_prev": t["V_prev"],
                }
            crlb_inputs.append(t["_crlb_view"])
        crlb_norms, crlb_diag = compute_prefix_crlb_norms(
            B_active64=B_active64,
            O64=O64,
            TAIL64=TAIL64,
            d_active=d_active,
            W_active=W_active,
            prefix_triggers=crlb_inputs,
        )
        tr_entry["crlb_norms"] = crlb_norms
        tr_entry["crlb_diag"] = crlb_diag

        # Update relaxation state V_e = rho_e V_{e-1} + U_e
        V_prev = rho_e * V_prev + U_e
        U_prev = U_e

    return {
        "spec": spec,
        "basis": basis_t,
        "tail": tail_t,
        "B64": B64,
        "B_active64": B_active64,
        "O64": O64,
        "TAIL64": TAIL64,
        "active_idx": active_idx,
        "d_active": d_active,
        "W_active": W_active,
        "sigma": float(sigma),
        "triggers": triggers,
    }
