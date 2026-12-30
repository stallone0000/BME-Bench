import math
import numpy as np
import torch


def _make_electrodes(C: int, rng: np.random.Generator) -> np.ndarray:
    """Realistic upper-hemisphere 10-20-like scalp electrode positions on unit sphere."""
    # Golden-angle spiral on upper hemisphere with gentle jitter
    idx = np.arange(C, dtype=np.float64)
    z = np.linspace(0.95, 0.15, C)
    r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    phi = idx * 2.399963229728653 + rng.uniform(-0.08, 0.08, size=C)
    x = r * np.cos(phi)
    y = r * np.sin(phi)
    elec = np.stack([x, y, z], axis=-1)
    elec /= np.linalg.norm(elec, axis=-1, keepdims=True)
    return elec


def _make_dipole_leadfields(elec: np.ndarray, G: int, rng: np.random.Generator,
                            clustered_pairs: int = 0) -> np.ndarray:
    """3-axis cortical dipole leadfields (G, C, 3) with common-average reference (CAR)."""
    C = elec.shape[0]
    dips = []
    # Place dipoles on cortical shell r in [0.58, 0.80]
    while len(dips) < G:
        r = rng.uniform(0.58, 0.80)
        z = rng.uniform(0.05, 0.92)
        rho = math.sqrt(max(1.0 - z * z, 0.0))
        phi = rng.uniform(0.0, 2.0 * math.pi)
        pt = np.array([r * rho * math.cos(phi), r * rho * math.sin(phi), r * z])
        dips.append(pt)
        if clustered_pairs > 0 and len(dips) < G and len(dips) <= 2 * clustered_pairs:
            # Add a nearby cortical decoy / neighbor dipole ~0.12-0.18 away
            delta = rng.normal(size=3)
            delta = delta / (np.linalg.norm(delta) + 1e-12) * rng.uniform(0.12, 0.18)
            pt2 = pt + delta
            nrm = np.linalg.norm(pt2)
            pt2 = pt2 / nrm * np.clip(nrm, 0.56, 0.82)
            pt2[2] = max(pt2[2], 0.05)
            dips.append(pt2)
    dip = np.stack(dips[:G], axis=0)  # (G, 3)

    # Dipole potential V(r_e) proportional to (r_e - r_d) . q / |r_e - r_d|^3
    diff = elec[None, :, :] - dip[:, None, :]  # (G, C, 3)
    dist = np.linalg.norm(diff, axis=-1, keepdims=True)
    lf = diff / (dist ** 3 + 1e-6)
    # Enforce common-average reference across all C electrodes
    lf = lf - lf.mean(axis=1, keepdims=True)
    # Normalize each dipole's leadfield to balanced unit RMS across (C, 3)
    rms = np.sqrt(np.mean(lf ** 2, axis=(1, 2), keepdims=True)) + 1e-12
    lf = lf / rms
    return lf


def _make_waveforms(G: int, P: int, rng: np.random.Generator,
                    shared_waveform_groups: int = 0,
                    fast_transients: bool = False) -> np.ndarray:
    """Transient cortical ERP / evoked waveforms (G, P*200) at 200 Hz."""
    T = P * 200
    t = np.arange(T, dtype=np.float64) / 200.0
    wavs = np.zeros((G, T), dtype=np.float64)

    n_templates = max(1, shared_waveform_groups) if shared_waveform_groups > 0 else 0
    templates = []
    for _ in range(n_templates):
        t0 = rng.uniform(0.25, P - 0.35)
        bw = rng.uniform(0.06, 0.22)
        freq = rng.uniform(4.0, 18.0)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        w = np.exp(-0.5 * ((t - t0) / bw) ** 2) * np.cos(2.0 * math.pi * freq * (t - t0) + phase)
        # Add a secondary harmonic transient so energy spans multiple patches
        t1 = rng.uniform(0.25, P - 0.35)
        bw1 = rng.uniform(0.08, 0.25)
        w = w + 0.55 * np.exp(-0.5 * ((t - t1) / bw1) ** 2) * np.sin(2.0 * math.pi * rng.uniform(3.0, 14.0) * (t - t1))
        w = w / (np.max(np.abs(w)) + 1e-12) * 8.0
        templates.append(w)

    for g in range(G):
        if n_templates > 0 and g < min(G, n_templates * 6):
            # Multiple distinct cortical sites share the EXACT same waveform
            wavs[g] = templates[g % n_templates]
        else:
            t0 = rng.uniform(0.2, P - 0.25)
            if fast_transients:
                # Sharp cortical spike + high-frequency gamma burst (20-55 Hz)
                bw = rng.uniform(0.025, 0.10)
                freq = rng.uniform(18.0, 52.0)
                t1 = rng.uniform(0.25, P - 0.25)
                bw1 = rng.uniform(0.04, 0.14)
                freq1 = rng.uniform(8.0, 28.0)
                w = (np.exp(-0.5 * ((t - t0) / bw) ** 2) * np.cos(2.0 * math.pi * freq * (t - t0) + rng.uniform(0, 6.28))
                     + 0.7 * np.exp(-0.5 * ((t - t1) / bw1) ** 2) * np.sin(2.0 * math.pi * freq1 * (t - t1)))
            else:
                bw = rng.uniform(0.07, 0.28)
                freq = rng.uniform(2.5, 22.0)
                t1 = rng.uniform(0.25, P - 0.25)
                bw1 = rng.uniform(0.10, 0.30)
                freq1 = rng.uniform(2.0, 15.0)
                w = (np.exp(-0.5 * ((t - t0) / bw) ** 2) * np.cos(2.0 * math.pi * freq * (t - t0) + rng.uniform(0, 6.28))
                     + 0.5 * np.exp(-0.5 * ((t - t1) / bw1) ** 2) * np.cos(2.0 * math.pi * freq1 * (t - t1) + rng.uniform(0, 6.28)))
            w = w / (np.max(np.abs(w)) + 1e-12) * 8.0
            wavs[g] = w
    return wavs


def _make_nuisance(elec: np.ndarray, H: int, P: int, rng: np.random.Generator) -> np.ndarray:
    """Non-neural ocular (EOG) and muscle (EMG) fields (H, C, P, 200), CAR."""
    C = elec.shape[0]
    T = P * 200
    t = np.arange(T, dtype=np.float64) / 200.0
    out = np.zeros((H, C, P, 200), dtype=np.float64)
    for h in range(H):
        if h % 2 == 0:
            # Ocular blink / saccade (anterior frontal +y dominant, slow 0.5-4 Hz)
            x0 = rng.uniform(-0.4, 0.4)
            topo = np.exp(-2.2 * ((elec[:, 1] - 0.92) ** 2 + (elec[:, 0] - x0) ** 2))
            t0 = rng.uniform(0.3, P - 0.3)
            bw = rng.uniform(0.15, 0.45)
            wav = np.exp(-0.5 * ((t - t0) / bw) ** 2) * (1.0 + 0.3 * np.sin(2.0 * math.pi * rng.uniform(0.8, 3.5) * t))
            if h % 4 == 2:
                # Horizontal saccade antisymmetric in x
                topo = elec[:, 0] * np.exp(-1.5 * (elec[:, 1] - 0.8) ** 2)
                wav = np.tanh((t - t0) / 0.12) * np.exp(-0.5 * ((t - t0) / 0.6) ** 2)
        else:
            # Muscle EMG (temporal/occipital lateral edge, 22-65 Hz burst)
            side = 1.0 if (h // 2) % 2 == 0 else -1.0
            topo = np.exp(-2.8 * ((elec[:, 0] - 0.88 * side) ** 2 + (elec[:, 2] - 0.25) ** 2))
            t0 = rng.uniform(0.25, P - 0.25)
            bw = rng.uniform(0.18, 0.55)
            f1 = rng.uniform(22.0, 48.0)
            f2 = rng.uniform(35.0, 65.0)
            wav = np.exp(-0.5 * ((t - t0) / bw) ** 2) * (
                np.sin(2.0 * math.pi * f1 * t + rng.uniform(0, 6.28))
                + 0.6 * np.cos(2.0 * math.pi * f2 * t + rng.uniform(0, 6.28))
            )
        topo = topo - topo.mean()
        topo = topo / (np.sqrt(np.mean(topo ** 2)) + 1e-12)
        wav = wav / (np.max(np.abs(wav)) + 1e-12) * 10.0
        out[h] = (topo[:, None] * wav[None, :]).reshape(C, P, 200)
    return out


def _make_pilot(C: int, P: int, rng: np.random.Generator, zero_unmasked_patches: list = None) -> np.ndarray:
    """Background calibration EEG pilot (1, C, P, 200) in uV, CAR."""
    T = P * 200
    t = np.arange(T, dtype=np.float64) / 200.0
    # 1/f pink-like + alpha/theta/beta background EEG
    freqs = np.fft.rfftfreq(T, d=1.0 / 200.0)
    scale = 1.0 / np.maximum(freqs, 0.8) ** 0.75
    scale[0] = 0.0
    spec = (rng.normal(size=(C, len(freqs))) + 1j * rng.normal(size=(C, len(freqs)))) * scale[None, :]
    sig = np.fft.irfft(spec, n=T, axis=-1)
    sig = sig / (np.std(sig) + 1e-12) * 18.0
    # Add alpha oscillation
    alpha_amp = rng.uniform(4.0, 9.0, size=(C, 1))
    alpha_ph = rng.uniform(0.0, 2.0 * math.pi, size=(C, 1))
    sig = sig + alpha_amp * np.sin(2.0 * math.pi * rng.uniform(9.0, 11.5) * t[None, :] + alpha_ph)
    sig = sig.reshape(1, C, P, 200)
    # Optional zero-spectrum unmasked patches (zero across all channels in a patch, or CAR-preserving)
    if zero_unmasked_patches:
        for (c_idx, p_idx) in zero_unmasked_patches:
            if c_idx is None:
                # Zero entire time patch across all channels (automatically CAR!)
                sig[0, :, p_idx, :] = 0.0
            else:
                sig[0, c_idx, p_idx, :] = 0.0
    # Enforce CAR across all C channels; if specific (c, p) must be strictly zero, zero two opposite or re-adjust others
    if zero_unmasked_patches:
        for p_idx in range(P):
            pinned = [c for (c, p) in zero_unmasked_patches if p == p_idx and c is not None]
            if pinned:
                free = [c for c in range(C) if c not in pinned]
                if free:
                    sig[0, free, p_idx, :] -= sig[0, free, p_idx, :].mean(axis=0, keepdims=True)
            else:
                sig[0, :, p_idx, :] -= sig[0, :, p_idx, :].mean(axis=0, keepdims=True)
    else:
        sig -= sig.mean(axis=1, keepdims=True)
    return sig.astype(np.float32)


def exact_reference_calibration(model, pilot, mask, readout, basis):
    """Independently differentiated float32 reference for pullback and transfer."""
    M = readout.shape[0]
    D = basis.shape[0]
    with torch.no_grad():
        emb0 = model.patch_embedding(pilot / 100.0, mask)
        probes = readout @ model.proj_out[0].weight

    # Reference pullback through TransformerEncoder
    emb = emb0.detach().clone().requires_grad_(True)
    enc_out = model.encoder(emb)
    cot_list = []
    for m in range(M):
        g = torch.autograd.grad((enc_out[0] * probes[m]).sum(), emb, retain_graph=(m < M - 1))[0][0]
        cot_list.append(g.detach())
    cotangent = torch.stack(cot_list, dim=0)  # float32 [M, C, P, 200]

    # Reference transfer through PatchEmbedding
    p = pilot.detach().clone().requires_grad_(True)
    pe_out = model.patch_embedding(p / 100.0, mask)
    gp_list = []
    for m in range(M):
        g = torch.autograd.grad((pe_out[0] * cotangent[m]).sum(), p, retain_graph=(m < M - 1))[0][0]
        gp_list.append(g.detach())
    g_pilot = torch.stack(gp_list, dim=0)  # float32 [M, C, P, 200]
    # Convert final directional sensitivities to float64
    response = (g_pilot.reshape(M, -1).double() @ basis.reshape(D, -1).double().T)
    return cotangent, response


def compute_crlb_denominators(A, B, basis_neural, mask0, support, D_dirs, W_act, healthy_idx):
    """Exact local Cramér–Rao unit-noise responses ||L J^+||_F for all 5 readouts."""
    M, _ = A.shape
    H = B.shape[1]
    S = len(support)
    K = W_act.shape[1]
    MR = len(healthy_idx)

    # Orthonormal basis U_perp[i] (3, 2) of d_i^perp
    U_perp = []
    for i in range(S):
        _, _, Vt = np.linalg.svd(D_dirs[i].reshape(1, 3))
        U_perp.append(Vt[1:].T)

    W_hat = W_act / np.linalg.norm(W_act, axis=1, keepdims=True)
    Q_W, _ = np.linalg.qr(W_hat.T)  # (K, S)
    W_tilde = W_hat @ Q_W  # (S, S)

    A_H = A[healthy_idx]
    B_H = B[healthy_idx]
    C_H = np.column_stack([A_H[:, 3 * g:3 * g + 3] @ D_dirs[i] for i, g in enumerate(support)] + [B_H])

    # Check rank of C_H
    s_CH = np.linalg.svd(C_H, compute_uv=False)
    C_H_pinv = np.linalg.pinv(C_H, rcond=1e-12)

    # Build coupled J_W on Q_W
    J_W = np.zeros((MR * S, (S + H) * S + 2 * S), dtype=np.float64)
    for j in range(S):
        J_W[j * MR:(j + 1) * MR, j * (S + H):(j + 1) * (S + H)] = C_H
    base = (S + H) * S
    for i, g in enumerate(support):
        AU_i = A_H[:, 3 * g:3 * g + 3] @ U_perp[i]
        for j in range(S):
            J_W[j * MR:(j + 1) * MR, base + 2 * i:base + 2 * i + 2] = AU_i * W_tilde[i, j]
    s_JW = np.linalg.svd(J_W, compute_uv=False)
    J_W_pinv = np.linalg.pinv(J_W, rcond=1e-12)

    # Helper to evaluate ||L J^+||_F for any left operator M_Z (r, 3S), M_V (r, H)
    E0 = np.zeros((3 * S + H, S + H), dtype=np.float64)
    for i in range(S):
        E0[3 * i:3 * i + 3, i] = D_dirs[i]
    E0[3 * S:, S:] = np.eye(H)

    def eval_readout(M_Z, M_V):
        M_all = np.hstack([M_Z, M_V])
        _, R_L = np.linalg.qr(M_all, mode='reduced')
        q = R_L.shape[0]
        L_perp = R_L @ E0
        term_perp = (K - S) * (np.linalg.norm(L_perp @ C_H_pinv, 'fro') ** 2)
        L_W = np.zeros((q * S, (S + H) * S + 2 * S), dtype=np.float64)
        for j in range(S):
            L_W[j * q:(j + 1) * q, j * (S + H):(j + 1) * (S + H)] = L_perp
        for i in range(S):
            RU_i = R_L[:, 3 * i:3 * i + 3] @ U_perp[i]
            for j in range(S):
                L_W[j * q:(j + 1) * q, base + 2 * i:base + 2 * i + 2] = RU_i * W_tilde[i, j]
        term_W = np.linalg.norm(L_W @ J_W_pinv, 'fro') ** 2
        return math.sqrt(term_perp + term_W)

    # Active neural basis on missing patches
    act_cols = [3 * g + ax for g in support for ax in range(3)]
    # basis_neural: (3G, C, P, 200) -> missing patches (3S, Q, 200)
    b_miss = basis_neural[act_cols][:, mask0, :].astype(np.float64)  # (3S, Q, 200)
    Phi_W = b_miss.reshape(3 * S, -1).T  # (Q*200, 3S)
    Phi_dW = np.diff(b_miss, axis=-1).reshape(3 * S, -1).T  # (Q*199, 3S)
    A_act = A[:, act_cols]

    denoms = {
        'missing_voltage': eval_readout(Phi_W, np.zeros((Phi_W.shape[0], H))),
        'fast_changes': eval_readout(Phi_dW, np.zeros((Phi_dW.shape[0], H))),
        'source_components': eval_readout(np.eye(3 * S), np.zeros((3 * S, H))),
        'nuisance_separation': eval_readout(np.zeros((M, 3 * S)), B),
        'clean_neural_telemetry': eval_readout(A_act, np.zeros((M, H))),
    }
    cond = {
        'cond_CH': float(s_CH[0] / s_CH[-1]),
        'smin_CH': float(s_CH[-1]),
        'cond_JW': float(s_JW[0] / s_JW[-1]),
        'smin_JW': float(s_JW[-1]),
    }
    return denoms, cond
