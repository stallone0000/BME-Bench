"""Independent synthetic EEG telemetry phantom generator across six adversarial regimes."""

import math
import numpy as np
import torch

from crlb import compute_crlb_denominators


# 12 equally weighted recordings spanning 6 distinct clinical/physical regimes
RECORDING_SPECS = [
    # Regime 1: Strongly correlated cortical drives & shared transient waveforms
    dict(
        id="F1_corr_shared_01",
        family="correlated_shared_waveforms",
        seed=5101,
        model_seed=2101,
        C=14, P=4, M=56, K=160, G=110, H=4, S=6, R=4,
        shared_wav=3, corr_rho=0.90, nuis_corr=0.25, nuis_scale=3.5, sig_scale=2.2,
        fault_mode="mixed", fault_snr=(7.0, 28.0), sigma=0.06, mask_frac=0.25,
    ),
    dict(
        id="F1_corr_shared_02",
        family="correlated_shared_waveforms",
        seed=5002,
        model_seed=2102,
        C=16, P=5, M=64, K=192, G=140, H=5, S=8, R=5,
        shared_wav=4, corr_rho=0.92, nuis_corr=0.30, nuis_scale=4.0, sig_scale=2.0,
        fault_mode="mixed", fault_snr=(6.5, 25.0), sigma=0.055, mask_frac=0.26,
    ),
    # Regime 2: Overloaded rank-1 geometry (3S + H >= M - R while S + R + H < M)
    dict(
        id="F2_overloaded_r1_01",
        family="overloaded_rank1_geometry",
        seed=5003,
        model_seed=2103,
        C=16, P=5, M=52, K=192, G=120, H=6, S=14, R=5,
        shared_wav=2, corr_rho=0.70, nuis_corr=0.20, nuis_scale=3.5, sig_scale=1.6,
        fault_mode="mixed", fault_snr=(7.0, 30.0), sigma=0.045, mask_frac=0.25,
    ),
    dict(
        id="F2_overloaded_r1_02",
        family="overloaded_rank1_geometry",
        seed=5004,
        model_seed=2104,
        C=18, P=6, M=56, K=224, G=150, H=7, S=15, R=6,
        shared_wav=2, corr_rho=0.75, nuis_corr=0.25, nuis_scale=3.5, sig_scale=1.5,
        fault_mode="mixed", fault_snr=(7.0, 30.0), sigma=0.045, mask_frac=0.25,
    ),
    # Regime 3: Extreme ocular/muscle nuisance + high-leverage faulty readout lines
    dict(
        id="F3_extreme_nuis_01",
        family="extreme_ocular_muscle_nuisance",
        seed=5005,
        model_seed=2105,
        C=15, P=4, M=64, K=160, G=128, H=8, S=6, R=6,
        shared_wav=0, corr_rho=0.60, nuis_corr=0.65, nuis_scale=7.5, sig_scale=1.8,
        fault_mode="high_leverage_B", fault_snr=(8.0, 35.0), sigma=0.055, mask_frac=0.28,
    ),
    dict(
        id="F3_extreme_nuis_02",
        family="extreme_ocular_muscle_nuisance",
        seed=5006,
        model_seed=2106,
        C=18, P=6, M=80, K=200, G=180, H=9, S=7, R=7,
        shared_wav=0, corr_rho=0.65, nuis_corr=0.70, nuis_scale=8.0, sig_scale=1.8,
        fault_mode="high_leverage_B", fault_snr=(7.5, 40.0), sigma=0.055, mask_frac=0.28,
    ),
    # Regime 4: Stealth moderate & low-rank drift faulty lines
    dict(
        id="F4_stealth_faults_01",
        family="stealth_and_lowrank_faults",
        seed=5007,
        model_seed=2107,
        C=14, P=5, M=64, K=180, G=130, H=5, S=7, R=8,
        shared_wav=0, corr_rho=0.65, nuis_corr=0.30, nuis_scale=5.0, sig_scale=2.2,
        fault_mode="stealth_mixed", fault_snr=(5.0, 50.0), sigma=0.06, mask_frac=0.25,
    ),
    dict(
        id="F4_stealth_faults_02",
        family="stealth_and_lowrank_faults",
        seed=5008,
        model_seed=2108,
        C=16, P=4, M=72, K=220, G=150, H=6, S=8, R=9,
        shared_wav=0, corr_rho=0.70, nuis_corr=0.35, nuis_scale=5.0, sig_scale=2.0,
        fault_mode="lowrank_drift", fault_snr=(5.5, 22.0), sigma=0.055, mask_frac=0.25,
    ),
    # Regime 5: Heavy contiguous dropout + sharp high-freq transients + zero-spectrum unmasked patches + min boundaries
    dict(
        id="F5_mask_fast_zero_01",
        family="heavy_missing_fast_transients",
        seed=5009,
        model_seed=2109,
        C=12, P=6, M=48, K=128, G=80, H=3, S=5, R=4,
        shared_wav=0, corr_rho=0.55, nuis_corr=0.25, nuis_scale=4.0, sig_scale=2.0,
        fault_mode="mixed", fault_snr=(6.5, 25.0), sigma=0.055, mask_frac=0.38,
        fast_transients=True, zero_patches=True, block_mask=True,
    ),
    dict(
        id="F5_mask_fast_zero_02",
        family="heavy_missing_fast_transients",
        seed=5010,
        model_seed=2110,
        C=20, P=3, M=60, K=160, G=140, H=4, S=6, R=5,
        shared_wav=0, corr_rho=0.60, nuis_corr=0.30, nuis_scale=4.5, sig_scale=2.0,
        fault_mode="mixed", fault_snr=(6.5, 30.0), sigma=0.055, mask_frac=0.38,
        fast_transients=True, zero_patches=True, block_mask=True,
    ),
    # Regime 6: Max-scale high-coherence closely spaced cortical dipoles
    dict(
        id="F6_large_coherence_01",
        family="large_scale_high_coherence",
        seed=5011,
        model_seed=2111,
        C=18, P=7, M=88, K=240, G=220, H=7, S=8, R=7,
        shared_wav=3, corr_rho=0.80, nuis_corr=0.35, nuis_scale=5.0, sig_scale=1.9,
        fault_mode="mixed", fault_snr=(6.0, 30.0), sigma=0.055, mask_frac=0.28,
        clustered_pairs=40,
    ),
    dict(
        id="F6_large_coherence_02",
        family="large_scale_high_coherence",
        seed=5012,
        model_seed=2112,
        C=20, P=8, M=96, K=256, G=256, H=9, S=9, R=8,
        shared_wav=4, corr_rho=0.82, nuis_corr=0.40, nuis_scale=5.5, sig_scale=1.8,
        fault_mode="high_leverage_B", fault_snr=(6.0, 35.0), sigma=0.055, mask_frac=0.30,
        clustered_pairs=50,
    ),
]


def _make_electrodes(C: int, rng: np.random.Generator) -> np.ndarray:
    idx = np.arange(C, dtype=np.float64)
    z = np.linspace(0.95, 0.15, C)
    r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    phi = idx * 2.399963229728653 + rng.uniform(-0.08, 0.08, size=C)
    elec = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1)
    elec /= np.linalg.norm(elec, axis=-1, keepdims=True)
    return elec


def _make_dipole_leadfields(elec: np.ndarray, G: int, rng: np.random.Generator, clustered_pairs: int = 0) -> np.ndarray:
    dips = []
    while len(dips) < G:
        r = rng.uniform(0.58, 0.80)
        z = rng.uniform(0.05, 0.92)
        rho = math.sqrt(max(1.0 - z * z, 0.0))
        phi = rng.uniform(0.0, 2.0 * math.pi)
        pt = np.array([r * rho * math.cos(phi), r * rho * math.sin(phi), r * z])
        dips.append(pt)
        if clustered_pairs > 0 and len(dips) < G and len(dips) <= 2 * clustered_pairs:
            delta = rng.normal(size=3)
            delta = delta / (np.linalg.norm(delta) + 1e-12) * rng.uniform(0.12, 0.18)
            pt2 = pt + delta
            nrm = np.linalg.norm(pt2)
            pt2 = pt2 / nrm * np.clip(nrm, 0.56, 0.82)
            pt2[2] = max(pt2[2], 0.05)
            dips.append(pt2)
    dip = np.stack(dips[:G], axis=0)
    diff = elec[None, :, :] - dip[:, None, :]
    dist = np.linalg.norm(diff, axis=-1, keepdims=True)
    lf = diff / (dist ** 3 + 1e-6)
    lf = lf - lf.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(lf ** 2, axis=(1, 2), keepdims=True)) + 1e-12
    return lf / rms


def _make_waveforms(G: int, P: int, rng: np.random.Generator, shared_wav: int = 0, fast_transients: bool = False) -> np.ndarray:
    T = P * 200
    t = np.arange(T, dtype=np.float64) / 200.0
    wavs = np.zeros((G, T), dtype=np.float64)

    n_templates = shared_wav if shared_wav > 0 else 0
    templates = []
    for _ in range(n_templates):
        t0 = rng.uniform(0.25, P - 0.35)
        bw = rng.uniform(0.06, 0.22)
        freq = rng.uniform(4.0, 18.0)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        w = np.exp(-0.5 * ((t - t0) / bw) ** 2) * np.cos(2.0 * math.pi * freq * (t - t0) + phase)
        t1 = rng.uniform(0.25, P - 0.35)
        bw1 = rng.uniform(0.08, 0.25)
        w = w + 0.55 * np.exp(-0.5 * ((t - t1) / bw1) ** 2) * np.sin(2.0 * math.pi * rng.uniform(3.0, 14.0) * (t - t1))
        w = w / (np.max(np.abs(w)) + 1e-12) * 8.0
        templates.append(w)

    for g in range(G):
        if n_templates > 0 and g < min(G, n_templates * 6):
            wavs[g] = templates[g % n_templates]
        else:
            t0 = rng.uniform(0.2, P - 0.25)
            if fast_transients:
                bw = rng.uniform(0.025, 0.10)
                freq = rng.uniform(18.0, 52.0)
                t1 = rng.uniform(0.25, P - 0.25)
                bw1 = rng.uniform(0.04, 0.14)
                freq1 = rng.uniform(8.0, 28.0)
                w = (
                    np.exp(-0.5 * ((t - t0) / bw) ** 2) * np.cos(2.0 * math.pi * freq * (t - t0) + rng.uniform(0, 6.28))
                    + 0.7 * np.exp(-0.5 * ((t - t1) / bw1) ** 2) * np.sin(2.0 * math.pi * freq1 * (t - t1))
                )
            else:
                bw = rng.uniform(0.07, 0.28)
                freq = rng.uniform(2.5, 22.0)
                t1 = rng.uniform(0.25, P - 0.25)
                bw1 = rng.uniform(0.10, 0.30)
                freq1 = rng.uniform(2.0, 15.0)
                w = (
                    np.exp(-0.5 * ((t - t0) / bw) ** 2) * np.cos(2.0 * math.pi * freq * (t - t0) + rng.uniform(0, 6.28))
                    + 0.5 * np.exp(-0.5 * ((t - t1) / bw1) ** 2) * np.cos(2.0 * math.pi * freq1 * (t - t1) + rng.uniform(0, 6.28))
                )
            wavs[g] = w / (np.max(np.abs(w)) + 1e-12) * 8.0
    return wavs


def _make_nuisance(elec: np.ndarray, H: int, P: int, rng: np.random.Generator) -> np.ndarray:
    C = elec.shape[0]
    T = P * 200
    t = np.arange(T, dtype=np.float64) / 200.0
    out = np.zeros((H, C, P, 200), dtype=np.float64)
    for h in range(H):
        if h % 2 == 0:
            x0 = rng.uniform(-0.4, 0.4)
            topo = np.exp(-2.2 * ((elec[:, 1] - 0.92) ** 2 + (elec[:, 0] - x0) ** 2))
            t0 = rng.uniform(0.3, P - 0.3)
            bw = rng.uniform(0.15, 0.45)
            wav = np.exp(-0.5 * ((t - t0) / bw) ** 2) * (1.0 + 0.3 * np.sin(2.0 * math.pi * rng.uniform(0.8, 3.5) * t))
            if h % 4 == 2:
                topo = elec[:, 0] * np.exp(-1.5 * (elec[:, 1] - 0.8) ** 2)
                wav = np.tanh((t - t0) / 0.12) * np.exp(-0.5 * ((t - t0) / 0.6) ** 2)
        else:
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


def _make_pilot(C: int, P: int, rng: np.random.Generator, zero_unmasked_patches=None) -> np.ndarray:
    T = P * 200
    t = np.arange(T, dtype=np.float64) / 200.0
    freqs = np.fft.rfftfreq(T, d=1.0 / 200.0)
    scale = 1.0 / np.maximum(freqs, 0.8) ** 0.75
    scale[0] = 0.0
    spec = (rng.normal(size=(C, len(freqs))) + 1j * rng.normal(size=(C, len(freqs)))) * scale[None, :]
    sig = np.fft.irfft(spec, n=T, axis=-1)
    sig = sig / (np.std(sig) + 1e-12) * 18.0
    alpha_amp = rng.uniform(4.0, 9.0, size=(C, 1))
    alpha_ph = rng.uniform(0.0, 2.0 * math.pi, size=(C, 1))
    sig = sig + alpha_amp * np.sin(2.0 * math.pi * rng.uniform(9.0, 11.5) * t[None, :] + alpha_ph)
    sig = sig.reshape(1, C, P, 200)
    if zero_unmasked_patches:
        for (c_idx, p_idx) in zero_unmasked_patches:
            if c_idx is None:
                sig[0, :, p_idx, :] = 0.0
            else:
                sig[0, c_idx, p_idx, :] = 0.0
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


def reference_pullback(model, embedded: torch.Tensor, probes: torch.Tensor) -> torch.Tensor:
    """Independently differentiated float32 pullback through TransformerEncoder."""
    M = probes.shape[0]
    emb = embedded.detach().clone().requires_grad_(True)
    enc_out = model.encoder(emb)
    out_list = []
    for m in range(M):
        g = torch.autograd.grad((enc_out[0] * probes[m]).sum(), emb, retain_graph=(m < M - 1))[0][0]
        out_list.append(g.detach())
    return torch.stack(out_list, dim=0)


def reference_transfer(model, pilot: torch.Tensor, mask: torch.Tensor, cotangent: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Independently differentiated float32 -> float64 transfer through PatchEmbedding."""
    M = cotangent.shape[0]
    D = basis.shape[0]
    p = pilot.detach().clone().requires_grad_(True)
    pe_out = model.patch_embedding(p / 100.0, mask)
    gp_list = []
    for m in range(M):
        g = torch.autograd.grad((pe_out[0] * cotangent[m]).sum(), p, retain_graph=(m < M - 1))[0][0]
        gp_list.append(g.detach())
    g_pilot = torch.stack(gp_list, dim=0)
    return g_pilot.reshape(M, -1).double() @ basis.reshape(D, -1).double().T


def build_recording(spec: dict, sensor_fn):
    """Deterministically generate one complete hidden recording and reference ground truth."""
    rng = np.random.default_rng(spec["seed"])
    C, P, M, K, G, H = spec["C"], spec["P"], spec["M"], spec["K"], spec["G"], spec["H"]
    S, R = spec["S"], spec["R"]
    D = 3 * G + H

    # Sanity-check contract bounds
    assert 12 <= C <= 20 and 3 <= P <= 8 and 48 <= M <= 96
    assert 128 <= K <= 256 and 80 <= G <= 256 and 3 <= H <= 9
    assert S > 0 and R > 0 and S < G and S + R + H < M

    ref_model = sensor_fn(spec["model_seed"])

    elec = _make_electrodes(C, rng)
    lf = _make_dipole_leadfields(elec, G, rng, clustered_pairs=spec.get("clustered_pairs", 0))
    wavs = _make_waveforms(
        G, P, rng,
        shared_wav=spec.get("shared_wav", 0),
        fast_transients=spec.get("fast_transients", False),
    )
    nuis = _make_nuisance(elec, H, P, rng)

    basis = np.zeros((D, C, P, 200), dtype=np.float32)
    for g in range(G):
        for ax in range(3):
            basis[3 * g + ax] = (lf[g, :, ax : ax + 1] * wavs[g : g + 1, :]).reshape(C, P, 200).astype(np.float32)
    basis[3 * G :] = nuis.astype(np.float32)

    mask = np.zeros((1, C, P), dtype=bool)
    n_mask = max(2, int(round(C * P * spec["mask_frac"])))
    if spec.get("block_mask", False):
        n_ch_drop = max(1, C // 5)
        drop_chs = rng.choice(C, size=n_ch_drop, replace=False)
        for ch in drop_chs:
            mask[0, ch, :] = True
        rem = max(0, n_mask - int(mask.sum()))
        if rem > 0:
            unm = np.flatnonzero(~mask[0])
            pick = rng.choice(unm, size=min(rem, len(unm)), replace=False)
            mask[0].reshape(-1)[pick] = True
    else:
        pick = rng.choice(C * P, size=n_mask, replace=False)
        mask[0].reshape(-1)[pick] = True

    zero_patches = None
    if spec.get("zero_patches", False):
        unm_pairs = [(c, p) for c in range(C) for p in range(P) if not mask[0, c, p]]
        zero_patches = [unm_pairs[0], unm_pairs[-1]]

    pilot = _make_pilot(C, P, rng, zero_unmasked_patches=zero_patches)

    readout = np.zeros((M, C, P, 200), dtype=np.float32)
    miss_idx = np.argwhere(mask[0])
    Q = len(miss_idx)
    raw_ro = rng.standard_normal((M, Q * 200)).astype(np.float64)
    U_ro, _, _ = np.linalg.svd(raw_ro.T, full_matrices=False)
    ro_orth = U_ro.T.astype(np.float32)
    for idx_q, (c_i, p_i) in enumerate(miss_idx):
        readout[:, c_i, p_i, :] = ro_orth[:, idx_q * 200 : (idx_q + 1) * 200] * math.sqrt(Q * 200 / M)

    pilot_t = torch.from_numpy(pilot)
    mask_t = torch.from_numpy(mask)
    readout_t = torch.from_numpy(readout)
    basis_t = torch.from_numpy(basis)

    with torch.no_grad():
        emb0 = ref_model.patch_embedding(pilot_t / 100.0, mask_t)
        probes0 = readout_t @ ref_model.proj_out[0].weight
    cot_ref = reference_pullback(ref_model, emb0, probes0)
    resp_ref = reference_transfer(ref_model, pilot_t, mask_t, cot_ref, basis_t)

    R_mat = resp_ref.numpy()
    A = R_mat[:, : 3 * G]
    B = R_mat[:, 3 * G :]

    block_norms = np.array([np.linalg.svd(A[:, 3 * g : 3 * g + 3], compute_uv=False)[1] for g in range(G)])
    eligible = np.where(block_norms > np.percentile(block_norms, 25))[0]
    if spec.get("shared_wav", 0) > 0:
        shared_el = [g for g in eligible if g < min(G, spec["shared_wav"] * 6)]
        other_el = [g for g in eligible if g >= min(G, spec["shared_wav"] * 6)]
        n_sh = min(len(shared_el), max(2, S // 2))
        s1 = rng.choice(shared_el, size=n_sh, replace=False).tolist()
        s2 = rng.choice(other_el, size=S - n_sh, replace=False).tolist()
        support = sorted(s1 + s2)
    else:
        support = sorted(rng.choice(eligible, size=S, replace=False).tolist())

    D_dirs = []
    for g in support:
        _, _, Vt = np.linalg.svd(A[:, 3 * g : 3 * g + 3], full_matrices=False)
        w = rng.normal(size=3) * np.array([1.0, 0.85, 0.5])
        d = Vt.T @ w
        d /= np.linalg.norm(d)
        D_dirs.append(d)

    rho = spec["corr_rho"]
    Cov_W = np.eye(S)
    for i in range(0, S - 1, 2):
        Cov_W[i, i + 1] = rho
        Cov_W[i + 1, i] = rho
    if S >= 4:
        for i in range(0, S - 2, 2):
            Cov_W[i, i + 2] = 0.45 * rho
            Cov_W[i + 2, i] = 0.45 * rho
    eigvals, eigvecs = np.linalg.eigh(Cov_W)
    eigvals = np.maximum(eigvals, 0.05)
    L_W = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
    W_act = (L_W @ rng.standard_normal((S, K))) * spec["sig_scale"]

    X_true = np.zeros((3 * G, K), dtype=np.float64)
    for i, g in enumerate(support):
        X_true[3 * g : 3 * g + 3, :] = np.outer(D_dirs[i], W_act[i])

    b_miss = basis[: 3 * G][:, mask[0], :].astype(np.float64)
    act_cols = [3 * g + ax for g in support for ax in range(3)]
    W_miss_true = np.tensordot(b_miss[act_cols], X_true[act_cols], axes=([0], [0]))
    max_v = float(np.max(np.abs(W_miss_true)))
    max_x = float(np.max(np.abs(X_true)))
    shrink = min(1.0, 58.0 / (max_v + 1e-12), 11.0 / (max_x + 1e-12))
    if shrink < 1.0:
        W_act *= shrink
        X_true *= shrink

    U_indep = rng.standard_normal((H, K))
    mix_M = rng.standard_normal((H, S)) / math.sqrt(S)
    nuis_corr = spec["nuis_corr"]
    U_raw = math.sqrt(1.0 - nuis_corr ** 2) * U_indep + nuis_corr * (mix_M @ (W_act / (np.std(W_act) + 1e-12)))
    U_true = U_raw * spec["nuis_scale"]
    max_u = float(np.max(np.abs(U_true)))
    if max_u > 24.0:
        U_true *= 24.0 / max_u

    sigma = float(spec["sigma"])
    mode = spec["fault_mode"]
    if mode == "high_leverage_B":
        Q_B, _ = np.linalg.qr(B)
        lev_B = np.sum(Q_B ** 2, axis=1)
        order = np.argsort(-lev_B)
        n_top = max(1, (R + 1) // 2)
        f1 = order[:n_top].tolist()
        f2 = rng.choice(order[n_top : M // 2 + n_top], size=R - n_top, replace=False).tolist()
        fault_idx = sorted(f1 + f2)
    else:
        fault_idx = sorted(rng.choice(M, size=R, replace=False).tolist())
    healthy_idx = [m for m in range(M) if m not in fault_idx]

    F_true = np.zeros((M, K), dtype=np.float64)
    lo_snr, hi_snr = spec["fault_snr"]
    for idx_r, r_row in enumerate(fault_idx):
        amp = sigma * np.geomspace(lo_snr, hi_snr, R)[idx_r]
        if mode == "lowrank_drift":
            t_k = np.linspace(-1.0, 1.0, K)
            v1 = np.sin(2.5 * t_k + idx_r) + 0.5 * t_k
            v2 = W_act[idx_r % S] / (np.std(W_act[idx_r % S]) + 1e-12)
            v3 = U_true[idx_r % H] / (np.std(U_true[idx_r % H]) + 1e-12)
            pat = 0.45 * v1 + 0.35 * v2 + 0.25 * v3 + 0.2 * rng.standard_normal(K)
            pat /= np.std(pat) + 1e-12
            F_true[r_row] = amp * pat
        elif mode == "stealth_mixed":
            if idx_r < R // 2:
                pat = 0.6 * (W_act[idx_r % S] / (np.std(W_act[idx_r % S]) + 1e-12)) + 0.8 * rng.standard_normal(K)
                pat /= np.std(pat) + 1e-12
                F_true[r_row] = amp * pat
            else:
                pat = rng.standard_normal(K) * (1.0 + 2.0 * (rng.random(K) < 0.25))
                pat /= np.std(pat) + 1e-12
                F_true[r_row] = amp * pat
        else:
            pat = rng.standard_normal(K)
            if idx_r % 2 == 0:
                pat = 0.5 * pat + 0.5 * (U_true[idx_r % H] / (np.std(U_true[idx_r % H]) + 1e-12))
            pat /= np.std(pat) + 1e-12
            F_true[r_row] = amp * pat

    noise = rng.standard_normal((M, K)) * sigma
    data = A @ X_true + B @ U_true + F_true + noise

    denoms = compute_crlb_denominators(A, B, basis[: 3 * G], mask[0], support, D_dirs, W_act, healthy_idx)

    return {
        "spec": spec,
        "pilot": pilot_t,
        "mask": mask_t,
        "readout": readout_t,
        "basis": basis_t,
        "cot_ref": cot_ref,
        "resp_ref": resp_ref,
        "A": A,
        "B": B,
        "data": torch.from_numpy(data),
        "data_np": data,
        "sigma": sigma,
        "X_true": X_true,
        "U_true": U_true,
        "support": support,
        "fault_idx": fault_idx,
        "denoms": denoms,
    }
