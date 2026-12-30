import sys, time, math
import numpy as np
import torch

sys.path.insert(0, '/work')
sys.path.insert(0, '/ctrl')

from bench import sensor
from proto_lib import (
    _make_electrodes, _make_dipole_leadfields, _make_waveforms,
    _make_nuisance, _make_pilot, exact_reference_calibration,
    compute_crlb_denominators,
)

# 12 recordings across 6 distinct adversarial clinical/physical regimes
SPECS = [
    # Family 1: Strongly correlated drives & identical waveforms across sites
    dict(id="F1_corr_shared_01", family="correlated_shared_waveforms", seed=5001, model_seed=2101,
         C=14, P=4, M=56, K=160, G=110, H=4, S=6, R=4,
         shared_wav=3, corr_rho=0.90, nuis_corr=0.25, nuis_scale=3.5, sig_scale=2.2,
         fault_mode="mixed", fault_snr=(7.0, 28.0), sigma=0.06, mask_frac=0.25),
    dict(id="F1_corr_shared_02", family="correlated_shared_waveforms", seed=5002, model_seed=2102,
         C=16, P=5, M=64, K=192, G=140, H=5, S=8, R=5,
         shared_wav=4, corr_rho=0.92, nuis_corr=0.30, nuis_scale=4.0, sig_scale=2.0,
         fault_mode="mixed", fault_snr=(6.5, 25.0), sigma=0.055, mask_frac=0.26),

    # Family 2: Overloaded rank-1 geometry (3S + H >= M - R while S + R + H < M!)
    dict(id="F2_overloaded_r1_01", family="overloaded_rank1_geometry", seed=5003, model_seed=2103,
         C=16, P=5, M=52, K=192, G=120, H=6, S=14, R=5,
         shared_wav=2, corr_rho=0.70, nuis_corr=0.20, nuis_scale=3.5, sig_scale=1.6,
         fault_mode="mixed", fault_snr=(7.0, 30.0), sigma=0.045, mask_frac=0.25),
    dict(id="F2_overloaded_r1_02", family="overloaded_rank1_geometry", seed=5004, model_seed=2104,
         C=18, P=6, M=60, K=224, G=150, H=7, S=16, R=6,
         shared_wav=2, corr_rho=0.75, nuis_corr=0.25, nuis_scale=3.5, sig_scale=1.5,
         fault_mode="mixed", fault_snr=(7.0, 30.0), sigma=0.045, mask_frac=0.25),

    # Family 3: Extreme ocular/muscle nuisance + high-leverage faulty lines
    dict(id="F3_extreme_nuis_01", family="extreme_ocular_muscle_nuisance", seed=5005, model_seed=2105,
         C=15, P=4, M=64, K=160, G=128, H=8, S=6, R=6,
         shared_wav=0, corr_rho=0.60, nuis_corr=0.65, nuis_scale=7.5, sig_scale=1.8,
         fault_mode="high_leverage_B", fault_snr=(8.0, 35.0), sigma=0.055, mask_frac=0.28),
    dict(id="F3_extreme_nuis_02", family="extreme_ocular_muscle_nuisance", seed=5006, model_seed=2106,
         C=18, P=6, M=80, K=200, G=180, H=9, S=7, R=7,
         shared_wav=0, corr_rho=0.65, nuis_corr=0.70, nuis_scale=8.0, sig_scale=1.8,
         fault_mode="high_leverage_B", fault_snr=(7.5, 40.0), sigma=0.055, mask_frac=0.28),

    # Family 4: Stealth moderate & low-rank correlated faulty readout lines
    dict(id="F4_stealth_faults_01", family="stealth_and_lowrank_faults", seed=5007, model_seed=2107,
         C=14, P=5, M=64, K=180, G=130, H=5, S=7, R=8,
         shared_wav=0, corr_rho=0.65, nuis_corr=0.30, nuis_scale=5.0, sig_scale=2.2,
         fault_mode="stealth_mixed", fault_snr=(5.0, 50.0), sigma=0.06, mask_frac=0.25),
    dict(id="F4_stealth_faults_02", family="stealth_and_lowrank_faults", seed=5008, model_seed=2108,
         C=16, P=4, M=72, K=220, G=150, H=6, S=8, R=9,
         shared_wav=0, corr_rho=0.70, nuis_corr=0.35, nuis_scale=5.0, sig_scale=2.0,
         fault_mode="lowrank_drift", fault_snr=(5.5, 22.0), sigma=0.055, mask_frac=0.25),

    # Family 5: Heavy missing patches + fast high-freq transients + zero-spectrum unmasked patches + min boundaries
    dict(id="F5_mask_fast_zero_01", family="heavy_missing_fast_transients", seed=5009, model_seed=2109,
         C=12, P=6, M=48, K=128, G=80, H=3, S=5, R=4,
         shared_wav=0, corr_rho=0.55, nuis_corr=0.25, nuis_scale=4.0, sig_scale=2.0,
         fault_mode="mixed", fault_snr=(6.5, 25.0), sigma=0.055, mask_frac=0.38,
         fast_transients=True, zero_patches=True, block_mask=True),
    dict(id="F5_mask_fast_zero_02", family="heavy_missing_fast_transients", seed=5010, model_seed=2110,
         C=20, P=3, M=60, K=160, G=140, H=4, S=6, R=5,
         shared_wav=0, corr_rho=0.60, nuis_corr=0.30, nuis_scale=4.5, sig_scale=2.0,
         fault_mode="mixed", fault_snr=(6.5, 30.0), sigma=0.055, mask_frac=0.38,
         fast_transients=True, zero_patches=True, block_mask=True),

    # Family 6: Max-scale high-coherence closely-spaced cortical sites (up to C=20, P=8, M=96, K=256, G=256, H=9)
    dict(id="F6_large_coherence_01", family="large_scale_high_coherence", seed=5011, model_seed=2111,
         C=18, P=7, M=88, K=240, G=220, H=7, S=8, R=7,
         shared_wav=3, corr_rho=0.80, nuis_corr=0.35, nuis_scale=5.0, sig_scale=1.9,
         fault_mode="mixed", fault_snr=(6.0, 30.0), sigma=0.055, mask_frac=0.28,
         clustered_pairs=40),
    dict(id="F6_large_coherence_02", family="large_scale_high_coherence", seed=5012, model_seed=2112,
         C=20, P=8, M=96, K=256, G=256, H=9, S=9, R=8,
         shared_wav=4, corr_rho=0.82, nuis_corr=0.40, nuis_scale=5.5, sig_scale=1.8,
         fault_mode="high_leverage_B", fault_snr=(6.0, 35.0), sigma=0.055, mask_frac=0.30,
         clustered_pairs=50),
]


def build_recording(spec):
    rng = np.random.default_rng(spec["seed"])
    C, P, M, K, G, H = spec["C"], spec["P"], spec["M"], spec["K"], spec["G"], spec["H"]
    S, R = spec["S"], spec["R"]
    D = 3 * G + H
    model = sensor(spec["model_seed"])

    elec = _make_electrodes(C, rng)
    lf = _make_dipole_leadfields(elec, G, rng, clustered_pairs=spec.get("clustered_pairs", 0))
    wavs = _make_waveforms(G, P, rng, shared_waveform_groups=spec.get("shared_wav", 0),
                           fast_transients=spec.get("fast_transients", False))
    nuis = _make_nuisance(elec, H, P, rng)

    basis = np.zeros((D, C, P, 200), dtype=np.float32)
    for g in range(G):
        for ax in range(3):
            basis[3 * g + ax] = (lf[g, :, ax:ax + 1] * wavs[g:g + 1, :]).reshape(C, P, 200).astype(np.float32)
    basis[3 * G:] = nuis.astype(np.float32)

    # Mask
    mask = np.zeros((1, C, P), dtype=bool)
    n_mask = max(2, int(round(C * P * spec["mask_frac"])))
    if spec.get("block_mask", False):
        # Contiguous channel dropout + temporal block dropout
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
        # Pick 2 unmasked (c, p) patches to be strictly zero (CAR-preserving)
        unm_pairs = [(c, p) for c in range(C) for p in range(P) if not mask[0, c, p]]
        zero_patches = [unm_pairs[0], unm_pairs[-1]]

    pilot = _make_pilot(C, P, rng, zero_unmasked_patches=zero_patches)

    # Readout supported on missing patches, well-conditioned rows
    readout = np.zeros((M, C, P, 200), dtype=np.float32)
    miss_idx = np.argwhere(mask[0])  # (Q, 2)
    Q = len(miss_idx)
    raw_ro = rng.standard_normal((M, Q * 200)).astype(np.float64)
    # Orthonormalize readout rows for clean telemetry conditioning
    U_ro, _, _ = np.linalg.svd(raw_ro.T, full_matrices=False)
    ro_orth = U_ro.T.astype(np.float32)  # (M, Q*200)
    for idx_q, (c_i, p_i) in enumerate(miss_idx):
        readout[:, c_i, p_i, :] = ro_orth[:, idx_q * 200:(idx_q + 1) * 200] * math.sqrt(Q * 200 / M)

    pilot_t = torch.from_numpy(pilot)
    mask_t = torch.from_numpy(mask)
    readout_t = torch.from_numpy(readout)
    basis_t = torch.from_numpy(basis)

    cot_ref, resp_ref = exact_reference_calibration(model, pilot_t, mask_t, readout_t, basis_t)
    R_mat = resp_ref.numpy()
    A = R_mat[:, :3 * G]
    B = R_mat[:, 3 * G:]

    # Choose S active groups with good signal visibility on unmasked patches
    block_norms = np.array([np.linalg.svd(A[:, 3 * g:3 * g + 3], compute_uv=False)[1] for g in range(G)])
    eligible = np.where(block_norms > np.percentile(block_norms, 25))[0]
    if spec.get("shared_wav", 0) > 0:
        # Ensure at least half of active groups come from shared-waveform sites!
        shared_el = [g for g in eligible if g < min(G, spec["shared_wav"] * 6)]
        other_el = [g for g in eligible if g >= min(G, spec["shared_wav"] * 6)]
        n_sh = min(len(shared_el), max(2, S // 2))
        s1 = rng.choice(shared_el, size=n_sh, replace=False).tolist()
        s2 = rng.choice(other_el, size=S - n_sh, replace=False).tolist()
        support = sorted(s1 + s2)
    else:
        support = sorted(rng.choice(eligible, size=S, replace=False).tolist())

    # Active dipole orientations d_i (unit 3-vectors)
    D_dirs = []
    for g in support:
        # Avoid nearly-null direction of A_g
        _, sv, Vt = np.linalg.svd(A[:, 3 * g:3 * g + 3], full_matrices=False)
        w = rng.normal(size=3) * np.array([1.0, 0.85, 0.5])
        d = Vt.T @ w
        d /= np.linalg.norm(d)
        D_dirs.append(d)

    # Active drives W_act (S, K) with strong pairwise/cluster correlation + full row rank
    rho = spec["corr_rho"]
    # Build block-correlated covariance across S active sources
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
    Z_w = rng.standard_normal((S, K))
    W_act = (L_W @ Z_w) * spec["sig_scale"]
    # Scale drives so |X| <= 12 and |W(X)| <= 60 uV (generous margin below 25 and 100 uV!)
    X_true = np.zeros((3 * G, K), dtype=np.float64)
    for i, g in enumerate(support):
        X_true[3 * g:3 * g + 3, :] = np.outer(D_dirs[i], W_act[i])

    # Check missing voltage amplitude
    b_miss = basis[:3 * G][:, mask[0], :].astype(np.float64)  # (3G, Q, 200)
    act_cols = [3 * g + ax for g in support for ax in range(3)]
    W_miss_true = np.tensordot(b_miss[act_cols], X_true[act_cols], axes=([0], [0]))  # (Q, 200, K)
    max_v = float(np.max(np.abs(W_miss_true)))
    max_x = float(np.max(np.abs(X_true)))
    shrink = min(1.0, 58.0 / (max_v + 1e-12), 11.0 / (max_x + 1e-12))
    if shrink < 1.0:
        W_act *= shrink
        X_true *= shrink
        W_miss_true *= shrink

    # Nuisance U_true (H, K) partially correlated with neural drives
    U_indep = rng.standard_normal((H, K))
    mix_M = rng.standard_normal((H, S)) / math.sqrt(S)
    nuis_corr = spec["nuis_corr"]
    U_raw = math.sqrt(1.0 - nuis_corr ** 2) * U_indep + nuis_corr * (mix_M @ (W_act / (np.std(W_act) + 1e-12)))
    U_true = U_raw * spec["nuis_scale"]
    max_u = float(np.max(np.abs(U_true)))
    if max_u > 24.0:
        U_true *= 24.0 / max_u

    # Faulty rows F_true (M, K) supported on R rows
    sigma = spec["sigma"]
    mode = spec["fault_mode"]
    if mode == "high_leverage_B":
        # Pick faulty rows among highest leverage rows of B!
        Q_B, _ = np.linalg.qr(B)
        lev_B = np.sum(Q_B ** 2, axis=1)
        order = np.argsort(-lev_B)
        # Take top R//2 highest-leverage rows + random from top half
        n_top = max(1, (R + 1) // 2)
        f1 = order[:n_top].tolist()
        f2 = rng.choice(order[n_top:M // 2 + n_top], size=R - n_top, replace=False).tolist()
        fault_idx = sorted(f1 + f2)
    else:
        fault_idx = sorted(rng.choice(M, size=R, replace=False).tolist())
    healthy_idx = [m for m in range(M) if m not in fault_idx]

    F_true = np.zeros((M, K), dtype=np.float64)
    lo_snr, hi_snr = spec["fault_snr"]
    for idx_r, r_row in enumerate(fault_idx):
        amp = sigma * np.geomspace(lo_snr, hi_snr, R)[idx_r]
        if mode == "lowrank_drift":
            # Low-rank correlated drift + temporal pattern correlated with drives/nuisance
            t_k = np.linspace(-1.0, 1.0, K)
            v1 = np.sin(2.5 * t_k + idx_r) + 0.5 * t_k
            v2 = W_act[idx_r % S] / (np.std(W_act[idx_r % S]) + 1e-12)
            v3 = U_true[idx_r % H] / (np.std(U_true[idx_r % H]) + 1e-12)
            pat = 0.45 * v1 + 0.35 * v2 + 0.25 * v3 + 0.2 * rng.standard_normal(K)
            pat = pat / (np.std(pat) + 1e-12)
            F_true[r_row] = amp * pat
        elif mode == "stealth_mixed":
            if idx_r < R // 2:
                # Stealth low-rank moderate fault
                pat = 0.6 * (W_act[idx_r % S] / (np.std(W_act[idx_r % S]) + 1e-12)) + 0.8 * rng.standard_normal(K)
                pat /= np.std(pat) + 1e-12
                F_true[r_row] = amp * pat
            else:
                # Large bursty corruption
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

    denoms, cond = compute_crlb_denominators(A, B, basis[:3 * G], mask[0], support, D_dirs, W_act, healthy_idx)

    return dict(
        spec=spec, model=model, pilot=pilot_t, mask=mask_t, readout=readout_t, basis=basis_t,
        cot_ref=cot_ref, resp_ref=resp_ref, A=A, B=B, data=data, sigma=sigma,
        X_true=X_true, U_true=U_true, F_true=F_true, support=support, D_dirs=D_dirs,
        W_act=W_act, fault_idx=fault_idx, healthy_idx=healthy_idx, denoms=denoms, cond=cond,
        max_v=float(np.max(np.abs(W_miss_true))), max_x=float(np.max(np.abs(X_true))),
        max_u=float(np.max(np.abs(U_true))),
    )


def evaluate_solution(rec, Xhat, Uhat):
    A, B, data = rec["A"], rec["B"], rec["data"]
    X_true, U_true = rec["X_true"], rec["U_true"]
    G, H, S, R = rec["spec"]["G"], rec["spec"]["H"], rec["spec"]["S"], rec["spec"]["R"]
    sigma = rec["sigma"]
    mask0 = rec["mask"][0].numpy()
    basis_neural = rec["basis"][:3 * G].numpy().astype(np.float64)

    # Hard check 1
    nz_blocks = []
    max_s2_ratio = 0.0
    for g in range(G):
        blk = Xhat[3 * g:3 * g + 3]
        if np.any(blk != 0.0):
            nz_blocks.append(g)
            sv = np.linalg.svd(blk, compute_uv=False)
            if sv[0] > 0:
                max_s2_ratio = max(max_s2_ratio, float(sv[1] / sv[0]))
    hc1_ok = (len(nz_blocks) == S and max_s2_ratio <= 1e-6
              and float(np.max(np.abs(Xhat))) <= 25.0
              and float(np.max(np.abs(Uhat))) <= 40.0)

    # Hard check 2
    b_miss = basis_neural[:, mask0, :]  # (3G, Q, 200)
    if nz_blocks:
        nz_cols = [3 * g + ax for g in nz_blocks for ax in range(3)]
        W_hat = np.tensordot(b_miss[nz_cols], Xhat[nz_cols], axes=([0], [0]))
        max_v_hat = float(np.max(np.abs(W_hat)))
    else:
        max_v_hat = 0.0
    hc2_ok = max_v_hat <= 100.0

    # Hard check 3
    res = data - A @ Xhat - B @ Uhat
    row_norms = np.linalg.norm(res, axis=1)
    # Descending norm, smaller index first for exact ties
    ranked = sorted(range(len(row_norms)), key=lambda i: (-row_norms[i], i))
    hc3_ok = set(ranked[:R]) == set(rec["fault_idx"])

    # 5 noise-normalized errors
    dX = Xhat - X_true
    dU = Uhat - U_true
    d_nz = [g for g in range(G) if np.any(dX[3 * g:3 * g + 3] != 0.0)]
    if d_nz:
        d_cols = [3 * g + ax for g in d_nz for ax in range(3)]
        W_err = np.tensordot(b_miss[d_cols], dX[d_cols], axes=([0], [0]))
        dW_err = np.diff(W_err, axis=1)
        n_W = float(np.linalg.norm(W_err))
        n_dW = float(np.linalg.norm(dW_err))
    else:
        n_W = 0.0
        n_dW = 0.0
    errs = {
        'missing_voltage': n_W / (sigma * rec["denoms"]['missing_voltage']),
        'fast_changes': n_dW / (sigma * rec["denoms"]['fast_changes']),
        'source_components': float(np.linalg.norm(dX)) / (sigma * rec["denoms"]['source_components']),
        'nuisance_separation': float(np.linalg.norm(B @ dU)) / (sigma * rec["denoms"]['nuisance_separation']),
        'clean_neural_telemetry': float(np.linalg.norm(A @ dX)) / (sigma * rec["denoms"]['clean_neural_telemetry']),
    }
    return dict(
        hc1=hc1_ok, hc2=hc2_ok, hc3=hc3_ok,
        supp_exact=(set(nz_blocks) == set(rec["support"])),
        errs=errs, max_err=max(errs.values()),
    )


def clairvoyant_rank1_mle(rec):
    """Exact rank-1 MLE given true support and true healthy rows (ALS / VarPro)."""
    A, B, Y = rec["A"], rec["B"], rec["data"]
    support, healthy = rec["support"], rec["healthy_idx"]
    G, H, S, K = rec["spec"]["G"], rec["spec"]["H"], rec["spec"]["S"], rec["spec"]["K"]
    A_H = A[healthy]
    B_H = B[healthy]
    Y_H = Y[healthy]

    # Init directions at truth (to test local MLE convergence)
    D_cur = [d.copy() for d in rec["D_dirs"]]
    for _ in range(40):
        # Solve linear least squares for W and U given D_cur
        C_H = np.column_stack([A_H[:, 3 * g:3 * g + 3] @ D_cur[i] for i, g in enumerate(support)] + [B_H])
        WU, _, _, _ = np.linalg.lstsq(C_H, Y_H, rcond=None)
        W_cur = WU[:S]
        U_cur = WU[S:]
        # Block coordinate / joint Gauss-Newton update of each D_cur[i]
        # Exact joint linear update for all 3*S direction entries?
        # Wait: fixing W_cur, Y_H - B_H U_cur = sum_i (A_{H,g_i} d_i) w_i^T is LINEAR in (d_1, ..., d_S)!!
        # Let's solve the exact joint linear system for vec(D_cur) and U_cur!
        # Actually, project out B_H first: P_Bperp (Y_H) = sum_i (P_Bperp A_{H,g_i} d_i) w_i^T
        Q_B, _ = np.linalg.qr(B_H)
        Y_p = Y_H - Q_B @ (Q_B.T @ Y_H)
        # Orthonormalize W_cur rows to compress K -> S!
        Q_W, R_W = np.linalg.qr(W_cur.T)  # (K, S), W_cur = R_W.T @ Q_W.T
        Y_pw = Y_p @ Q_W  # (MR, S)
        # Build (MR*S) x (3*S) linear system for all d_i simultaneously!
        MR = len(healthy)
        M_sys = np.zeros((MR * S, 3 * S), dtype=np.float64)
        for i, g in enumerate(support):
            Ap = A_H[:, 3 * g:3 * g + 3] - Q_B @ (Q_B.T @ A_H[:, 3 * g:3 * g + 3])
            for j in range(S):
                M_sys[j * MR:(j + 1) * MR, 3 * i:3 * i + 3] = Ap * R_W[j, i]
        d_vec, _, _, _ = np.linalg.lstsq(M_sys, Y_pw.ravel(order='F'), rcond=None)
        for i in range(S):
            di = d_vec[3 * i:3 * i + 3]
            D_cur[i] = di / (np.linalg.norm(di) + 1e-15)

    C_H = np.column_stack([A_H[:, 3 * g:3 * g + 3] @ D_cur[i] for i, g in enumerate(support)] + [B_H])
    WU, _, _, _ = np.linalg.lstsq(C_H, Y_H, rcond=None)
    W_cur, U_cur = WU[:S], WU[S:]
    Xhat = np.zeros((3 * G, K), dtype=np.float64)
    for i, g in enumerate(support):
        Xhat[3 * g:3 * g + 3] = np.outer(D_cur[i], W_cur[i])
    return Xhat, U_cur


def strong_baseline_3dof_huber(rec):
    """Strong competent baseline 4A: Huber-IRLS fault rejection + Group-OMP + 3-DoF OLS + SVD rank-1 truncation."""
    A, B, Y = rec["A"], rec["B"], rec["data"]
    G, H, S, R = rec["spec"]["G"], rec["spec"]["H"], rec["spec"]["S"], rec["spec"]["R"]
    M, K = Y.shape

    # Step 1: Robust fault detection via Huber-IRLS low-rank (rank S+H) + nuisance projection
    weights = np.ones(M)
    for _ in range(10):
        sw = np.sqrt(weights)[:, None]
        # Weighted rank-(S+H) SVD approximation
        Yw = sw * Y
        U_s, s_s, Vt_s = np.linalg.svd(Yw, full_matrices=False)
        k_r = min(S + H, M - R - 1)
        Y_lr = (U_s[:, :k_r] * s_s[:k_r]) @ Vt_s[:k_r]
        res = Y - Y_lr / (sw + 1e-12)
        rn = np.linalg.norm(res, axis=1)
        med = np.median(rn) + 1e-12
        weights = np.minimum(1.0, (1.5 * med) / (rn + 1e-12))
    fault_est = set(np.argsort(-rn)[:R].tolist())
    healthy = [m for m in range(M) if m not in fault_est]

    # Step 2: Project out B on healthy rows, run 3-DoF Block-OMP for S groups
    A_H, B_H, Y_H = A[healthy], B[healthy], Y[healthy]
    Q_B, _ = np.linalg.qr(B_H)
    Y_res = Y_H - Q_B @ (Q_B.T @ Y_H)
    # Pre-orthonormalize each group's 3 cols after projecting out B_H
    A_proj = A_H - Q_B @ (Q_B.T @ A_H)
    Qs = []
    for g in range(G):
        Qg, _ = np.linalg.qr(A_proj[:, 3 * g:3 * g + 3])
        Qs.append(Qg)

    selected = []
    for _ in range(S):
        best_g, best_sc = -1, -1.0
        for g in range(G):
            if g in selected:
                continue
            sc = np.linalg.norm(Qs[g].T @ Y_res, 'fro')
            if sc > best_sc:
                best_sc = sc
                best_g = g
        selected.append(best_g)
        cols = [3 * g + ax for g in selected for ax in range(3)]
        C_sub = np.hstack([A_proj[:, cols]])
        coef, _, _, _ = np.linalg.lstsq(C_sub, Y_H - Q_B @ (Q_B.T @ Y_H), rcond=None)
        Y_res = (Y_H - Q_B @ (Q_B.T @ Y_H)) - C_sub @ coef

    # Step 3: 3-DoF OLS on healthy rows + rank-1 SVD truncation of each block + refit U
    cols = [3 * g + ax for g in selected for ax in range(3)]
    Design = np.hstack([A_H[:, cols], B_H])
    sol, _, _, _ = np.linalg.lstsq(Design, Y_H, rcond=None)
    Xhat = np.zeros((3 * G, K), dtype=np.float64)
    for i, g in enumerate(selected):
        blk = sol[3 * i:3 * i + 3]
        u, s, vt = np.linalg.svd(blk, full_matrices=False)
        Xhat[3 * g:3 * g + 3] = s[0] * np.outer(u[:, 0], vt[0])
    # Refit U on healthy rows
    Uhat, _, _, _ = np.linalg.lstsq(B_H, Y_H - A_H @ Xhat, rcond=None)
    return Xhat, Uhat


if __name__ == "__main__":
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    mle_ratios = {k: [] for k in ['missing_voltage', 'fast_changes', 'source_components', 'nuisance_separation', 'clean_neural_telemetry']}
    b4a_ratios = {k: [] for k in mle_ratios}
    b4a_fails = []

    print(f"{'ID':22s} | {'condCH':6s} {'condJW':6s} | {'MLE max':7s} {'HC':3s} | {'B4A max':8s} {'sup':3s} {'hc3':3s}")
    print("-" * 82)
    for spec in SPECS:
        rec = build_recording(spec)
        Xm, Um = clairvoyant_rank1_mle(rec)
        em = evaluate_solution(rec, Xm, Um)
        for k, v in em['errs'].items():
            mle_ratios[k].append(v)

        Xb, Ub = strong_baseline_3dof_huber(rec)
        eb = evaluate_solution(rec, Xb, Ub)
        for k, v in eb['errs'].items():
            b4a_ratios[k].append(v)
        b4a_ok = eb['hc1'] and eb['hc2'] and eb['hc3'] and eb['max_err'] <= 1.29
        if not b4a_ok:
            b4a_fails.append(spec['family'])

        hc_str = f"{int(em['hc1'])}{int(em['hc2'])}{int(em['hc3'])}"
        print(f"{spec['id']:22s} | {rec['cond']['cond_CH']:6.2f} {rec['cond']['cond_JW']:6.2f} | "
              f"{em['max_err']:7.4f} {hc_str:3s} | {eb['max_err']:8.3f} {int(eb['supp_exact']):3d} {int(eb['hc3']):3d}")

    print("\nMLE mean ratios:", {k: round(float(np.mean(v)), 4) for k, v in mle_ratios.items()})
    print("MLE max  ratios:", {k: round(float(np.max(v)), 4) for k, v in mle_ratios.items()})
    print("B4A mean ratios:", {k: round(float(np.mean(v)), 3) for k, v in b4a_ratios.items()})
    print("B4A failed families:", sorted(set(b4a_fails)), f"({len(b4a_fails)}/12 recs)")
    print(f"Elapsed: {time.perf_counter()-t0:.1f}s")
