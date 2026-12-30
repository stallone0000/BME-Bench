"""Independent deterministic 4D cardiac cine suite generator (12 sequences, 6 regimes)."""
import numpy as np

T_FRAMES = 7
D_SLICES = 15
H_ROWS = 36
W_COLS = 38
N_ELEMS = 144
M_NODES = 24


def build_records_from_params(center, width, basis, weights, d_t, s_t, a):
    """Build (N, 16) C-contiguous records for one frame strictly per CONTRACT.md."""
    U = weights @ d_t
    F = weights @ s_t
    c = center + U
    w = width * F
    Sigma = np.einsum("nij,nj,nkj->nik", basis, w * w, basis)
    P = np.einsum("nij,nj,nkj->nik", basis, 1.0 / (w * w), basis)
    hb = 3.75 * np.sqrt(np.diagonal(Sigma, axis1=1, axis2=2))
    rec = np.zeros((len(a), 16), dtype=np.float64)
    rec[:, 0:3] = c
    rec[:, 3] = a
    rec[:, 4:13] = P.reshape(len(a), 9)
    rec[:, 13:16] = hb
    return np.ascontiguousarray(rec, dtype=np.float64)


def compute_jacobian_det(spatial, d_all):
    """Compute J[t, n] = det(I + sum_m d[t, m, i] * spatial[n, m, j])."""
    T = d_all.shape[0]
    N = spatial.shape[0]
    J = np.empty((T, N), dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)[None, :, :]
    for t in range(T):
        M_mat = np.einsum("mi,nmj->nij", d_all[t], spatial)
        J[t] = np.linalg.det(eye3 + M_mat)
    return J


def compute_Q(valid, mix):
    """Compute effective acquisition quality factor Q per CONTRACT.md."""
    mix_sq = np.sum(mix * mix, axis=-1).T  # (T, D)
    eff = valid.astype(np.float64) * mix_sq[:, :, None, None]
    return float(np.sqrt(np.mean(eff)))


def _rotation_matrix_from_tilt(tilt_x, tilt_y):
    cx, sx = np.cos(tilt_x), np.sin(tilt_x)
    cy, sy = np.cos(tilt_y), np.sin(tilt_y)
    Rx = np.array([[cx, -sx, 0.0], [sx, cx, 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]])
    return Ry @ Rx


def _make_anatomy(rng, spacing, r_base, r_apex, z_half, tilt_deg, width_base, rad_ctrl, layout_mode):
    fov = np.array([(D_SLICES - 1) * spacing[0],
                    (H_ROWS - 1) * spacing[1],
                    (W_COLS - 1) * spacing[2]], dtype=np.float64)
    c0 = fov * 0.5 + rng.uniform([-1.5, -2.0, -2.0], [1.5, 2.0, 2.0])
    R_tilt = _rotation_matrix_from_tilt(
        np.deg2rad(rng.uniform(-tilt_deg, tilt_deg)),
        np.deg2rad(rng.uniform(-tilt_deg, tilt_deg)),
    )

    centers, bases, widths, a_list = [], [], [], []
    if layout_mode == "transmural":
        n_rings, n_sec, n_lay = 6, 12, 2
        z_vals = np.linspace(-z_half, z_half, n_rings)
        for iz, zl in enumerate(z_vals):
            frac = iz / (n_rings - 1)
            R0 = r_apex + (r_base - r_apex) * np.sin(0.5 * np.pi * (0.22 + 0.78 * frac))
            for isec in range(n_sec):
                for il in range(n_lay):
                    th = 2.0 * np.pi * (isec + 0.38 * il + 0.22 * (iz % 2)) / n_sec
                    R = R0 + (il - 0.5) * 4.4 + rng.uniform(-0.35, 0.35)
                    loc = np.array([zl + rng.uniform(-0.4, 0.4), R * np.cos(th), R * np.sin(th)])
                    centers.append(c0 + R_tilt @ loc)
                    er = R_tilt @ np.array([0.0, np.cos(th), np.sin(th)])
                    ec = R_tilt @ np.array([0.0, -np.sin(th), np.cos(th)])
                    el = R_tilt @ np.array([1.0, 0.0, 0.0])
                    bases.append(np.column_stack([er, ec, el]))
                    w_loc = width_base * rng.uniform(0.92, 1.08, size=3)
                    widths.append(w_loc)
                    tex = 0.54 + 0.24 * np.cos(3.0 * th + 1.4 * iz) * (1.0 if il == 0 else -0.85)
                    tex += 0.10 * np.sin(2.0 * th - 0.9 * iz)
                    a_list.append(float(np.clip(tex + rng.uniform(-0.10, 0.10), 0.15, 0.92)))
    else:
        n_rings, n_sec = 8, 18
        z_vals = np.linspace(-z_half, z_half, n_rings)
        for iz, zl in enumerate(z_vals):
            frac = iz / (n_rings - 1)
            R0 = r_apex + (r_base - r_apex) * np.sin(0.5 * np.pi * (0.20 + 0.80 * frac))
            for isec in range(n_sec):
                th = 2.0 * np.pi * (isec + 0.5 * (iz % 2)) / n_sec
                R = R0 + rng.uniform(-0.8, 0.8)
                loc = np.array([zl + rng.uniform(-0.35, 0.35), R * np.cos(th), R * np.sin(th)])
                centers.append(c0 + R_tilt @ loc)
                er = R_tilt @ np.array([0.0, np.cos(th), np.sin(th)])
                ec = R_tilt @ np.array([0.0, -np.sin(th), np.cos(th)])
                el = R_tilt @ np.array([1.0, 0.0, 0.0])
                bases.append(np.column_stack([er, ec, el]))
                w_loc = width_base * rng.uniform(0.92, 1.08, size=3)
                widths.append(w_loc)
                tex = 0.53 + 0.26 * np.sin(4.0 * th + 1.8 * iz) + 0.12 * np.cos(2.0 * th - 1.2 * iz)
                a_list.append(float(np.clip(tex + rng.uniform(-0.10, 0.10), 0.15, 0.92)))

    center = np.array(centers, dtype=np.float64)
    basis = np.array(bases, dtype=np.float64)
    width = np.array(widths, dtype=np.float64)
    a_true = np.array(a_list, dtype=np.float64)

    m_rings, m_sec = 4, 6
    mz_vals = np.linspace(-z_half * 0.92, z_half * 0.92, m_rings)
    nodes = []
    node_meta = []
    for iz, zl in enumerate(mz_vals):
        frac = iz / (m_rings - 1)
        R = r_apex + (r_base - r_apex) * np.sin(0.5 * np.pi * (0.22 + 0.78 * frac))
        for isec in range(m_sec):
            th = 2.0 * np.pi * (isec + 0.5 * (iz % 2)) / m_sec
            loc = np.array([zl, R * np.cos(th), R * np.sin(th)])
            nodes.append(c0 + R_tilt @ loc)
            er = R_tilt @ np.array([0.0, np.cos(th), np.sin(th)])
            ec = R_tilt @ np.array([0.0, -np.sin(th), np.cos(th)])
            el = R_tilt @ np.array([1.0, 0.0, 0.0])
            node_meta.append((frac, th, er, ec, el))
    nodes = np.array(nodes, dtype=np.float64)
    radius = rad_ctrl * rng.uniform(0.95, 1.05, size=M_NODES)

    diff = center[:, None, :] - nodes[None, :, :]
    inv_r2 = 1.0 / (radius[None, :] ** 2)
    log_k = -0.5 * np.sum(diff * diff, axis=-1) * inv_r2
    log_k -= np.max(log_k, axis=1, keepdims=True)
    k = np.exp(log_k)
    weights = k / np.sum(k, axis=1, keepdims=True)
    grad_log_k = -diff * inv_r2[:, :, None]
    mean_grad = np.sum(weights[:, :, None] * grad_log_k, axis=1, keepdims=True)
    spatial = weights[:, :, None] * (grad_log_k - mean_grad)

    peak = np.clip(a_true * np.exp(rng.normal(0.0, 0.12, size=N_ELEMS)), 0.04, 1.0)
    return dict(
        c0=c0, R_tilt=R_tilt, center=center, basis=basis, width=width,
        a_true=a_true, peak=peak, nodes=nodes, radius=radius,
        weights=weights, spatial=spatial, node_meta=node_meta,
    )


def _cardiac_wave(tau, peak_t=0.34, sharp=1.5):
    tau = np.mod(tau, 1.0)
    s1 = np.sin(np.pi * np.power(tau, np.log(0.5) / np.log(peak_t)))
    return np.power(np.clip(s1, 0.0, 1.0), sharp)


def _make_mix_matrix(rng, mode):
    mix = np.zeros((D_SLICES, T_FRAMES, T_FRAMES), dtype=np.float64)
    for z in range(D_SLICES):
        z_frac = z / (D_SLICES - 1)
        for t in range(T_FRAMES):
            row = np.zeros(T_FRAMES, dtype=np.float64)
            if mode == "mild":
                w_prev = 0.05 + 0.06 * z_frac
                w_next = 0.06 + 0.05 * (1.0 - z_frac)
                row[t] = 1.0 - w_prev - w_next
                row[(t - 1) % T_FRAMES] += w_prev
                row[(t + 1) % T_FRAMES] += w_next
            elif mode == "moderate":
                w_prev = 0.12 + 0.08 * np.sin(np.pi * z_frac)
                w_next = 0.12 + 0.07 * z_frac
                row[t] = 1.0 - w_prev - w_next
                row[(t - 1) % T_FRAMES] += w_prev
                row[(t + 1) % T_FRAMES] += w_next
            elif mode == "severe":
                phase_shift = 0.07 * (z % 3 - 1)
                w0 = 0.54 - 0.06 * (z % 2)
                w_p1 = 0.21 + phase_shift
                w_n1 = 0.19 - phase_shift
                w_n2 = 1.0 - w0 - w_p1 - w_n1
                row[t] = w0
                row[(t - 1) % T_FRAMES] += w_p1
                row[(t + 1) % T_FRAMES] += w_n1
                row[(t + 2) % T_FRAMES] += w_n2
            elif mode == "combined":
                w0 = 0.60 - 0.05 * z_frac
                w_p1 = 0.18 + 0.04 * (z % 2)
                w_n1 = 1.0 - w0 - w_p1
                row[t] = w0
                row[(t - 1) % T_FRAMES] += w_p1
                row[(t + 1) % T_FRAMES] += w_n1
            else:
                row[t] = 1.0
            row = np.clip(row, 0.0, None)
            row /= row.sum()
            mix[z, t] = row
    return mix


def _apply_motion(rng, anat, time, regime_cfg):
    d_true = np.zeros((T_FRAMES, M_NODES, 3), dtype=np.float64)
    s_true = np.ones((T_FRAMES, M_NODES, 3), dtype=np.float64)
    resp_amp = np.array(regime_cfg["resp_amp"], dtype=np.float64)
    infarct_th = regime_cfg.get("infarct_theta", None)
    infarct_atten = regime_cfg.get("infarct_atten", 1.0)
    infarct_delay = regime_cfg.get("infarct_delay", 0.0)
    infarct_bulge = regime_cfg.get("infarct_bulge", 0.0)
    async_s = regime_cfg.get("async_width_lag", 0.0)

    for t in range(1, T_FRAMES):
        tau = time[t]
        resp = resp_amp * np.sin(0.85 * np.pi * tau) + 0.35 * resp_amp * (1.0 - np.cos(1.3 * np.pi * tau))
        p_global = _cardiac_wave(tau, peak_t=regime_cfg["peak_t"], sharp=regime_cfg["sharp"])
        for m, (frac, th, er, ec, el) in enumerate(anat["node_meta"]):
            local_atten = 1.0
            local_delay = 0.0
            seg = 0.0
            if infarct_th is not None:
                dth = np.arctan2(np.sin(th - infarct_th), np.cos(th - infarct_th))
                seg = float(np.exp(-0.5 * (dth / 0.85) ** 2) * (0.4 + 0.6 * (1.0 - abs(frac - 0.5) * 1.2)))
                local_atten = 1.0 - seg * (1.0 - infarct_atten) + 0.14 * (1.0 - seg)
                local_delay = seg * infarct_delay

            p_u = _cardiac_wave(max(0.0, tau - local_delay), peak_t=regime_cfg["peak_t"], sharp=regime_cfg["sharp"])
            p_s = _cardiac_wave(max(0.0, tau - local_delay - async_s), peak_t=regime_cfg["peak_t"], sharp=regime_cfg["sharp"])
            if tau <= local_delay + async_s:
                p_s = 0.25 * p_u

            u_rad = -regime_cfg["rad_amp"] * local_atten * (0.75 + 0.35 * np.sin(np.pi * frac)) * p_u
            # Paradoxical outward systolic bulging in ischemic segment
            u_rad += infarct_bulge * seg * p_global
            u_tor = regime_cfg["tor_amp"] * local_atten * (2.0 * frac - 1.0) * p_u
            u_lon = -regime_cfg["lon_amp"] * local_atten * (0.20 + 0.80 * frac) * p_u
            u_rad += 0.35 * np.cos(2.0 * th + 1.1 * frac) * p_u

            d_true[t, m] = u_rad * er + u_tor * ec + u_lon * el + resp

            sr = 1.0 + regime_cfg["sr_amp"] * local_atten * (0.85 + 0.25 * np.cos(th)) * p_s
            sc = 1.0 - regime_cfg["sc_amp"] * local_atten * (0.90 + 0.20 * np.sin(th + frac)) * p_s
            sl = 1.0 - regime_cfg["sl_amp"] * local_atten * (0.85 + 0.25 * frac) * p_s
            s_true[t, m] = [sr, sc, sl]

    d_true = np.clip(d_true, -12.5, 12.5)
    s_true = np.clip(s_true, 0.65, 1.50)
    d_true[0] = 0.0
    s_true[0] = 1.0
    return d_true, s_true


# 12 sequences across 6 adversarial clinical/physical regimes (2 per regime)
# Calibrated to realistic cardiac cine MRI SNR (sigma ~ 0.014-0.019) matching CONTRACT.md ceilings.
SUITE_SPECS = [
    # Regime 1: Healthy torsion & longitudinal shortening, mild mixing (high Q -> tests Q-tightened caps)
    dict(
        name="R1_healthy_torsion_A", family="R1_healthy_torsion_mixing", seed=16501,
        spacing=[5.0, 2.1, 2.1], r_base=22.0, r_apex=14.5, z_half=22.0, tilt_deg=4.0,
        width_base=np.array([2.8, 3.4, 4.0]), rad_ctrl=17.0, layout="transmural",
        time=np.array([0.0, 0.14, 0.28, 0.43, 0.58, 0.74, 0.88]),
        peak_t=0.35, sharp=1.5, rad_amp=3.8, tor_amp=2.6, lon_amp=4.6,
        sr_amp=0.28, sc_amp=0.15, sl_amp=0.12, resp_amp=[0.5, 0.3, -0.2],
        mix_mode="mild", noise=0.0185,
        missing_planes=[(2, 7), (4, 10)], block_drops=2, rand_drop=0.04,
        spike_rate=0.008, spike_amp=0.80, ghosts=[(2, 6, 0, 9, 0.18), (4, 8, 1, 10, 0.18)],
    ),
    dict(
        name="R1_healthy_torsion_B", family="R1_healthy_torsion_mixing", seed=16502,
        spacing=[4.9, 2.05, 2.10], r_base=21.5, r_apex=14.0, z_half=21.5, tilt_deg=5.0,
        width_base=np.array([2.7, 3.3, 3.9]), rad_ctrl=16.5, layout="rings",
        time=np.array([0.0, 0.13, 0.27, 0.42, 0.57, 0.73, 0.87]),
        peak_t=0.33, sharp=1.6, rad_amp=4.0, tor_amp=2.9, lon_amp=4.8,
        sr_amp=0.30, sc_amp=0.16, sl_amp=0.13, resp_amp=[-0.4, 0.5, 0.3],
        mix_mode="mild", noise=0.0175,
        missing_planes=[(1, 5), (5, 9)], block_drops=2, rand_drop=0.04,
        spike_rate=0.009, spike_amp=0.85, ghosts=[(2, 8, 1, 10, 0.20), (5, 7, 0, 8, 0.18)],
    ),
    # Regime 2: Severe temporal exposure mixing & cyclic wraparound + non-uniform time
    dict(
        name="R2_severe_mixing_A", family="R2_severe_temporal_mixing", seed=16503,
        spacing=[5.1, 2.1, 2.1], r_base=22.5, r_apex=14.5, z_half=22.5, tilt_deg=6.0,
        width_base=np.array([2.9, 3.5, 4.1]), rad_ctrl=17.5, layout="transmural",
        time=np.array([0.0, 0.11, 0.23, 0.36, 0.52, 0.71, 0.88]),
        peak_t=0.34, sharp=1.55, rad_amp=4.1, tor_amp=3.1, lon_amp=5.0,
        sr_amp=0.29, sc_amp=0.16, sl_amp=0.12, resp_amp=[0.9, -0.6, 0.4],
        mix_mode="severe", noise=0.0165,
        missing_planes=[(2, 6), (5, 8)], block_drops=2, rand_drop=0.04,
        spike_rate=0.008, spike_amp=0.85, ghosts=[(3, 7, 0, 11, 0.20), (5, 6, 1, 9, 0.19)],
    ),
    dict(
        name="R2_severe_mixing_B", family="R2_severe_temporal_mixing", seed=16504,
        spacing=[5.0, 2.15, 2.05], r_base=22.0, r_apex=15.0, z_half=22.0, tilt_deg=5.5,
        width_base=np.array([2.8, 3.4, 4.0]), rad_ctrl=17.0, layout="transmural",
        time=np.array([0.0, 0.12, 0.25, 0.38, 0.55, 0.74, 0.90]),
        peak_t=0.36, sharp=1.45, rad_amp=3.9, tor_amp=2.8, lon_amp=4.7,
        sr_amp=0.27, sc_amp=0.15, sl_amp=0.13, resp_amp=[-0.8, 0.6, -0.5],
        mix_mode="severe", noise=0.0165,
        missing_planes=[(3, 5), (6, 10)], block_drops=2, rand_drop=0.04,
        spike_rate=0.008, spike_amp=0.90, ghosts=[(1, 9, 1, 12, 0.19), (4, 7, 0, 10, 0.20)],
    ),
    # Regime 3: Heavy missing whole planes & slab dropout (inpainting / spatio-temporal coupling)
    dict(
        name="R3_missing_planes_A", family="R3_missing_planes_inpainting", seed=16505,
        spacing=[5.0, 2.1, 2.1], r_base=22.0, r_apex=14.5, z_half=22.0, tilt_deg=4.5,
        width_base=np.array([2.8, 3.4, 4.0]), rad_ctrl=17.0, layout="transmural",
        time=np.array([0.0, 0.14, 0.29, 0.43, 0.57, 0.72, 0.86]),
        peak_t=0.34, sharp=1.5, rad_amp=3.8, tor_amp=2.5, lon_amp=4.5,
        sr_amp=0.26, sc_amp=0.15, sl_amp=0.11, resp_amp=[1.5, -1.0, 0.8],
        async_width_lag=0.03,
        mix_mode="moderate", noise=0.0160,
        missing_planes=[(1, 4), (1, 9), (2, 6), (2, 7), (2, 8), (3, 5), (3, 6), (3, 10), (4, 7), (4, 8), (5, 7), (6, 6)],
        block_drops=6, rand_drop=0.09,
        spike_rate=0.008, spike_amp=0.80, ghosts=[(3, 8, 0, 9, 0.20), (5, 6, 1, 11, 0.18)],
    ),
    dict(
        name="R3_missing_planes_B", family="R3_missing_planes_inpainting", seed=16506,
        spacing=[5.2, 2.1, 2.15], r_base=22.5, r_apex=14.5, z_half=22.5, tilt_deg=5.0,
        width_base=np.array([2.9, 3.5, 4.1]), rad_ctrl=17.5, layout="rings",
        time=np.array([0.0, 0.14, 0.28, 0.42, 0.57, 0.71, 0.86]),
        peak_t=0.35, sharp=1.55, rad_amp=3.7, tor_amp=2.6, lon_amp=4.4,
        sr_amp=0.27, sc_amp=0.14, sl_amp=0.12, resp_amp=[-1.4, 1.1, -0.8],
        async_width_lag=0.03,
        mix_mode="moderate", noise=0.0155,
        missing_planes=[(0, 8), (1, 6), (2, 5), (2, 6), (2, 9), (3, 7), (3, 8), (4, 6), (4, 7), (5, 9), (6, 5)],
        block_drops=6, rand_drop=0.08,
        spike_rate=0.008, spike_amp=0.80, ghosts=[(4, 9, 1, 10, 0.20), (1, 7, 0, 12, 0.18)],
    ),
    # Regime 4: Heavy impulsive spikes & strong circular in-plane ghost replicas
    dict(
        name="R4_spikes_ghosts_A", family="R4_impulsive_spikes_ghosts", seed=16507,
        spacing=[5.0, 2.1, 2.1], r_base=22.0, r_apex=14.5, z_half=22.0, tilt_deg=4.0,
        width_base=np.array([2.8, 3.4, 4.0]), rad_ctrl=17.0, layout="transmural",
        time=np.array([0.0, 0.14, 0.28, 0.43, 0.57, 0.71, 0.86]),
        peak_t=0.34, sharp=1.5, rad_amp=4.0, tor_amp=2.7, lon_amp=4.7,
        sr_amp=0.28, sc_amp=0.15, sl_amp=0.12, resp_amp=[0.5, 0.4, -0.4],
        mix_mode="mild", noise=0.0136,
        missing_planes=[(2, 5), (5, 9)], block_drops=2, rand_drop=0.04,
        spike_rate=0.018, spike_amp=1.60,
        ghosts=[(1, 6, 0, 11, 0.21), (2, 8, 1, 12, 0.22), (3, 7, 0, 10, 0.21),
                (4, 9, 1, 13, 0.20), (5, 6, 0, 12, 0.20)],
    ),
    dict(
        name="R4_spikes_ghosts_B", family="R4_impulsive_spikes_ghosts", seed=16508,
        spacing=[4.9, 2.05, 2.1], r_base=21.5, r_apex=14.0, z_half=21.5, tilt_deg=6.0,
        width_base=np.array([2.7, 3.3, 3.9]), rad_ctrl=16.8, layout="transmural",
        time=np.array([0.0, 0.13, 0.27, 0.41, 0.56, 0.71, 0.86]),
        peak_t=0.33, sharp=1.55, rad_amp=3.9, tor_amp=2.8, lon_amp=4.6,
        sr_amp=0.29, sc_amp=0.16, sl_amp=0.12, resp_amp=[-0.6, -0.4, 0.5],
        mix_mode="mild", noise=0.0160,
        missing_planes=[(3, 6), (6, 9)], block_drops=2, rand_drop=0.04,
        spike_rate=0.026, spike_amp=1.90,
        ghosts=[(1, 7, 1, 10, 0.25), (2, 6, 0, 13, 0.26), (3, 9, 1, 11, 0.24),
                (4, 7, 0, 12, 0.24), (5, 8, 1, 11, 0.23), (6, 5, 0, 9, 0.22)],
    ),
    # Regime 5: Regional infarct & dyssynchrony (phase delay + attenuation + paradoxical systolic bulging)
    dict(
        name="R5_infarct_dyssync_A", family="R5_regional_infarct_dyssynchrony", seed=16509,
        spacing=[5.0, 2.1, 2.1], r_base=22.0, r_apex=14.5, z_half=22.0, tilt_deg=5.0,
        width_base=np.array([2.8, 3.4, 4.0]), rad_ctrl=17.0, layout="transmural",
        time=np.array([0.0, 0.13, 0.26, 0.40, 0.55, 0.72, 0.87]),
        peak_t=0.32, sharp=1.55, rad_amp=4.2, tor_amp=2.9, lon_amp=5.0,
        sr_amp=0.32, sc_amp=0.17, sl_amp=0.13, resp_amp=[0.7, -0.5, 0.4],
        infarct_theta=0.9, infarct_atten=0.22, infarct_delay=0.15, infarct_bulge=1.8, async_width_lag=0.04,
        mix_mode="moderate", noise=0.0160,
        missing_planes=[(2, 8), (4, 6), (5, 9)], block_drops=3, rand_drop=0.05,
        spike_rate=0.012, spike_amp=1.10,
        ghosts=[(2, 7, 0, 10, 0.22), (3, 6, 1, 12, 0.20), (4, 8, 1, 11, 0.21)],
    ),
    dict(
        name="R5_infarct_dyssync_B", family="R5_regional_infarct_dyssynchrony", seed=16510,
        spacing=[5.1, 2.1, 2.05], r_base=22.5, r_apex=14.5, z_half=22.5, tilt_deg=6.5,
        width_base=np.array([2.9, 3.5, 4.0]), rad_ctrl=17.2, layout="rings",
        time=np.array([0.0, 0.14, 0.28, 0.42, 0.58, 0.74, 0.89]),
        peak_t=0.34, sharp=1.5, rad_amp=4.1, tor_amp=3.0, lon_amp=4.8,
        sr_amp=0.31, sc_amp=0.16, sl_amp=0.13, resp_amp=[-0.6, 0.7, -0.5],
        infarct_theta=-2.1, infarct_atten=0.18, infarct_delay=0.16, infarct_bulge=1.9, async_width_lag=0.04,
        mix_mode="moderate", noise=0.0155,
        missing_planes=[(1, 7), (3, 9), (6, 6)], block_drops=3, rand_drop=0.05,
        spike_rate=0.012, spike_amp=1.15,
        ghosts=[(1, 8, 1, 12, 0.22), (3, 7, 0, 9, 0.20), (5, 7, 0, 10, 0.21)],
    ),
    # Regime 6: Combined clinical stress (respiratory drift + large deformation + mixing + dropout + ghosts + spikes)
    dict(
        name="R6_combined_stress_A", family="R6_combined_clinical_stress", seed=16511,
        spacing=[5.1, 2.1, 2.1], r_base=22.5, r_apex=14.5, z_half=22.0, tilt_deg=7.0,
        width_base=np.array([2.85, 3.45, 4.05]), rad_ctrl=17.2, layout="transmural",
        time=np.array([0.0, 0.12, 0.25, 0.39, 0.54, 0.72, 0.88]),
        peak_t=0.34, sharp=1.55, rad_amp=4.3, tor_amp=3.2, lon_amp=5.2,
        sr_amp=0.31, sc_amp=0.17, sl_amp=0.13, resp_amp=[2.6, -2.0, 1.8],
        infarct_theta=2.4, infarct_atten=0.45, infarct_delay=0.10, infarct_bulge=1.2, async_width_lag=0.03,
        mix_mode="combined", noise=0.0128,
        missing_planes=[(1, 5), (2, 8), (3, 6), (4, 9), (5, 7)],
        block_drops=4, rand_drop=0.05,
        spike_rate=0.012, spike_amp=1.25,
        ghosts=[(2, 6, 0, 11, 0.20), (3, 8, 1, 12, 0.20), (5, 6, 0, 10, 0.19)],
    ),
    dict(
        name="R6_combined_stress_B", family="R6_combined_clinical_stress", seed=16512,
        spacing=[5.0, 2.15, 2.1], r_base=22.0, r_apex=14.5, z_half=22.0, tilt_deg=7.5,
        width_base=np.array([2.85, 3.45, 4.05]), rad_ctrl=17.0, layout="transmural",
        time=np.array([0.0, 0.11, 0.24, 0.38, 0.55, 0.73, 0.89]),
        peak_t=0.35, sharp=1.5, rad_amp=4.2, tor_amp=3.0, lon_amp=5.1,
        sr_amp=0.30, sc_amp=0.16, sl_amp=0.13, resp_amp=[-2.4, 2.1, -1.7],
        infarct_theta=-0.7, infarct_atten=0.40, infarct_delay=0.11, infarct_bulge=1.3, async_width_lag=0.04,
        mix_mode="combined", noise=0.0150,
        missing_planes=[(1, 8), (2, 6), (3, 9), (4, 5), (6, 7)],
        block_drops=4, rand_drop=0.06,
        spike_rate=0.016, spike_amp=1.50,
        ghosts=[(1, 6, 1, 11, 0.23), (4, 8, 0, 12, 0.24), (6, 6, 1, 10, 0.22)],
    ),
]


def generate_sequence(spec, ref_render_fn):
    rng = np.random.default_rng(spec["seed"])
    spacing = np.array(spec["spacing"], dtype=np.float64)
    time = np.array(spec["time"], dtype=np.float64)
    anat = _make_anatomy(
        rng, spacing, spec["r_base"], spec["r_apex"], spec["z_half"],
        spec["tilt_deg"], spec["width_base"], spec["rad_ctrl"], spec["layout"],
    )
    d_true, s_true = _apply_motion(rng, anat, time, spec)
    a_true = anat["a_true"]
    J_true = compute_jacobian_det(anat["spatial"], d_true)
    assert J_true.min() > 0.50 and J_true.max() < 1.50, f"Truth J out of safe range: {J_true.min()}, {J_true.max()}"

    V_true = np.zeros((T_FRAMES, D_SLICES, H_ROWS, W_COLS), dtype=np.float64)
    for t in range(T_FRAMES):
        rec = build_records_from_params(
            anat["center"], anat["width"], anat["basis"], anat["weights"],
            d_true[t], s_true[t], a_true,
        )
        V_true[t] = ref_render_fn((D_SLICES, H_ROWS, W_COLS), spacing, rec)

    mix = _make_mix_matrix(rng, spec["mix_mode"])
    acq = np.einsum("ztk,kzhw->tzhw", mix, V_true)

    for (gt, gz, axis, shift, alpha) in spec["ghosts"]:
        acq[gt, gz] = acq[gt, gz] + alpha * np.roll(acq[gt, gz], shift=shift, axis=axis)

    sigma = float(spec["noise"])
    acq = acq + rng.normal(0.0, sigma, size=acq.shape)

    valid = np.ones((T_FRAMES, D_SLICES, H_ROWS, W_COLS), dtype=bool)
    for (mt, mz) in spec["missing_planes"]:
        valid[mt, mz, :, :] = False
    for _ in range(spec["block_drops"]):
        bt = int(rng.integers(1, T_FRAMES))
        bz = int(rng.integers(2, D_SLICES - 2))
        bh = int(rng.integers(6, 13))
        bw = int(rng.integers(6, 13))
        r0 = int(rng.integers(4, H_ROWS - bh - 4))
        c0 = int(rng.integers(4, W_COLS - bw - 4))
        valid[bt, bz, r0:r0 + bh, c0:c0 + bw] = False
    if spec["rand_drop"] > 0.0:
        valid &= (rng.random(valid.shape) >= spec["rand_drop"])

    if spec["spike_rate"] > 0.0:
        spike_mask = valid & (rng.random(valid.shape) < spec["spike_rate"])
        n_sp = int(spike_mask.sum())
        if n_sp > 0:
            signs = rng.choice([-1.0, 1.0], size=n_sp)
            mags = rng.uniform(0.35 * spec["spike_amp"], spec["spike_amp"], size=n_sp)
            acq[spike_mask] += signs * mags

    cine = np.where(valid, acq, 0.0).astype(np.float64)
    Q = compute_Q(valid, mix)

    case = {
        "time": time,
        "spacing": spacing,
        "cine": cine,
        "valid": valid,
        "mix": mix,
        "noise": np.array(sigma, dtype=np.float64),
        "center": anat["center"],
        "width": anat["width"],
        "basis": anat["basis"],
        "peak": anat["peak"],
        "nodes": anat["nodes"],
        "radius": anat["radius"],
        "weights": anat["weights"],
        "spatial": anat["spatial"],
    }
    truth = {
        "d_true": d_true,
        "s_true": s_true,
        "a_true": a_true,
        "U_true": np.einsum("nm,tmk->tnk", anat["weights"], d_true),
        "F_true": np.einsum("nm,tmk->tnk", anat["weights"], s_true),
        "J_true": J_true,
        "V_true": V_true,
        "Q": Q,
    }
    return case, truth
