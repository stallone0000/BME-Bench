"""Independent Role B 4D cardiac cine phantom generator, reference physics, and probes."""
import ctypes as ct
import subprocess
from pathlib import Path
import numpy as np

T_DIM = 7
D_DIM = 15
H_DIM = 36
W_DIM = 38
N_DIM = 144
M_DIM = 24

REGIME_NAMES = [
    "regime_0_tagged_throughplane",
    "regime_1_temporal_blur_rapid",
    "regime_2_ghost_impulse_gain",
    "regime_3_missing_dyssynchrony",
]

POOLED_CEILINGS = {
    "tracking": 0.03225,
    "intrinsic_shape": 0.00287,
    "volume_ratio": 0.00162,
    "reconstruction": 0.00119,
    "velocity": 0.247,
}

WORST_REGIME_CEILINGS = {
    "tracking": 0.0185,
    "intrinsic_shape": 0.00168,
    "volume_ratio": 0.00098,
    "reconstruction": 0.00068,
    "velocity": 0.144,
}


def compile_ref_kernel(src_cpp: Path, out_so: Path):
    subprocess.run(
        ["g++", "-std=c++17", "-fPIC", "-shared", "-O3", str(src_cpp), "-o", str(out_so)],
        check=True,
    )
    lib = ct.CDLL(str(out_so))
    ptr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    lib.ref_render.argtypes = [ct.c_int] * 4 + [ptr, ptr, ptr]
    lib.ref_render.restype = None
    lib.ref_backward.argtypes = [ct.c_int] * 4 + [ptr, ptr, ptr, ptr]
    lib.ref_backward.restype = None
    return lib


def ref_render(ref_lib, shape, spacing, records):
    out = np.zeros(shape, dtype=np.float64)
    sp = np.ascontiguousarray(spacing, dtype=np.float64)
    rec = np.ascontiguousarray(records, dtype=np.float64)
    ref_lib.ref_render(len(rec), *shape, sp, rec, out)
    return out


def ref_backward(ref_lib, spacing, records, cotangent):
    grads = np.zeros((len(records), 13), dtype=np.float64)
    sp = np.ascontiguousarray(spacing, dtype=np.float64)
    rec = np.ascontiguousarray(records, dtype=np.float64)
    cot = np.ascontiguousarray(cotangent, dtype=np.float64)
    ref_lib.ref_backward(len(rec), *cot.shape, sp, rec, cot, grads)
    return grads


def compute_kinematics(case, d, s, a):
    w = case["weights"]      # (N, M)
    sp = case["spatial"]     # (N, M, 3)
    center = case["center"]  # (N, 3)
    basis = case["basis"]    # (N, 3, 3)
    width = case["width"]    # (N, 3)

    U = np.einsum("nm,tmc->tnc", w, d)
    F = np.exp(np.einsum("nm,tmc->tnc", w, np.log(s)))
    C = center[None, :, :] + U
    I3 = np.eye(3, dtype=np.float64)[None, None, :, :]
    G = I3 + np.einsum("tmi,nmj->tnij", d, sp)
    J = np.linalg.det(G)

    wf = width[None, :, :] * F
    GB = np.einsum("tnij,njk->tnik", G, basis)
    L = GB * wf[:, :, None, :]
    Sigma = np.einsum("tnik,tnjk->tnij", L, L)
    P = np.linalg.inv(Sigma)
    halfbox = 3.75 * np.sqrt(np.diagonal(Sigma, axis1=-2, axis2=-1))
    eq_peak = a[None, :] / J
    return U, F, C, G, J, Sigma, P, halfbox, eq_peak


def check_jacobian_path(spatial, d):
    """Returns (j_min, j_max) across all frames and 1/4, 1/2, 3/4 linear checkpoints."""
    T = d.shape[0]
    I3 = np.eye(3, dtype=np.float64)[None, :, :]
    j_min = np.inf
    j_max = -np.inf
    for k in range(T):
        Gk = I3 + np.einsum("mi,nmj->nij", d[k], spatial)
        Jk = np.linalg.det(Gk)
        j_min = min(j_min, float(np.min(Jk)))
        j_max = max(j_max, float(np.max(Jk)))
        if k < T - 1:
            for frac in (0.25, 0.5, 0.75):
                di = (1.0 - frac) * d[k] + frac * d[k + 1]
                Gi = I3 + np.einsum("mi,nmj->nij", di, spatial)
                Ji = np.linalg.det(Gi)
                j_min = min(j_min, float(np.min(Ji)))
                j_max = max(j_max, float(np.max(Ji)))
    return j_min, j_max


def compute_m(case, C):
    T = len(case["time"])
    N = len(case["center"])
    time = case["time"]
    t1 = case["t1"]
    tag = case["tag"]
    m = np.ones((T, N), dtype=np.float64)
    for k in range(T - 1):
        phase = np.einsum("c,nc->n", tag[k, :3], C[k]) + tag[k, 3]
        retained = 1.0 - tag[k, 4] * (1.0 + np.cos(phase))
        dt = time[k + 1] - time[k]
        m[k + 1] = 1.0 - (1.0 - retained * m[k]) * np.exp(-dt / t1)
    return m


def build_records(C, peaks, P, halfbox):
    T, N = peaks.shape
    recs = np.empty((T, N, 16), dtype=np.float64)
    recs[:, :, 0:3] = C
    recs[:, :, 3] = peaks
    recs[:, :, 4:13] = P.reshape(T, N, 9)
    recs[:, :, 13:16] = halfbox
    return recs


def render_equilibrium_series(ref_lib, case, d, s, a):
    shape = case["cine"].shape[1:]
    T = len(case["time"])
    U, F, C, G, J, Sigma, P, halfbox, eq_peak = compute_kinematics(case, d, s, a)
    rec_eq = build_records(C, eq_peak, P, halfbox)
    V = np.stack([ref_render(ref_lib, shape, case["spacing"], rec_eq[k]) for k in range(T)])
    return U, F, J, V, rec_eq


def compute_Q(valid, mix, profile):
    mp = np.einsum("ztk,kzi->ztki", mix, profile)
    w_tz = np.sum(mp ** 2, axis=(2, 3)).T  # (T, D)
    return float(np.sqrt(np.mean(valid.astype(np.float64) * w_tz[:, :, None, None])))


def compute_sequence_metrics(time, U_hat, F_hat, J_hat, V_hat, U_true, F_true, J_true, V_true):
    dU = U_hat - U_true
    tracking = float(np.sqrt(np.mean(np.sum(dU[1:] ** 2, axis=-1))))
    intrinsic_shape = float(np.sqrt(np.mean((F_hat[1:] - F_true[1:]) ** 2)))
    volume_ratio = float(np.sqrt(np.mean((J_hat[1:] - J_true[1:]) ** 2)))
    reconstruction = float(np.sqrt(np.mean((V_hat[1:] - V_true[1:]) ** 2)))
    dt = np.diff(time)[:, None, None]
    dvel = np.diff(dU, axis=0) / dt
    velocity = float(np.sqrt(np.mean(np.sum(dvel ** 2, axis=-1))))
    return {
        "tracking": tracking,
        "intrinsic_shape": intrinsic_shape,
        "volume_ratio": volume_ratio,
        "reconstruction": reconstruction,
        "velocity": velocity,
    }


def _generate_one_sequence(ref_lib, regime: int, seq_idx: int):
    seed = 20260701 + 1000 * regime + 37 * seq_idx
    rng = np.random.default_rng(seed)
    T, D, H, W, N, M = T_DIM, D_DIM, H_DIM, W_DIM, N_DIM, M_DIM

    spacing = np.array([
        5.0 * rng.uniform(0.95, 1.05),
        2.5 * rng.uniform(0.95, 1.05),
        2.5 * rng.uniform(0.95, 1.05),
    ], dtype=np.float64)

    base_t = np.linspace(0.0, 0.857, T)
    jitter = rng.uniform(-0.012, 0.012, size=T)
    jitter[0] = 0.0
    time = np.sort(np.clip(base_t + jitter, 0.0, 0.94))
    time[0] = 0.0

    # LV myocardium: 6 short-axis rings x 12 sectors x 2 transmural layers = 144 elements
    z_span = (D - 1) * spacing[0]
    x_span = (H - 1) * spacing[1]
    y_span = (W - 1) * spacing[2]
    z0_c = 0.5 * z_span + rng.uniform(-1.5, 1.5)
    x0_c = 0.5 * x_span + rng.uniform(-1.5, 1.5)
    y0_c = 0.5 * y_span + rng.uniform(-1.5, 1.5)

    n_rings, n_sec, n_lay = 6, 12, 2
    z_rings = np.linspace(z0_c - 0.30 * z_span, z0_c + 0.30 * z_span, n_rings)
    ellip = rng.uniform(0.93, 1.07)
    theta0 = rng.uniform(0.0, 2.0 * np.pi)

    centers, bases, widths, thetas, layers = [], [], [], [], []
    for ri, zv in enumerate(z_rings):
        u_ring = (ri / (n_rings - 1)) - 0.5
        taper = 1.0 - 0.16 * (u_ring + 0.5)
        for li in range(n_lay):
            rad = (18.8 + 8.2 * li) * taper
            for si in range(n_sec):
                th = theta0 + 2.0 * np.pi * (si + 0.25 * ri + 0.5 * li) / n_sec
                cx = x0_c + rad * ellip * np.cos(th)
                cy = y0_c + rad / ellip * np.sin(th)
                cz = zv + rng.uniform(-0.45, 0.45)
                centers.append([cz, cx, cy])
                er = np.array([0.08 * u_ring, np.cos(th), np.sin(th)], dtype=np.float64)
                er /= np.linalg.norm(er)
                et = np.array([0.0, -np.sin(th), np.cos(th)], dtype=np.float64)
                et -= np.dot(et, er) * er
                et /= np.linalg.norm(et)
                el = np.cross(er, et)
                el /= np.linalg.norm(el)
                bases.append(np.column_stack([er, et, el]))
                widths.append([
                    3.2 * rng.uniform(0.90, 1.10),
                    3.9 * rng.uniform(0.90, 1.10),
                    4.1 * rng.uniform(0.90, 1.10),
                ])
                thetas.append(th)
                layers.append(li)

    center = np.array(centers, dtype=np.float64)
    basis = np.array(bases, dtype=np.float64)
    width = np.array(widths, dtype=np.float64)

    # 24 control nodes: 3 rings x 8 sectors
    c_rings = np.linspace(z0_c - 0.27 * z_span, z0_c + 0.27 * z_span, 3)
    nodes, node_meta = [], []
    for ci, zv in enumerate(c_rings):
        u_c = (ci / 2.0) - 0.5
        taper = 1.0 - 0.15 * (u_c + 0.5)
        rad = 22.8 * taper
        for si in range(8):
            th = theta0 + 2.0 * np.pi * (si + 0.35 * ci) / 8.0
            nodes.append([zv, x0_c + rad * ellip * np.cos(th), y0_c + rad / ellip * np.sin(th)])
            node_meta.append((u_c, th))
    nodes = np.array(nodes, dtype=np.float64)
    radius = rng.uniform(13.2, 14.8, size=M)

    diff = center[:, None, :] - nodes[None, :, :]
    dist2 = np.sum(diff ** 2, axis=-1)
    inv_r2 = 1.0 / (radius ** 2)
    log_phi = -0.5 * dist2 * inv_r2[None, :]
    log_phi -= np.max(log_phi, axis=1, keepdims=True)
    phi = np.exp(log_phi)
    weights = phi / np.sum(phi, axis=1, keepdims=True)
    g = -diff * inv_r2[None, :, None]
    g_bar = np.einsum("nm,nmc->nc", weights, g)
    spatial = weights[:, :, None] * (g - g_bar[:, None, :])

    # Equilibrium peaks and ~12% relative calibration peak
    a_true = np.clip(
        0.58 + 0.14 * np.cos(thetas) + 0.06 * (np.array(layers) - 0.5) + rng.normal(0.0, 0.065, size=N),
        0.26,
        0.88,
    )
    peak = np.clip(a_true * np.exp(rng.normal(0.0, 0.12, size=N)), 0.08, 1.35)

    # Biomechanical myocardial trajectories (smooth physiological systole + dyssynchrony + respiratory bulk)
    d_true = np.zeros((T, M, 3), dtype=np.float64)
    s_true = np.ones((T, M, 3), dtype=np.float64)
    systole_t = rng.uniform(0.36, 0.44)
    # Regional myocardial parameters fixed per control node (material property, NOT white noise per frame!)
    reg_dr_amp = rng.uniform(4.2, 5.4, size=M)
    reg_twist_amp = rng.uniform(2.8, 3.8, size=M)
    reg_long_amp = rng.uniform(2.8, 3.8, size=M)
    reg_xy_bias = rng.normal(0.0, 0.25, size=(M, 2))
    # Regional phase delay (small in normal myocardium, stronger regional dyssynchrony in Regime 3)
    lag_sec = (0.045 if regime == 3 else 0.022)
    reg_lag = np.array([lag_sec * np.sin(th + 0.7 * u_c) for (u_c, th) in node_meta], dtype=np.float64)
    # Subtle bulk respiratory translation per frame (frame 0 = 0)
    resp_amp = rng.uniform(0.4, 1.1, size=3) * rng.choice([-1.0, 1.0], size=3)
    resp_phase = rng.uniform(0.0, np.pi)

    def _cardiac_wave(tau_arr):
        # Smooth C^2 periodic cardiac activation wave vanishing at tau=0 and tau=1
        u = np.clip(tau_arr, 0.0, 1.0)
        p = 1.45 if regime == 1 else 1.75
        w_sys = np.sin(np.pi * np.clip(u / (2.0 * systole_t), 0.0, 1.0)) ** p
        # Smooth diastolic relaxation back toward ED with mild late-diastolic recoil
        decay_d = np.exp(-3.2 * np.maximum(u - systole_t, 0.0))
        val = np.where(u <= systole_t, w_sys, decay_d * (1.0 - 0.12 * np.sin(np.pi * np.clip((u - systole_t) / (1.0 - systole_t), 0.0, 1.0))))
        return val

    wave0 = _cardiac_wave(np.zeros(M))
    s_scale = 1.25 if regime == 3 else 1.0
    for k in range(1, T):
        tk = time[k]
        # Regional activation with smooth physiological phase lag
        tau_eff = np.clip(tk - reg_lag, 0.0, 0.99)
        act_vec = _cardiac_wave(tau_eff) - wave0
        if regime == 1:
            act_vec *= 1.12
        # Bulk respiratory drift across the cardiac cycle
        bulk_k = resp_amp * np.sin(np.pi * tk + resp_phase) - resp_amp * np.sin(resp_phase)

        for m_idx, (u_c, th) in enumerate(node_meta):
            act = float(act_vec[m_idx])
            dr = -reg_dr_amp[m_idx] * act * (0.9 + 0.2 * np.cos(th - 0.5))
            dth = (reg_twist_amp[m_idx] * u_c + 0.60 * np.sin(2.0 * th)) * act
            dz = (reg_long_amp[m_idx] * (0.5 - u_c) + 0.45 * np.cos(th)) * act
            dx = dr * np.cos(th) - dth * np.sin(th) + reg_xy_bias[m_idx, 0] * act
            dy = dr * np.sin(th) + dth * np.cos(th) + reg_xy_bias[m_idx, 1] * act
            d_true[k, m_idx] = np.clip([dz + bulk_k[0], dx + bulk_k[1], dy + bulk_k[2]], -12.0, 12.0)

            sr = np.exp(np.clip(0.18 * act * (1.0 + 0.22 * np.sin(th)) * s_scale, -0.35, 0.35))
            sc = np.exp(np.clip(-0.11 * act * (1.0 + 0.18 * np.cos(th)) * s_scale, -0.30, 0.30))
            sl = 1.0 / (sr * sc)
            s_true[k, m_idx] = [sr, sc, sl]

    # Verify strict diffeomorphism margin on ground truth
    j_min, j_max = check_jacobian_path(spatial, d_true)
    assert 0.50 <= j_min and j_max <= 1.50, f"Truth J out of margin: [{j_min}, {j_max}]"

    # T1 and spatially selective tagging pulses
    t1 = rng.uniform(0.80, 1.25, size=N)
    tag = np.zeros((T - 1, 5), dtype=np.float64)
    depth_ranges = {0: (0.36, 0.48), 1: (0.22, 0.36), 2: (0.25, 0.40), 3: (0.30, 0.46)}
    lo_d, hi_d = depth_ranges[regime]
    for k in range(T - 1):
        kv = rng.normal(0.0, 1.0, size=3)
        kv /= np.linalg.norm(kv)
        tag[k, :3] = kv * rng.uniform(0.12, 0.24)
        tag[k, 3] = rng.uniform(0.0, 2.0 * np.pi)
        tag[k, 4] = rng.uniform(lo_d, hi_d)

    # Through-plane profile[T, D, D] and temporal exposure mix[D, T, T]
    profile = np.zeros((T, D, D), dtype=np.float64)
    sig_p_map = {0: 0.78, 1: 0.56, 2: 0.58, 3: 0.66}
    for k in range(T):
        sp_k = sig_p_map[regime] * rng.uniform(0.90, 1.10)
        for z in range(D):
            idx = np.arange(D, dtype=np.float64)
            ker = np.exp(-0.5 * ((idx - z) / sp_k) ** 2)
            ker /= ker.sum()
            profile[k, z] = ker

    mix = np.zeros((D, T, T), dtype=np.float64)
    sig_m_map = {0: 0.48, 1: 0.64, 2: 0.50, 3: 0.56}
    for z in range(D):
        sm_z = sig_m_map[regime] * rng.uniform(0.90, 1.10)
        for t in range(T):
            idx = np.arange(T, dtype=np.float64)
            dist = np.minimum(np.abs(idx - t), T - np.abs(idx - t))
            ker = np.exp(-0.5 * (dist / sm_z) ** 2)
            ker /= ker.sum()
            mix[z, t] = ker

    # Receiver sensitivity[D] and abrupt signed drift b_true[T] in [-0.20, 0.20]
    z_norm = np.linspace(-1.0, 1.0, D)
    sensitivity = 0.75 * z_norm + 0.35 * np.sin(2.3 * np.pi * z_norm + rng.uniform(0.0, 2.0 * np.pi))
    sensitivity /= np.max(np.abs(sensitivity))
    if regime == 2:
        # Abrupt alternating sign jumps near extremes
        signs = rng.choice([-1.0, 1.0], size=T)
        b_true = signs * rng.uniform(0.10, 0.195, size=T)
    else:
        b_true = rng.uniform(-0.18, 0.18, size=T)

    # Valid observation mask
    valid = np.ones((T, D, H, W), dtype=bool)
    if regime == 3:
        for t in range(T):
            drop_z = rng.choice(D, size=2, replace=False)
            valid[t, drop_z, :, :] = False
            for _ in range(4):
                z = int(rng.integers(0, D))
                r0 = int(rng.integers(0, H - 10))
                c0 = int(rng.integers(0, W - 10))
                valid[t, z, r0:r0 + 10, c0:c0 + 10] = False
    else:
        n_blocks = 3 if regime == 0 else 5
        for t in range(T):
            for _ in range(n_blocks):
                z = int(rng.integers(0, D))
                r0 = int(rng.integers(0, H - 8))
                c0 = int(rng.integers(0, W - 8))
                valid[t, z, r0:r0 + 8, c0:c0 + 8] = False

    noise_ranges = {
        0: (0.00118, 0.00130),
        1: (0.00112, 0.00124),
        2: (0.00122, 0.00136),
        3: (0.00116, 0.00128),
    }
    noise_val = float(rng.uniform(*noise_ranges[regime]))

    case = {
        "time": time,
        "spacing": spacing,
        "center": center,
        "width": width,
        "basis": basis,
        "peak": peak,
        "nodes": nodes,
        "radius": radius,
        "weights": weights,
        "spatial": spatial,
        "t1": t1,
        "tag": tag,
        "profile": profile,
        "mix": mix,
        "sensitivity": sensitivity,
        "noise": np.array(noise_val, dtype=np.float64),
        "cine": np.zeros((T, D, H, W), dtype=np.float64),
        "valid": valid,
    }

    # Exact clean & prepared forward physics
    U_t, F_t, C_t, G_t, J_t, Sig_t, P_t, hb_t, eq_t = compute_kinematics(case, d_true, s_true, a_true)
    m_t = compute_m(case, C_t)
    rec_eq = build_records(C_t, eq_t, P_t, hb_t)
    rec_pr = build_records(C_t, eq_t * m_t, P_t, hb_t)
    V_true = np.stack([ref_render(ref_lib, (D, H, W), spacing, rec_eq[k]) for k in range(T)])
    R_true = np.stack([ref_render(ref_lib, (D, H, W), spacing, rec_pr[k]) for k in range(T)])

    B_true = np.einsum("kzi,kihw->kzhw", profile, R_true)
    MB_true = np.einsum("ztk,kzhw->tzhw", mix, B_true)
    gain = np.exp(b_true[:, None] * sensitivity[None, :])[:, :, None, None]
    A_true = gain * MB_true

    # Corruptions in exact CONTRACT.md order:
    # 1. Phase-encode ghosts (circular roll by 6..14 along row or col, scale in [0.15, 0.25], <=1 per plane)
    cine = A_true.copy()
    ghost_prob = {0: 0.14, 1: 0.16, 2: 0.34, 3: 0.22}[regime]
    for t in range(T):
        for z in range(D):
            if rng.random() < ghost_prob:
                shift = int(rng.integers(6, 15))  # inclusive 6..14
                axis = int(rng.integers(0, 2))    # 0=row, 1=col
                scale = float(rng.uniform(0.15, 0.25))
                cine[t, z] = A_true[t, z] + scale * np.roll(A_true[t, z], shift, axis=axis)

    # 2. Independent zero-mean Gaussian noise
    cine += rng.normal(0.0, noise_val, size=cine.shape)

    # 3. Sparse impulses of either sign with magnitude in [0.35, 1.30]
    imp_prob = {0: 0.008, 1: 0.010, 2: 0.028, 3: 0.016}[regime]
    imp_mask = rng.random(cine.shape) < imp_prob
    n_imp = int(imp_mask.sum())
    if n_imp > 0:
        imp_signs = rng.choice([-1.0, 1.0], size=n_imp)
        imp_mags = rng.uniform(0.35, 1.30, size=n_imp)
        cine[imp_mask] += imp_signs * imp_mags

    # 4. Zero fill at invalid samples last (no clipping or rescaling)
    cine[~valid] = 0.0
    case["cine"] = cine

    Q = compute_Q(valid, mix, profile)
    truth = {
        "regime": regime,
        "regime_name": REGIME_NAMES[regime],
        "seq_idx": seq_idx,
        "Q": Q,
        "d": d_true,
        "s": s_true,
        "a": a_true,
        "b": b_true,
        "U": U_t,
        "F": F_t,
        "J": J_t,
        "V": V_true,
    }
    return case, truth


def generate_suite(ref_lib):
    cases = []
    truths = []
    for regime in range(4):
        for seq_idx in range(6):
            case, truth = _generate_one_sequence(ref_lib, regime, seq_idx)
            cases.append(case)
            truths.append(truth)
    return cases, truths


def build_native_probes():
    """Adversarial native render & backward probes strictly from CONTRACT.md."""
    rng = np.random.default_rng(20260799)
    probes = []

    # 1. Zero peak probe (dL/dpeak must be nonzero, dL/dC=0, dL/dP=0, no NaN/Inf)
    shape = (5, 7, 8)
    spacing = np.array([3.2, 1.7, 2.1], dtype=np.float64)
    P_sym = np.array([[0.18, 0.03, -0.02], [0.03, 0.25, 0.04], [-0.02, 0.04, 0.21]], dtype=np.float64)
    recs = np.array([
        [6.4, 5.1, 6.3, 0.0, *P_sym.ravel(), 8.0, 6.0, 7.0],
        [9.0, 7.0, 8.5, 0.0, *np.diag([0.2, 0.3, 0.15]).ravel(), 7.5, 6.5, 6.5],
    ], dtype=np.float64)
    cot = rng.normal(0.0, 1.0, size=shape)
    probes.append(("zero_peak", shape, spacing, recs, cot))

    # 2. Nonsymmetric precision probe (verifies 0.5*(P + P^T)r for dC and independent 9 entries for dP)
    shape = (6, 8, 9)
    spacing = np.array([2.8, 1.9, 2.3], dtype=np.float64)
    P_nonsym1 = np.array([[0.22, 0.14, -0.09], [-0.05, 0.31, 0.12], [0.07, -0.04, 0.19]], dtype=np.float64)
    P_nonsym2 = np.array([[0.15, -0.08, 0.11], [0.09, 0.24, -0.07], [-0.06, 0.13, 0.28]], dtype=np.float64)
    recs = np.array([
        [7.1, 6.2, 9.5, 0.85, *P_nonsym1.ravel(), 9.0, 7.0, 8.0],
        [9.8, 8.4, 11.2, -0.45, *P_nonsym2.ravel(), 8.5, 7.5, 8.5],
    ], dtype=np.float64)
    cot = rng.normal(0.0, 1.0, size=shape)
    probes.append(("nonsymmetric_precision", shape, spacing, recs, cot))

    # 3. Rotated anisotropic overlapping multi-Gaussian probe
    shape = (7, 11, 12)
    spacing = np.array([3.5, 2.0, 1.8], dtype=np.float64)
    rec_list = []
    for _ in range(12):
        Q_rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        w = rng.uniform(1.5, 3.8, size=3)
        Sig = Q_rot @ np.diag(w ** 2) @ Q_rot.T
        P = np.linalg.inv(Sig)
        hb = 3.75 * np.sqrt(np.diag(Sig))
        c = np.array([rng.uniform(2.0, 20.0), rng.uniform(2.0, 18.0), rng.uniform(2.0, 18.0)])
        pk = rng.uniform(-0.6, 1.1)
        rec_list.append(np.concatenate([c, [pk], P.ravel(), hb]))
    recs = np.array(rec_list, dtype=np.float64)
    cot = rng.normal(0.0, 1.0, size=shape)
    probes.append(("rotated_anisotropic_multi", shape, spacing, recs, cot))

    # 4. Exact integer boundaries probe (support indices held fixed at exact boundaries)
    shape = (6, 8, 8)
    spacing = np.array([2.0, 2.0, 2.0], dtype=np.float64)
    P_diag = np.diag([0.25, 0.25, 0.25])
    # mean = [2.0, 3.0, 4.0], expand = [1.0, 2.0, 1.0] -> exact integer start/end!
    # Also +/- 1e-13 boundary neighbors and edge-of-grid clipping
    recs = np.array([
        [4.0, 6.0, 8.0, 0.75, *P_diag.ravel(), 2.0, 4.0, 2.0],
        [0.0, 0.0, 0.0, 0.50, *P_diag.ravel(), 2.0, 2.0, 2.0],
        [10.0, 14.0, 14.0, 0.65, *P_diag.ravel(), 2.0, 2.0, 2.0],
        [4.0 + 1e-13, 6.0 - 1e-13, 8.0, 0.40, *P_diag.ravel(), 2.0, 4.0, 2.0],
    ], dtype=np.float64)
    cot = rng.normal(0.0, 1.0, size=shape)
    probes.append(("exact_boundaries", shape, spacing, recs, cot))

    # 5. Empty intersections probe (outside grid and strictly between integer voxels)
    shape = (5, 6, 7)
    spacing = np.array([2.0, 2.0, 2.0], dtype=np.float64)
    P_id = np.eye(3, dtype=np.float64)
    recs = np.array([
        [-10.0, 4.0, 4.0, 1.0, *P_id.ravel(), 2.0, 2.0, 2.0],      # negative z outside
        [30.0, 4.0, 4.0, 1.0, *P_id.ravel(), 2.0, 2.0, 2.0],       # high z outside
        [3.0, 5.0, 7.0, 1.0, *P_id.ravel(), 0.4, 0.4, 0.4],        # strictly between integers (1.5 +/- 0.2)
        [4.0, 4.0, 4.0, 1.0, *P_id.ravel(), -0.5, 2.0, 2.0],       # negative halfbox -> z0 > z1
    ], dtype=np.float64)
    cot = rng.normal(0.0, 1.0, size=shape)
    probes.append(("empty_intersections", shape, spacing, recs, cot))

    return probes
