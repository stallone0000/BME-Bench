"""Independent 12-condition 4-site wearable gait IMU generator strictly per CONTRACT.md."""
import numpy as np

G_MAG = 9.81
DT = 0.01
N_STRIDE = 100
N_WALK = 600
N_SUBJECTS_PER_CONDITION = 24

CONDITIONS = [
    "C01_static_mount_noise",
    "C02_slow_strap_drift",
    "C03_abrupt_strap_slips",
    "C04_differential_bias",
    "C05_transient_artifacts",
    "C06_triad_packet_loss",
    "C07_whole_site_dropout",
    "C08_endpoint_dropouts",
    "C09_nonstationary_pace",
    "C10_asymmetry_impact_shift",
    "C11_tremor_modulation",
    "C12_compound_adversarial",
]


def rotvec_to_mat(rv: np.ndarray) -> np.ndarray:
    """Rodrigues formula: rv (..., 3) -> R (..., 3, 3) in SO(3)."""
    rv = np.asarray(rv, dtype=np.float64)
    theta = np.linalg.norm(rv, axis=-1, keepdims=True)
    small = theta < 1e-8
    t = theta[..., None]
    rx, ry, rz = rv[..., 0], rv[..., 1], rv[..., 2]
    z = np.zeros_like(rx)
    Kv = np.stack([
        np.stack([z, -rz, ry], axis=-1),
        np.stack([rz, z, -rx], axis=-1),
        np.stack([-ry, rx, z], axis=-1),
    ], axis=-2)
    safe_t = np.where(small[..., None], 1.0, t)
    s = np.where(small[..., None], 1.0 - t**2 / 6.0, np.sin(safe_t) / safe_t)
    c = np.where(small[..., None], 0.5 - t**2 / 24.0, (1.0 - np.cos(safe_t)) / (safe_t**2))
    eye = np.broadcast_to(np.eye(3), Kv.shape)
    return eye + s * Kv + c * (Kv @ Kv)


def right_jacobian(rv: np.ndarray) -> np.ndarray:
    """Right Jacobian J_r(rv) of SO(3): body angular velocity W = J_r(rv) @ drv/dt."""
    rv = np.asarray(rv, dtype=np.float64)
    theta = np.linalg.norm(rv, axis=-1, keepdims=True)
    small = theta < 1e-8
    t = theta[..., None]
    rx, ry, rz = rv[..., 0], rv[..., 1], rv[..., 2]
    z = np.zeros_like(rx)
    Kv = np.stack([
        np.stack([z, -rz, ry], axis=-1),
        np.stack([rz, z, -rx], axis=-1),
        np.stack([-ry, rx, z], axis=-1),
    ], axis=-2)
    safe_t = np.where(small[..., None], 1.0, t)
    c1 = np.where(small[..., None], 0.5 - t**2 / 24.0, (1.0 - np.cos(safe_t)) / (safe_t**2))
    c2 = np.where(small[..., None], 1.0 / 6.0 - t**2 / 120.0, (safe_t - np.sin(safe_t)) / (safe_t**3))
    eye = np.broadcast_to(np.eye(3), Kv.shape)
    return eye - c1 * Kv + c2 * (Kv @ Kv)


def _eval_fourier(phase: np.ndarray, dc: np.ndarray, ab: np.ndarray):
    val = np.broadcast_to(dc, (len(phase), 3)).copy()
    dval = np.zeros_like(val)
    for k in range(1, len(ab) + 1):
        ang = 2.0 * np.pi * k * phase[:, None]
        ca, sa = np.cos(ang), np.sin(ang)
        a_k = ab[k - 1, :, 0]
        b_k = ab[k - 1, :, 1]
        val += a_k * ca + b_k * sa
        dval += (2.0 * np.pi * k) * (-a_k * sa + b_k * ca)
    return val, dval


def _zero_mean_bump(phase: np.ndarray, center: float, width: float) -> np.ndarray:
    d = ((phase - center + 0.5) % 1.0) - 0.5
    raw = np.exp(-0.5 * (d / width) ** 2)
    grid = np.linspace(-0.5, 0.5, 512, endpoint=False)
    mean_val = float(np.mean(np.exp(-0.5 * (grid / width) ** 2)))
    return raw - mean_val


def _unit_vec(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def sample_subject(rng: np.random.Generator) -> dict:
    """Sample a biomechanically grounded 4-site gait subject."""
    lr_phase_offset = 0.5 + rng.uniform(-0.045, 0.045)
    lr_amp_ratio = rng.uniform(0.86, 1.14)
    hs_l = rng.uniform(0.02, 0.08)
    hs_r = (hs_l + lr_phase_offset) % 1.0
    to_l = (hs_l + rng.uniform(0.56, 0.63)) % 1.0
    to_r = (hs_r + rng.uniform(0.56, 0.63)) % 1.0

    orient = []
    lin_acc = []

    # Site 0: Head
    h_dc = rng.normal([0.0, 0.08, 0.0], [0.03, 0.04, 0.025])
    h_ab = np.zeros((3, 3, 2))
    h_ab[0] = rng.normal(0, [[0.06, 0.06], [0.05, 0.05], [0.08, 0.08]])
    h_ab[1] = rng.normal(0, [[0.03, 0.03], [0.06, 0.06], [0.03, 0.03]])
    h_ab[2] = rng.normal(0, 0.015, (3, 2))
    orient.append((h_dc, h_ab))

    hl_ab = np.zeros((4, 3, 2))
    hl_ab[0] = rng.normal(0, [[0.8, 0.8], [1.2, 1.2], [0.5, 0.5]])
    hl_ab[1] = rng.normal(0, [[1.2, 1.2], [0.45, 0.45], [2.0, 2.0]])
    hl_ab[2] = rng.normal(0, [[0.45, 0.45], [0.25, 0.25], [0.65, 0.65]])
    hl_ab[3] = rng.normal(0, 0.2, (3, 2))
    lin_acc.append((np.zeros(3), hl_ab))

    # Site 1: Lower back / lumbar pelvis
    b_dc = rng.normal([0.0, 0.11, 0.0], [0.03, 0.05, 0.03])
    b_ab = np.zeros((3, 3, 2))
    b_ab[0] = rng.normal(0, [[0.10, 0.10], [0.07, 0.07], [0.12, 0.12]])
    b_ab[1] = rng.normal(0, [[0.04, 0.04], [0.08, 0.08], [0.04, 0.04]])
    b_ab[2] = rng.normal(0, 0.02, (3, 2))
    orient.append((b_dc, b_ab))

    bl_ab = np.zeros((4, 3, 2))
    bl_ab[0] = rng.normal(0, [[1.0, 1.0], [1.6, 1.6], [0.7, 0.7]])
    bl_ab[1] = rng.normal(0, [[1.9, 1.9], [0.65, 0.65], [2.9, 2.9]])
    bl_ab[2] = rng.normal(0, [[0.85, 0.85], [0.45, 0.45], [1.1, 1.1]])
    bl_ab[3] = rng.normal(0, 0.35, (3, 2))
    lin_acc.append((np.zeros(3), bl_ab))

    # Sites 2, 3: Left & Right feet
    f_pitch = rng.uniform(0.46, 0.72)
    f_roll = rng.uniform(0.08, 0.16)
    f_yaw = rng.uniform(0.08, 0.18)
    foot_o = np.zeros((4, 3, 2))
    foot_o[0, 1] = [-0.64 * f_pitch, -0.34 * f_pitch]
    foot_o[1, 1] = [0.21 * f_pitch, -0.19 * f_pitch]
    foot_o[2, 1] = [-0.06 * f_pitch, 0.07 * f_pitch]
    foot_o[3, 1] = [0.02 * f_pitch, -0.025 * f_pitch]
    foot_o[0, 0] = rng.normal(0, f_roll, 2)
    foot_o[1, 0] = rng.normal(0, 0.4 * f_roll, 2)
    foot_o[0, 2] = rng.normal(0, f_yaw, 2)
    foot_o[1, 2] = rng.normal(0, 0.4 * f_yaw, 2)

    foot_l = np.zeros((4, 3, 2))
    foot_l[0] = rng.normal(0, [[3.0, 3.0], [1.1, 1.1], [2.6, 2.6]])
    foot_l[1] = rng.normal(0, [[2.1, 2.1], [0.7, 0.7], [2.0, 2.0]])
    foot_l[2] = rng.normal(0, [[1.1, 1.1], [0.4, 0.4], [1.1, 1.1]])
    foot_l[3] = rng.normal(0, [[0.5, 0.5], [0.25, 0.25], [0.5, 0.5]])

    impacts = []
    for side in range(2):
        sgn = 1.0 if side == 0 else -1.0
        sc = 1.0 if side == 0 else lr_amp_ratio
        f_dc = rng.normal([0.04 * sgn, 0.06, 0.05 * sgn], [0.03, 0.04, 0.035])
        ab = foot_o.copy() * sc
        ab[:, 0, :] *= sgn
        ab[:, 2, :] *= sgn
        ab += rng.normal(0, 0.015, ab.shape)
        orient.append((f_dc, ab))

        lab = foot_l.copy() * sc
        lab[:, 1, :] *= sgn
        lab += rng.normal(0, 0.22, lab.shape)
        lin_acc.append((np.zeros(3), lab))

        hs_vec = np.array([
            rng.uniform(-10.5, -5.5),
            sgn * rng.uniform(-2.2, 2.2),
            rng.uniform(9.0, 17.0),
        ]) * sc
        to_vec = np.array([
            rng.uniform(3.5, 7.5),
            sgn * rng.uniform(-1.5, 1.5),
            rng.uniform(-6.5, -3.0),
        ]) * sc
        impacts.append({
            "hs_phase": hs_l if side == 0 else hs_r,
            "to_phase": to_l if side == 0 else to_r,
            "hs_vec": hs_vec,
            "to_vec": to_vec,
            "hs_w": rng.uniform(0.028, 0.042),
            "to_w": rng.uniform(0.038, 0.054),
        })

    return {
        "orient": orient,
        "lin_acc": lin_acc,
        "impacts": impacts,
        "lr_phase_offset": lr_phase_offset,
    }


def render_clean(
    subj: dict,
    phase: np.ndarray,
    rate: np.ndarray,
    t: np.ndarray,
    orient_scale: np.ndarray = None,
    lin_scale: np.ndarray = None,
    impact_scale: np.ndarray = None,
    right_phase_shift: float = 0.0,
    tremor: dict = None,
) -> np.ndarray:
    """Render clean (T, 36) signal with exact ||G||=9.81 and dG/dt = -W x G."""
    T = len(phase)
    out = np.zeros((T, 36), dtype=np.float64)
    g_world = np.array([0.0, 0.0, G_MAG])
    if orient_scale is None:
        orient_scale = np.ones(4)
    if lin_scale is None:
        lin_scale = np.ones(4)
    if impact_scale is None:
        impact_scale = np.ones(2)

    for s in range(4):
        ph = (phase + (right_phase_shift if s == 3 else 0.0)) % 1.0
        ph_eval = (ph - subj["lr_phase_offset"]) % 1.0 if s == 3 else ph

        dc, ab = subj["orient"][s]
        rv, drv_dph = _eval_fourier(ph_eval, dc, ab)
        rv = dc + (rv - dc) * orient_scale[s]
        drv_dt = (drv_dph * orient_scale[s]) * rate[:, None]

        if tremor is not None and tremor["orient_amp"] > 0.0:
            w_tr = 2.0 * np.pi * tremor["freq"]
            ang = w_tr * t + tremor["phase"][s]
            a_o = tremor["orient_amp"] * tremor["site_gain"][s]
            rv = rv + a_o * np.sin(ang)[:, None] * tremor["orient_dir"][s]
            drv_dt = drv_dt + w_tr * a_o * np.cos(ang)[:, None] * tremor["orient_dir"][s]

        R = rotvec_to_mat(rv)
        Jr = right_jacobian(rv)
        W = np.einsum("tij,tj->ti", Jr, drv_dt)
        G = np.einsum("tji,j->ti", R, g_world)

        ldc, lab = subj["lin_acc"][s]
        L, _ = _eval_fourier(ph_eval, ldc, lab)
        speed_gain = np.clip(rate, 0.5, 1.6) ** 1.1
        L = L * (lin_scale[s] * speed_gain[:, None])

        if s in (2, 3):
            imp = subj["impacts"][s - 2]
            hs_c = imp["hs_phase"] if s == 2 else (imp["hs_phase"] + right_phase_shift) % 1.0
            to_c = imp["to_phase"] if s == 2 else (imp["to_phase"] + right_phase_shift) % 1.0
            hs_b = _zero_mean_bump(ph, hs_c, imp["hs_w"])[:, None]
            to_b = _zero_mean_bump(ph, to_c, imp["to_w"])[:, None]
            L = L + (hs_b * imp["hs_vec"] + to_b * imp["to_vec"]) * (impact_scale[s - 2] * speed_gain[:, None])

        if tremor is not None and tremor["lin_amp"] > 0.0:
            w_tr = 2.0 * np.pi * tremor["freq"]
            ang = w_tr * t + tremor["phase"][s]
            a_l = tremor["lin_amp"] * tremor["site_gain"][s]
            L = L + a_l * np.sin(ang)[:, None] * tremor["lin_dir"][s]

        A = L + G
        out[:, 9*s:9*s+3] = A
        out[:, 9*s+3:9*s+6] = L
        out[:, 9*s+6:9*s+9] = W

    return out


def _cap_rotvec(rv: np.ndarray, max_angle: float = 0.76) -> np.ndarray:
    n = np.linalg.norm(rv, axis=-1, keepdims=True)
    scale = np.where(n > max_angle, max_angle / np.maximum(n, 1e-12), 1.0)
    return rv * scale


def _smooth_noise(rng: np.random.Generator, T: int, std: float, rho: float = 0.15) -> np.ndarray:
    e = rng.normal(0.0, 1.0, (T, 3))
    if rho <= 0.0:
        return e * std
    y = np.zeros_like(e)
    y[0] = e[0]
    s = np.sqrt(1.0 - rho * rho)
    for i in range(1, T):
        y[i] = rho * y[i - 1] + s * e[i]
    return y * std


def generate_case(cond_idx: int, subj_idx: int, seed_base: int = 92710417):
    """Generate (stride, walk_obs, walk_clean, meta) for one (condition, subject)."""
    rng = np.random.default_rng(seed_base + cond_idx * 2029 + subj_idx * 73)
    cname = CONDITIONS[cond_idx]
    subj = sample_subject(rng)

    t_s = np.arange(N_STRIDE) * DT
    t_w = np.arange(N_WALK) * DT
    stride = render_clean(subj, t_s, np.ones(N_STRIDE), t_s)

    phi0 = rng.uniform(0.0, 1.0)
    f0 = rng.uniform(0.84, 1.18)
    f1 = np.clip(f0 + rng.uniform(-0.08, 0.08), 0.70, 1.35)
    rate = np.linspace(f0, f1, N_WALK)
    orient_scale = rng.uniform(0.96, 1.04, 4)
    lin_scale = rng.uniform(0.86, 1.16, 4)
    impact_scale = rng.uniform(0.84, 1.18, 2)
    right_shift = rng.uniform(-0.012, 0.012)
    tremor = None

    if cname == "C09_nonstationary_pace":
        mode = subj_idx % 3
        if mode == 0:
            rate = np.linspace(rng.uniform(0.58, 0.74), rng.uniform(1.26, 1.52), N_WALK)
        elif mode == 1:
            rate = np.linspace(rng.uniform(1.26, 1.52), rng.uniform(0.58, 0.74), N_WALK)
        else:
            base = rng.uniform(0.96, 1.14)
            amp_f = rng.uniform(0.25, 0.35)
            rate = np.clip(base + amp_f * np.sin(2.0 * np.pi * t_w / 6.0 + rng.uniform(0, 6.28)), 0.56, 1.54)
    elif cname == "C10_asymmetry_impact_shift":
        right_shift = rng.choice([-1.0, 1.0]) * rng.uniform(0.018, 0.036)
        orient_scale = rng.uniform(0.94, 1.06, 4)
        lin_scale = rng.uniform(0.74, 1.30, 4)
        impact_scale = rng.uniform(0.65, 1.44, 2)
    elif cname == "C11_tremor_modulation":
        tremor = {
            "freq": rng.uniform(4.5, 6.8),
            "orient_amp": rng.uniform(0.004, 0.008),
            "lin_amp": rng.uniform(0.35, 0.72),
            "site_gain": rng.uniform(0.6, 1.15, 4),
            "phase": rng.uniform(0, 2 * np.pi, 4),
            "orient_dir": np.array([_unit_vec(rng) for _ in range(4)]),
            "lin_dir": np.array([_unit_vec(rng) for _ in range(4)]),
        }
    elif cname == "C12_compound_adversarial":
        rate = np.linspace(rng.uniform(0.72, 0.92), rng.uniform(1.12, 1.38), N_WALK)
        if subj_idx % 2 == 1:
            rate = rate[::-1].copy()
        right_shift = rng.choice([-1.0, 1.0]) * rng.uniform(0.014, 0.028)
        orient_scale = rng.uniform(0.95, 1.05, 4)
        lin_scale = rng.uniform(0.82, 1.20, 4)
        impact_scale = rng.uniform(0.76, 1.28, 2)
        tremor = {
            "freq": rng.uniform(4.8, 6.4),
            "orient_amp": rng.uniform(0.003, 0.006),
            "lin_amp": rng.uniform(0.24, 0.44),
            "site_gain": rng.uniform(0.5, 1.05, 4),
            "phase": rng.uniform(0, 2 * np.pi, 4),
            "orient_dir": np.array([_unit_vec(rng) for _ in range(4)]),
            "lin_dir": np.array([_unit_vec(rng) for _ in range(4)]),
        }

    phase = (phi0 + np.cumsum(rate) * DT - rate[0] * DT) % 1.0
    walk_clean = render_clean(
        subj, phase, rate, t_w,
        orient_scale=orient_scale, lin_scale=lin_scale,
        impact_scale=impact_scale, right_phase_shift=right_shift, tremor=tremor,
    )

    walk_obs = np.zeros_like(walk_clean)
    u = np.linspace(0.0, 1.0, N_WALK)

    noise_A = 0.16
    noise_L = 0.15
    noise_W = 0.052
    noise_rho = 0.15
    bias_A_rad = 0.10
    bias_A_lat = 0.008
    bias_L_std = 0.045
    bias_W_std = 0.012
    mount_ang_range = (0.24, 0.58)
    drift_amp = 0.0
    n_slips = 0
    slip_amp = 0.0
    n_artifacts_per_site = 0
    art_scale = 0.0
    drop_triad_count = 1
    drop_triad_len = (10, 20)
    drop_site_count = 0
    drop_site_len = (0, 0)
    endpoint_mode = False

    if cname == "C01_static_mount_noise":
        mount_ang_range = (0.38, 0.74)
        noise_A, noise_L, noise_W = 0.22, 0.21, 0.070
    elif cname == "C02_slow_strap_drift":
        mount_ang_range = (0.15, 0.40)
        drift_amp = 0.34
    elif cname == "C03_abrupt_strap_slips":
        mount_ang_range = (0.15, 0.40)
        n_slips = 1 if (subj_idx % 2 == 0) else 2
        slip_amp = 0.34
    elif cname == "C04_differential_bias":
        bias_A_rad = 0.38
        bias_A_lat = 0.012
        bias_L_std = 0.16
        bias_W_std = 0.036
        mount_ang_range = (0.25, 0.60)
    elif cname == "C05_transient_artifacts":
        n_artifacts_per_site = 4
        art_scale = 1.0
        mount_ang_range = (0.25, 0.58)
    elif cname == "C06_triad_packet_loss":
        drop_triad_count = 3
        drop_triad_len = (24, 52)
        mount_ang_range = (0.25, 0.58)
    elif cname == "C07_whole_site_dropout":
        drop_triad_count = 1
        drop_site_count = 2
        drop_site_len = (14, 28)
        mount_ang_range = (0.25, 0.58)
    elif cname == "C08_endpoint_dropouts":
        endpoint_mode = True
        drop_triad_count = 1
        mount_ang_range = (0.25, 0.58)
    elif cname == "C09_nonstationary_pace":
        mount_ang_range = (0.28, 0.62)
        drift_amp = 0.10
    elif cname == "C10_asymmetry_impact_shift":
        mount_ang_range = (0.28, 0.62)
        n_artifacts_per_site = 1
        art_scale = 0.7
    elif cname == "C11_tremor_modulation":
        mount_ang_range = (0.25, 0.58)
        noise_A, noise_L, noise_W = 0.16, 0.15, 0.052
    elif cname == "C12_compound_adversarial":
        mount_ang_range = (0.20, 0.44)
        drift_amp = 0.15
        n_slips = 1
        slip_amp = 0.26
        bias_A_rad = 0.22
        bias_L_std = 0.09
        bias_W_std = 0.022
        n_artifacts_per_site = 2
        art_scale = 0.80
        drop_triad_count = 2
        drop_triad_len = (16, 30)
        drop_site_count = 1
        drop_site_len = (12, 20)
        endpoint_mode = True

    for s in range(4):
        ang0 = rng.uniform(*mount_ang_range)
        rv0 = _unit_vec(rng) * ang0
        rv_t = np.broadcast_to(rv0, (N_WALK, 3)).copy()

        if drift_amp > 0.0:
            d1 = _unit_vec(rng) * rng.uniform(0.5 * drift_amp, drift_amp)
            d2 = _unit_vec(rng) * rng.uniform(0.2 * drift_amp, 0.45 * drift_amp)
            rv_t += (u - 0.5)[:, None] * d1 + np.sin(np.pi * u)[:, None] * d2

        if n_slips > 0:
            if n_slips == 1:
                slip_times = [int(rng.integers(200, 400))]
            else:
                slip_times = [int(rng.integers(150, 230)), int(rng.integers(370, 450))]
            for st in slip_times:
                jump = _unit_vec(rng) * rng.uniform(0.65 * slip_amp, slip_amp)
                ramp_len = int(rng.integers(1, 3))
                ramp = np.clip((np.arange(N_WALK) - st) / max(ramp_len, 1), 0.0, 1.0)
                rv_t += ramp[:, None] * jump

        rv_t = _cap_rotvec(rv_t, max_angle=0.76)
        Rm = rotvec_to_mat(rv_t)

        A_c = walk_clean[:, 9*s:9*s+3]
        L_c = walk_clean[:, 9*s+3:9*s+6]
        W_c = walk_clean[:, 9*s+6:9*s+9]

        A_m = np.einsum("tij,tj->ti", Rm, A_c)
        L_m = np.einsum("tij,tj->ti", Rm, L_c)
        W_m = np.einsum("tij,tj->ti", Rm, W_c)

        g_mean = np.mean(A_m - L_m, axis=0)
        g_hat = g_mean / max(float(np.linalg.norm(g_mean)), 1e-12)
        bA = rng.normal(0.0, bias_A_rad) * g_hat + rng.normal(0.0, bias_A_lat, 3)
        bL = rng.normal(0.0, bias_L_std, 3)
        bW = rng.normal(0.0, bias_W_std, 3)
        A_m += bA
        L_m += bL
        W_m += bW

        if cname == "C04_differential_bias":
            L_m += (u - 0.5)[:, None] * rng.normal(0.0, 0.06, 3)
            W_m += (u - 0.5)[:, None] * rng.normal(0.0, 0.015, 3)

        A_m += _smooth_noise(rng, N_WALK, noise_A, noise_rho)
        L_m += _smooth_noise(rng, N_WALK, noise_L, noise_rho)
        W_m += _smooth_noise(rng, N_WALK, noise_W, noise_rho)

        for _ in range(n_artifacts_per_site):
            triad = int(rng.integers(0, 3))
            t0 = int(rng.integers(25, N_WALK - 35))
            dur = int(rng.integers(2, 8))
            win = np.hanning(dur + 2)[1:-1][:, None]
            if triad == 0:
                A_m[t0:t0+dur] += win * _unit_vec(rng) * rng.uniform(4.5, 13.0) * art_scale
            elif triad == 1:
                L_m[t0:t0+dur] += win * _unit_vec(rng) * rng.uniform(4.0, 11.0) * art_scale
            else:
                W_m[t0:t0+dur] += win * _unit_vec(rng) * rng.uniform(1.4, 4.0) * art_scale

        for _ in range(drop_triad_count):
            triad = int(rng.integers(0, 3))
            dur = int(rng.integers(drop_triad_len[0], drop_triad_len[1] + 1))
            t0 = int(rng.integers(30, N_WALK - 30 - dur))
            if triad == 0:
                A_m[t0:t0+dur] = np.nan
            elif triad == 1:
                L_m[t0:t0+dur] = np.nan
            else:
                W_m[t0:t0+dur] = np.nan

        if drop_site_count > 0 and (cname != "C07_whole_site_dropout" or (s + subj_idx) % 2 == 0):
            for k_ds in range(drop_site_count):
                dur = int(rng.integers(drop_site_len[0], drop_site_len[1] + 1))
                lo = 50 + k_ds * 230
                hi = min(N_WALK - 50 - dur, lo + 180)
                if hi > lo:
                    t0 = int(rng.integers(lo, hi))
                    A_m[t0:t0+dur] = np.nan
                    L_m[t0:t0+dur] = np.nan
                    W_m[t0:t0+dur] = np.nan

        if endpoint_mode:
            which_end = (s + subj_idx) % 3
            whole = ((s + subj_idx) % 2 == 0)
            for end_flag in ([0] if which_end == 0 else [1] if which_end == 1 else [0, 1]):
                dur = int(rng.integers(10, 22))
                sl = slice(0, dur) if end_flag == 0 else slice(N_WALK - dur, N_WALK)
                if whole:
                    A_m[sl] = np.nan
                    L_m[sl] = np.nan
                    W_m[sl] = np.nan
                else:
                    triad = int(rng.integers(0, 3))
                    if triad == 0:
                        A_m[sl] = np.nan
                    elif triad == 1:
                        L_m[sl] = np.nan
                    else:
                        W_m[sl] = np.nan

        walk_obs[:, 9*s:9*s+3] = A_m
        walk_obs[:, 9*s+3:9*s+6] = L_m
        walk_obs[:, 9*s+6:9*s+9] = W_m

    return stride, walk_obs, walk_clean, {"condition": cname, "subject": subj_idx}
