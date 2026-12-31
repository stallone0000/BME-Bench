"""Independent biomechanical gait and wearable 3-IMU field-recorder simulator.

Strictly implements the physical envelope and recorder conventions in CONTRACT.md
with fresh hidden seeds, non-integer smooth clock-warp spectra, varied beacon
bias envelopes, and participant-consistent multi-segment inertial mechanics.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

G = 9.80665
N_FIELD = 2048
M_LAB = 1536
FS = 100.0
DEFAULT_SEED_BASE = 739151

REGIMES = [
    "R01_nominal_field",
    "R02_beacon_bias_bursts",
    "R03_nonlinear_clock_warp",
    "R04_packet_dropouts",
    "R05_mount_vibration",
    "R06_impulsive_artifacts",
    "R07_cadence_drift",
    "R08_asymmetric_limp",
    "R09_brisk_loading_short_ds",
    "R10_slow_prolonged_ds",
    "R11_soft_tissue_coupling",
    "R12_combined_adversarial",
]


def _quat_conj(q: np.ndarray) -> np.ndarray:
    qc = q.copy()
    qc[..., 1:] *= -1.0
    return qc


def _quat_rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(n, 1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    tx = 2.0 * (y * v[..., 2] - z * v[..., 1])
    ty = 2.0 * (z * v[..., 0] - x * v[..., 2])
    tz = 2.0 * (x * v[..., 1] - y * v[..., 0])
    vx = v[..., 0] + w * tx + (y * tz - z * ty)
    vy = v[..., 1] + w * ty + (z * tx - x * tz)
    vz = v[..., 2] + w * tz + (x * ty - y * tx)
    return np.stack([vx, vy, vz], axis=-1)


def _smooth_stance_grf(
    phi: np.ndarray,
    duty: float,
    wa: float,
    po: float,
    dip: float,
    c1: float = 0.22,
    c2: float = 0.78,
    cdip: float = 0.50,
) -> np.ndarray:
    u = ((phi % (2.0 * np.pi)) / (2.0 * np.pi)) / duty
    y = np.zeros_like(u, dtype=np.float64)
    m = (u > 0.0) & (u < 1.0)
    um = u[m]
    env = np.sin(np.pi * um) ** 0.85
    h1 = (0.30 * wa) * np.exp(-0.5 * ((um - c1) / 0.14) ** 2)
    h2 = (0.28 * po) * np.exp(-0.5 * ((um - c2) / 0.14) ** 2)
    val = -(0.22 * dip) * np.exp(-0.5 * ((um - cdip) / 0.16) ** 2)
    y[m] = env * (0.96 + h1 + h2 + val)
    return y


def _make_phase_and_forces(
    t_ticks: np.ndarray,
    freq0: float,
    phase0: float,
    duty_l: float,
    duty_r: float,
    asym_rad: float,
    wa_l: float,
    wa_r: float,
    po_l: float,
    po_r: float,
    dip: float,
    amp_asym: float,
    c1: float,
    c2: float,
    cdip: float,
    cadence_ramp: float,
    cadence_sin_amp: float,
    cadence_sin_phase: float,
    total_len_ticks: float,
):
    """Evaluate continuous phase and true bilateral vGRF at arbitrary tick times."""
    t_sec = t_ticks / FS
    T_sec = total_len_ticks / FS
    s = t_sec / T_sec
    int_f = freq0 * (
        t_sec
        + cadence_ramp * T_sec * (0.5 * s * s - 0.5 * s)
        - cadence_sin_amp
        * (T_sec / (2.0 * np.pi))
        * (np.cos(2.0 * np.pi * s + cadence_sin_phase) - np.cos(cadence_sin_phase))
    )
    phi = phase0 + 2.0 * np.pi * int_f
    inst_freq = freq0 * (
        1.0
        + cadence_ramp * (s - 0.5)
        + cadence_sin_amp * np.sin(2.0 * np.pi * s + cadence_sin_phase)
    )

    phi_l = phi
    phi_r = phi + np.pi + asym_rad

    y_l = _smooth_stance_grf(phi_l, duty_l, wa_l, po_l, dip, c1, c2, cdip) * (1.0 + amp_asym)
    y_r = _smooth_stance_grf(phi_r, duty_r, wa_r, po_r, dip, c1, c2, cdip) * (1.0 - amp_asym)

    grid = np.linspace(0.0, 2.0 * np.pi, 1024, endpoint=False)
    ref_l = _smooth_stance_grf(grid, duty_l, wa_l, po_l, dip, c1, c2, cdip) * (1.0 + amp_asym)
    ref_r = _smooth_stance_grf(grid + np.pi + asym_rad, duty_r, wa_r, po_r, dip, c1, c2, cdip) * (1.0 - amp_asym)
    scale = float(np.mean(ref_l + ref_r))
    y_l = y_l / scale
    y_r = y_r / scale

    Y = np.stack([y_l, y_r], axis=-1)
    return phi_l, phi_r, inst_freq, Y


def _eval_world_kinematics(
    t_ticks: np.ndarray,
    walk_cfg: dict,
    part: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute continuous-time biomechanical world-frame IMU and true vGRF."""
    t_min = float(np.min(t_ticks)) - 40.0
    t_max = float(np.max(t_ticks)) + 40.0
    dt_ticks = 0.5
    grid_t = np.arange(np.floor(t_min), np.ceil(t_max) + dt_ticks, dt_ticks, dtype=np.float64)
    dt_sec = dt_ticks / FS

    phi_l, phi_r, inst_f, Y_g = _make_phase_and_forces(
        grid_t,
        freq0=walk_cfg["freq0"],
        phase0=walk_cfg["phase0"],
        duty_l=walk_cfg["duty_l"],
        duty_r=walk_cfg["duty_r"],
        asym_rad=walk_cfg["asym_rad"],
        wa_l=walk_cfg["wa_l"],
        wa_r=walk_cfg["wa_r"],
        po_l=walk_cfg["po_l"],
        po_r=walk_cfg["po_r"],
        dip=walk_cfg["dip"],
        amp_asym=walk_cfg["amp_asym"],
        c1=walk_cfg["c1"],
        c2=walk_cfg["c2"],
        cdip=walk_cfg["cdip"],
        cadence_ramp=walk_cfg["cadence_ramp"],
        cadence_sin_amp=walk_cfg["cadence_sin_amp"],
        cadence_sin_phase=walk_cfg["cadence_sin_phase"],
        total_len_ticks=walk_cfg["total_len_ticks"],
    )

    yL, yR = Y_g[:, 0], Y_g[:, 1]
    S = yL + yR
    D = yL - yR
    dS = np.gradient(S, dt_sec)
    dD = np.gradient(D, dt_sec)
    dyL = np.gradient(yL, dt_sec)
    dyR = np.gradient(yR, dt_sec)

    excursion = walk_cfg["excursion"]
    speed_scale = (inst_f / 0.95) * excursion

    x_g = np.zeros((len(grid_t), 3, 6), dtype=np.float64)

    foot_az_kin = []
    for j, (ph, yj, dyj, duty, sgn) in enumerate([
        (phi_l, yL, dyL, walk_cfg["duty_l"], +1.0),
        (phi_r, yR, dyR, walk_cfg["duty_r"], -1.0),
    ]):
        uc = (ph % (2.0 * np.pi)) / (2.0 * np.pi)
        sw = np.clip((uc - duty) / (1.0 - duty), 0.0, 1.0)
        in_sw = (uc >= duty).astype(np.float64)
        sw_env = (np.sin(np.pi * sw) ** 1.2) * in_sw

        d_hs = ((uc - 0.03 + 0.5) % 1.0) - 0.5
        d_to = ((uc - duty + 0.5) % 1.0) - 0.5
        hs = np.exp(-0.5 * (d_hs / 0.032) ** 2)
        to = np.exp(-0.5 * (d_to / 0.042) ** 2)

        ax = speed_scale * (22.0 * in_sw * np.sin(2.0 * np.pi * sw) - 14.5 * hs + 9.5 * to) - 0.35 * dyj
        az = -3.8 * (yj - 0.35) + speed_scale * (5.2 * sw_env + 2.6 * to - 2.8 * hs) - 0.18 * dyj
        ay = sgn * (0.58 * (yj - 0.35) - 0.36 * sw_env + 0.08 * np.sin(ph))
        wy = 1.55 * (yj - 0.35) - 1.80 * speed_scale * sw_env + 0.06 * dyj
        wx = -sgn * 0.24 * np.cos(ph) + sgn * 0.05 * (yj - 0.35)
        wz = sgn * (0.30 * (yj - 0.35) + 0.12 * sw_env)

        x_g[:, j + 1] = np.column_stack([ax, ay, az, wx, wy, wz])
        foot_az_kin.append(az)

    limb_inert = part["limb_inertia"] * (foot_az_kin[0] + foot_az_kin[1])
    b_az = G * (S - 1.0) - limb_inert + part["trunk_az_cos"] * np.cos(2.0 * phi_l + part["trunk_az_ph"])
    b_ay = -0.58 * D - 0.032 * dD + part["sway_amp"] * np.sin(phi_l + part["sway_phase"])
    b_ax = -0.17 * dS - 0.32 * speed_scale * np.sin(2.0 * phi_l + 0.20) + part["ap_asym"] * D
    b_wx = 0.14 * np.sin(phi_l + part["roll_phase"]) - 0.015 * dD
    b_wy = 0.10 * D + 0.038 * np.cos(2.0 * phi_l) + 0.012 * dS
    b_wz = -0.34 * D + part["yaw_sway"] * np.cos(phi_l + part["sway_phase"])
    x_g[:, 0] = np.column_stack([b_ax, b_ay, b_az, b_wx, b_wy, b_wz])

    fs_g = FS / dt_ticks
    for site, (fn, zeta) in enumerate([
        (part["back_fn"], part["back_zeta"]),
        (part["foot_fn"], part["foot_zeta"]),
        (part["foot_fn"], part["foot_zeta"]),
    ]):
        if fn < 70.0:
            wn = 2.0 * np.pi * fn
            b_s = [wn * wn]
            a_s = [1.0, 2.0 * zeta * wn, wn * wn]
            b_z, a_z = signal.bilinear(b_s, a_s, fs=fs_g)
            zi = signal.lfilter_zi(b_z, a_z)
            for c in range(6):
                y0 = x_g[0, site, c]
                x_g[:, site, c], _ = signal.lfilter(b_z, a_z, x_g[:, site, c], zi=zi * y0)

    for site in range(3):
        Ma = part["gain_acc"][site] * part["couple_acc"][site]
        Mw = part["gain_gyr"][site] * part["couple_gyr"][site]
        x_g[:, site, :3] = x_g[:, site, :3] @ Ma.T
        x_g[:, site, 3:] = x_g[:, site, 3:] @ Mw.T

    x_out = np.zeros((len(t_ticks), 3, 6), dtype=np.float64)
    for site in range(3):
        t_query = t_ticks - part["delay_ticks"][site]
        for c in range(6):
            x_out[:, site, c] = np.interp(t_query, grid_t, x_g[:, site, c])

    Y_out = np.zeros((len(t_ticks), 2), dtype=np.float64)
    for j in range(2):
        Y_out[:, j] = np.interp(t_ticks, grid_t, Y_g[:, j])
    return x_out, Y_out


def _small_coupling_matrix(rng: np.random.Generator, strength: float) -> np.ndarray:
    ang = rng.normal(0.0, strength, size=3)
    cx, sx = np.cos(ang[0]), np.sin(ang[0])
    cy, sy = np.cos(ang[1]), np.sin(ang[1])
    cz, sz = np.cos(ang[2]), np.sin(ang[2])
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx
    C = np.eye(3) + rng.normal(0.0, 0.35 * strength, size=(3, 3))
    np.fill_diagonal(C, 1.0)
    return C @ R


def _sample_participant(rng: np.random.Generator, regime: str) -> dict:
    strong_st = regime in ("R11_soft_tissue_coupling", "R12_combined_adversarial")
    heavy_sway = regime in ("R10_slow_prolonged_ds", "R11_soft_tissue_coupling", "R12_combined_adversarial")

    gain_sd = 0.14 if strong_st else 0.09
    couple_sd = 0.10 if strong_st else 0.05
    delay_hi = 2.2 if strong_st else 1.2

    gain_acc = [np.clip(rng.normal(1.0, gain_sd, size=3), 0.72, 1.32) for _ in range(3)]
    gain_gyr = [np.clip(rng.normal(1.0, gain_sd, size=3), 0.72, 1.32) for _ in range(3)]
    couple_acc = [_small_coupling_matrix(rng, couple_sd) for _ in range(3)]
    couple_gyr = [_small_coupling_matrix(rng, couple_sd) for _ in range(3)]

    return dict(
        gain_acc=gain_acc,
        gain_gyr=gain_gyr,
        couple_acc=couple_acc,
        couple_gyr=couple_gyr,
        delay_ticks=[
            float(rng.uniform(-0.5, delay_hi)),
            float(rng.uniform(-0.8, 0.8 * delay_hi)),
            float(rng.uniform(-0.8, 0.8 * delay_hi)),
        ],
        back_fn=float(rng.uniform(7.5, 12.5) if strong_st else rng.uniform(13.0, 22.0)),
        back_zeta=float(rng.uniform(0.42, 0.65) if strong_st else rng.uniform(0.60, 0.88)),
        foot_fn=float(rng.uniform(14.0, 22.0) if strong_st else rng.uniform(22.0, 35.0)),
        foot_zeta=float(rng.uniform(0.55, 0.82)),
        limb_inertia=float(rng.uniform(0.06, 0.13) if strong_st else rng.uniform(0.04, 0.09)),
        trunk_az_cos=float(rng.uniform(-0.05, 0.05)),
        trunk_az_ph=float(rng.uniform(0.0, 2.0 * np.pi)),
        limp_sign=float(rng.choice([-1.0, 1.0])),
        sway_amp=float(rng.uniform(0.18, 0.38) if heavy_sway else rng.uniform(0.06, 0.20)),
        sway_phase=float(rng.uniform(0.0, 2.0 * np.pi)),
        roll_phase=float(rng.uniform(0.0, 2.0 * np.pi)),
        yaw_sway=float(rng.uniform(0.04, 0.12) if heavy_sway else rng.uniform(0.02, 0.07)),
        ap_asym=float(rng.uniform(-0.08, 0.08)),
    )


def _sample_walk_cfg(
    rng: np.random.Generator, regime: str, is_field: bool, length: int, limp_sign: float
) -> dict:
    if regime == "R09_brisk_loading_short_ds":
        freq0 = float(rng.uniform(1.04, 1.18))
        duty_base = float(rng.uniform(0.575, 0.605))
        wa_base = float(rng.uniform(1.18, 1.40))
        po_base = float(rng.uniform(1.08, 1.25))
        dip = float(rng.uniform(1.10, 1.35))
        excursion = float(rng.uniform(1.08, 1.24))
    elif regime == "R10_slow_prolonged_ds":
        freq0 = float(rng.uniform(0.76, 0.88))
        duty_base = float(rng.uniform(0.655, 0.695))
        wa_base = float(rng.uniform(0.78, 0.96))
        po_base = float(rng.uniform(0.82, 0.98))
        dip = float(rng.uniform(0.55, 0.85))
        excursion = float(rng.uniform(0.78, 0.94))
    else:
        freq0 = float(rng.uniform(0.86, 1.08))
        duty_base = float(rng.uniform(0.605, 0.655))
        wa_base = float(rng.uniform(0.90, 1.18))
        po_base = float(rng.uniform(0.90, 1.15))
        dip = float(rng.uniform(0.80, 1.15))
        excursion = float(rng.uniform(0.88, 1.14))

    if not is_field:
        freq0 = float(np.clip(freq0 * rng.uniform(0.94, 1.06), 0.75, 1.18))

    if regime in ("R08_asymmetric_limp", "R12_combined_adversarial"):
        asym_rad = float(limp_sign * rng.uniform(0.10, 0.22))
        duty_diff = float(limp_sign * rng.uniform(0.020, 0.040))
        wa_diff = float(limp_sign * rng.uniform(0.12, 0.24))
        amp_asym = float(limp_sign * rng.uniform(0.035, 0.075))
    else:
        asym_rad = float(rng.uniform(-0.07, 0.07))
        duty_diff = float(rng.uniform(-0.012, 0.012))
        wa_diff = float(rng.uniform(-0.06, 0.06))
        amp_asym = float(rng.uniform(-0.025, 0.025))

    if is_field and regime in ("R07_cadence_drift", "R12_combined_adversarial"):
        cadence_ramp = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.10, 0.19))
        cadence_sin_amp = float(rng.uniform(0.05, 0.10))
    elif is_field:
        cadence_ramp = float(rng.uniform(-0.05, 0.05))
        cadence_sin_amp = float(rng.uniform(0.015, 0.04))
    else:
        cadence_ramp = float(rng.uniform(-0.02, 0.02))
        cadence_sin_amp = float(rng.uniform(0.0, 0.015))

    min_duty = 0.605 + abs(asym_rad) / (2.0 * np.pi)
    duty_l = float(np.clip(max(duty_base + duty_diff, min_duty), 0.59, 0.72))
    duty_r = float(np.clip(max(duty_base - duty_diff, min_duty), 0.59, 0.72))

    return dict(
        freq0=freq0,
        phase0=float(rng.uniform(0.0, 2.0 * np.pi)),
        duty_l=duty_l,
        duty_r=duty_r,
        asym_rad=asym_rad,
        wa_l=float(np.clip(wa_base + wa_diff, 0.70, 1.50)),
        wa_r=float(np.clip(wa_base - wa_diff, 0.70, 1.50)),
        po_l=float(np.clip(po_base + 0.5 * wa_diff, 0.75, 1.35)),
        po_r=float(np.clip(po_base - 0.5 * wa_diff, 0.75, 1.35)),
        dip=dip,
        amp_asym=amp_asym,
        c1=float(rng.uniform(0.20, 0.24)),
        c2=float(rng.uniform(0.76, 0.80)),
        cdip=float(rng.uniform(0.48, 0.52)),
        excursion=excursion,
        cadence_ramp=cadence_ramp,
        cadence_sin_amp=cadence_sin_amp,
        cadence_sin_phase=float(rng.uniform(0.0, 2.0 * np.pi)),
        total_len_ticks=float(length),
    )


def _generate_clock_warp(
    rng: np.random.Generator,
    N: int,
    regime: str,
    force_endpoint_sign: tuple[float, float] | None = None,
) -> np.ndarray:
    """Smooth nonlinear clock drift with non-integer spectral components."""
    i = np.arange(N, dtype=np.float64)
    u = i / max(N - 1, 1)
    T = np.zeros((N, 2), dtype=np.float64)
    strong_warp = regime in ("R03_nonlinear_clock_warp", "R12_combined_adversarial")

    for j in range(2):
        b0 = float(rng.uniform(-8.0, 8.0) if strong_warp else rng.uniform(-6.0, 6.0))
        slope = float(rng.uniform(-0.008, 0.008) if strong_warp else rng.uniform(-0.004, 0.004))
        a1 = float(rng.uniform(3.2, 7.0) if strong_warp else rng.uniform(0.8, 2.5))
        a2 = float(rng.uniform(1.8, 4.2) if strong_warp else rng.uniform(0.2, 0.9))
        a3 = float(rng.uniform(1.2, 3.0) if strong_warp else 0.0)
        f1 = float(rng.uniform(0.65, 1.35))
        f2 = float(rng.uniform(1.55, 2.45))
        f3 = float(rng.uniform(2.55, 3.35))
        p1 = float(rng.uniform(0.0, 2.0 * np.pi))
        p2 = float(rng.uniform(0.0, 2.0 * np.pi))
        p3 = float(rng.uniform(0.0, 2.0 * np.pi))
        quad = float(rng.uniform(-3.0, 3.0) if strong_warp else rng.uniform(-0.8, 0.8))
        cub = float(rng.uniform(-1.8, 1.8) if strong_warp else rng.uniform(-0.4, 0.4))

        if force_endpoint_sign is not None:
            b0 = float(force_endpoint_sign[j])

        offset = (
            b0
            + slope * (i - 0.5 * N)
            + a1 * np.sin(2.0 * np.pi * f1 * u + p1)
            + a2 * np.sin(2.0 * np.pi * f2 * u + p2)
            + a3 * np.sin(2.0 * np.pi * f3 * u + p3)
            + quad * ((u - 0.5) ** 2 - 1.0 / 12.0)
            + cub * ((u - 0.5) ** 3)
        )
        mx = float(np.max(np.abs(offset)))
        if mx > 18.0:
            offset *= 18.0 / mx
        doff = np.diff(offset)
        max_slope = float(np.max(np.abs(doff)))
        if max_slope > 0.145:
            offset *= 0.145 / max_slope
        tj = i + offset
        dt = np.diff(tj)
        assert dt.min() >= 0.85 and dt.max() <= 1.15, f"Bad clock rate: {dt.min()}..{dt.max()}"
        T[:, j] = tj
    return T


def _generate_beacons(rng: np.random.Generator, T: np.ndarray, regime: str) -> np.ndarray:
    N = len(T)
    stamps = np.full((N, 2), np.nan, dtype=np.float64)
    heavy_bias = regime in ("R02_beacon_bias_bursts", "R12_combined_adversarial")
    sparse_warp = regime in ("R03_nonlinear_clock_warp", "R04_packet_dropouts")

    for j in range(2):
        step_lo = 28 if sparse_warp else 18
        step_hi = 55 if sparse_warp else 36
        if N < 400:
            step_lo, step_hi = 18, 30
        idx = []
        pos = int(rng.integers(5, min(35, max(6, N // 4))))
        while pos < N - 5:
            idx.append(pos)
            pos += int(rng.integers(step_lo, step_hi))
        idx = np.array(idx, dtype=int)
        jitter_sd = 0.55 if heavy_bias else 0.35
        obs = T[idx, j] + rng.normal(0.0, jitter_sd, size=len(idx))

        if N >= 512:
            n_bursts = int(rng.integers(2, 4)) if heavy_bias else int(rng.integers(1, 3))
            for _ in range(n_bursts):
                b_len = int(rng.integers(220, 480)) if heavy_bias else int(rng.integers(100, 260))
                b_start = int(rng.integers(0, max(1, N - b_len)))
                b_end = b_start + b_len
                in_b = (idx >= b_start) & (idx <= b_end)
                if np.any(in_b):
                    bias_mag = float(rng.uniform(4.5, 11.5) if heavy_bias else rng.uniform(2.5, 6.5))
                    bias_sgn = float(rng.choice([-1.0, 1.0]))
                    rel = (idx[in_b] - b_start) / max(b_len, 1)
                    shape_kind = int(rng.integers(0, 3))
                    if shape_kind == 0:
                        env = 0.75 + 0.50 * np.sin(np.pi * rel)
                    elif shape_kind == 1:
                        env = 0.65 + 0.55 * 0.5 * (1.0 - np.cos(2.0 * np.pi * rel))
                    else:
                        ramp = rel if rng.random() < 0.5 else (1.0 - rel)
                        env = 0.70 + 0.50 * ramp
                    obs[in_b] += bias_sgn * bias_mag * env

        stamps[idx, j] = obs
    return stamps


def _generate_quaternions(rng: np.random.Generator, N: int) -> np.ndarray:
    t = np.arange(N, dtype=np.float64) / FS
    q = np.zeros((N, 3, 4), dtype=np.float64)
    for s in range(3):
        base_axis = rng.normal(size=3)
        base_axis /= max(np.linalg.norm(base_axis), 1e-12)
        base_ang = rng.uniform(0.2, 2.8)
        w0 = np.cos(0.5 * base_ang)
        v0 = np.sin(0.5 * base_ang) * base_axis
        q0 = np.array([w0, v0[0], v0[1], v0[2]])

        da = (
            0.25
            * np.sin(2.0 * np.pi * 0.9 * t + rng.uniform(0, 6.28))[:, None]
            * rng.uniform(-1, 1, size=(1, 3))
        )
        ang = np.linalg.norm(da, axis=1, keepdims=True)
        axis = da / np.maximum(ang, 1e-12)
        dq = np.concatenate([np.cos(0.5 * ang), np.sin(0.5 * ang) * axis], axis=1)

        w1, x1, y1, z1 = q0
        w2, x2, y2, z2 = dq[:, 0], dq[:, 1], dq[:, 2], dq[:, 3]
        qs = np.column_stack([
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ])
        qs /= np.linalg.norm(qs, axis=1, keepdims=True)
        flips = rng.choice([-1.0, 1.0], size=(N, 1))
        q[:, s, :] = qs * flips
    return q


def generate_trial(
    regime: str,
    trial_idx: int,
    seed_base: int = DEFAULT_SEED_BASE,
    N: int = N_FIELD,
    M: int = M_LAB,
    force_endpoint_sign: tuple[float, float] | None = None,
) -> dict:
    r_idx = REGIMES.index(regime)
    seed = seed_base + r_idx * 1009 + trial_idx * 31
    rng = np.random.default_rng(seed)

    part = _sample_participant(rng, regime)
    lab_cfg = _sample_walk_cfg(rng, regime, is_field=False, length=M, limp_sign=part["limp_sign"])
    fld_cfg = _sample_walk_cfg(rng, regime, is_field=True, length=N, limp_sign=part["limp_sign"])

    t_lab = np.arange(M, dtype=np.float64)
    lab_clean, forces = _eval_world_kinematics(t_lab, lab_cfg, part)
    chan_scale = np.array([
        [0.63, 0.58, 1.14, 0.14, 0.11, 0.30],
        [12.0, 0.65, 4.80, 0.23, 1.55, 0.30],
        [12.0, 0.65, 4.80, 0.23, 1.55, 0.30],
    ])
    lab = lab_clean + rng.normal(0.0, 0.012, size=lab_clean.shape) * chan_scale[None, :, :]

    T = _generate_clock_warp(rng, N, regime, force_endpoint_sign=force_endpoint_sign)
    t_master = np.arange(N, dtype=np.float64)

    x_master, Y = _eval_world_kinematics(t_master, fld_cfg, part)
    x_left_all, _ = _eval_world_kinematics(T[:, 0], fld_cfg, part)
    x_right_all, _ = _eval_world_kinematics(T[:, 1], fld_cfg, part)

    x_world = np.empty((N, 3, 6), dtype=np.float64)
    x_world[:, 0, :] = x_master[:, 0, :]
    x_world[:, 1, :] = x_left_all[:, 1, :]
    x_world[:, 2, :] = x_right_all[:, 2, :]

    x_world += rng.normal(0.0, 0.018, size=x_world.shape) * chan_scale[None, :, :]

    if regime in ("R05_mount_vibration", "R12_combined_adversarial"):
        vib_amp_mult = 0.34 if regime == "R05_mount_vibration" else 0.22
        for s in range(3):
            ts = t_master / FS if s == 0 else T[:, s - 1] / FS
            fv = float(rng.uniform(9.5, 19.0))
            env = 0.45 + 0.55 * np.abs(np.sin(np.pi * fld_cfg["freq0"] * ts + rng.uniform(0, 6.28)))
            for c in range(6):
                ph_v = float(rng.uniform(0.0, 2.0 * np.pi))
                amp = vib_amp_mult * chan_scale[s, c] * float(rng.uniform(0.5, 1.2))
                x_world[:, s, c] += amp * env * np.sin(2.0 * np.pi * fv * ts + ph_v)
    elif regime != "R01_nominal_field":
        for s in range(3):
            ts = t_master / FS if s == 0 else T[:, s - 1] / FS
            fv = float(rng.uniform(13.0, 24.0))
            for c in range(6):
                x_world[:, s, c] += 0.03 * chan_scale[s, c] * np.sin(
                    2.0 * np.pi * fv * ts + rng.uniform(0, 6.28)
                )

    if N >= 512 and regime in ("R06_impulsive_artifacts", "R12_combined_adversarial"):
        n_spikes = int(rng.integers(28, 52)) if regime == "R06_impulsive_artifacts" else int(rng.integers(16, 30))
        for _ in range(n_spikes):
            s = int(rng.integers(0, 3))
            c = int(rng.integers(0, 6))
            i0 = int(rng.integers(2, N - 4))
            w = int(rng.integers(1, 4))
            mag = float(rng.choice([-1.0, 1.0]) * rng.uniform(4.5, 9.0)) * chan_scale[s, c]
            x_world[i0 : i0 + w, s, c] += mag

    stamps = _generate_beacons(rng, T, regime)

    q = _generate_quaternions(rng, N)
    q_inv = _quat_conj(q)
    a_spec = x_world[:, :, :3].copy()
    a_spec[:, :, 2] += G
    a_loc = _quat_rotate_vec(q_inv, a_spec)
    w_loc = _quat_rotate_vec(q_inv, x_world[:, :, 3:])
    samples = np.concatenate([a_loc, w_loc], axis=-1)

    if N >= 512 and regime in ("R04_packet_dropouts", "R12_combined_adversarial"):
        n_gaps = int(rng.integers(4, 8)) if regime == "R04_packet_dropouts" else int(rng.integers(2, 5))
        for s in range(3):
            for _ in range(n_gaps):
                g_len = int(rng.integers(6, 26))
                g_start = int(rng.integers(0, N - g_len))
                samples[g_start : g_start + g_len, s, :] = np.nan
        if regime == "R04_packet_dropouts" and (trial_idx % 2 == 0):
            sf = 1 + (trial_idx % 2)
            samples[:8, sf, :] = np.nan
            samples[-8:, 3 - sf, :] = np.nan
    elif N >= 512 and regime != "R01_nominal_field":
        for s in [1, 2]:
            if rng.random() < 0.5:
                g_len = int(rng.integers(3, 10))
                g_start = int(rng.integers(10, N - g_len - 10))
                samples[g_start : g_start + g_len, s, :] = np.nan

    assert np.all(Y >= -1e-12)
    sY = Y.sum(axis=1)
    assert sY.min() >= 0.55 and sY.max() <= 1.55, f"Y sum out of range: {sY.min()}..{sY.max()}"
    assert np.sum(np.minimum(Y[:, 0], Y[:, 1]) >= 0.04) >= (10 if N >= 512 else 2), "Transfer set too small"

    return dict(
        regime=regime,
        trial_idx=trial_idx,
        samples=samples,
        q=q,
        stamps=stamps,
        lab=lab,
        forces=forces,
        T_true=T,
        Y_true=Y,
    )
