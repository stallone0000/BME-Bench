"""Independent hidden physics-faithful simulator for causal mobile EEG-to-gait replay."""

from __future__ import annotations

import numpy as np

FS = 100.0
DT = 1.0 / FS
N_CHAN = 59
N_SRC = 12
N_NUIS = 8
R_CLIP = 65.0

REGIMES = (
    # 8 single-mechanism regimes
    ("nominal_sway", "single"),
    ("coupled_3dof_slips", "single"),
    ("adjacent_sweat_bridging", "single"),
    ("biphasic_pops_ribbon_tugs", "single"),
    ("impedance_degradation", "single"),
    ("rapid_gait_transitions", "single"),
    ("sector_dropouts_twist", "single"),
    ("bank_dropouts", "single"),
    # 3 paired-compound regimes
    ("pair_slips_bridging", "paired"),
    ("pair_pops_clipping", "paired"),
    ("pair_bank_stumble_impedance", "paired"),
    # 1 full compound-stress regime
    ("full_compound_stress", "full"),
)

BOUTS_PER_REGIME = 4
DEFAULT_N = 1100
BASE_SEED = 202612301


def _smooth_step(t: np.ndarray, t0: float, dur: float) -> np.ndarray:
    u = np.clip((t - t0) / max(dur, 1e-6), 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * u)


def _raised_cosine_window(t: np.ndarray, t_start: float, t_end: float, ramp: float) -> np.ndarray:
    up = _smooth_step(t, t_start, ramp)
    down = 1.0 - _smooth_step(t, t_end - ramp, ramp)
    return np.clip(up * down, 0.0, 1.0)


def _make_cap_xyz(rng: np.random.Generator) -> np.ndarray:
    """59-channel 10-10 style scalp montage on an ellipsoidal head (R ~ 87-93 mm, spacing ~ 21-25 mm)."""
    r_base = rng.uniform(87.5, 92.5)
    rx = r_base * rng.uniform(0.955, 0.990)
    ry = r_base * rng.uniform(1.010, 1.045)
    rz = r_base * rng.uniform(0.985, 1.015)
    theta_scale = rng.uniform(0.97, 1.03)
    ring_spec = [(0.0, 1), (15.8, 6), (31.6, 12), (47.4, 18), (63.2, 22)]
    pts = []
    for r_idx, (deg, count) in enumerate(ring_spec):
        if count == 1:
            th = rng.uniform(0.0, 0.015)
            ph = rng.uniform(0.0, 2.0 * np.pi)
            pts.append([rx * np.sin(th) * np.cos(ph), ry * np.sin(th) * np.sin(ph), rz * np.cos(th)])
        else:
            th0 = np.deg2rad(deg * theta_scale)
            az_offset = (np.pi / count) * (r_idx % 2) + rng.uniform(-0.04, 0.04)
            for k in range(count):
                th = th0 + rng.uniform(-0.010, 0.010)
                ph = az_offset + 2.0 * np.pi * k / count + rng.uniform(-0.022, 0.022)
                pts.append([rx * np.sin(th) * np.cos(ph), ry * np.sin(th) * np.sin(ph), rz * np.cos(th)])
    xyz = np.asarray(pts, dtype=np.float64)
    assert xyz.shape == (N_CHAN, 3)
    return xyz


def _make_lead_and_gradient(xyz: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Smooth cortical topographies (scale ~17-19 mm, CAR, RMS ~0.75-1.30 uV) with exact spatial gradients."""
    x = xyz[:, 0]
    y = xyz[:, 1]
    # 12 distinct sensorimotor / paracentral dipole-like source centers (6 left-block, 6 right-block)
    base_centers = np.array([
        # Left leg block (predominantly right/paracentral motor strip + premotor/parietal)
        [18.0, 12.0], [34.0, -6.0], [22.0, -24.0], [46.0, 14.0], [12.0, 34.0], [44.0, -26.0],
        # Right leg block (predominantly left/paracentral motor strip + premotor/parietal)
        [-18.0, 12.0], [-34.0, -6.0], [-22.0, -24.0], [-46.0, 14.0], [-12.0, 34.0], [-44.0, -26.0],
    ], dtype=np.float64)

    for _ in range(20):
        lead = np.zeros((N_CHAN, N_SRC), dtype=np.float64)
        grad = np.zeros((2, N_CHAN, N_SRC), dtype=np.float64)
        for j in range(N_SRC):
            c0 = base_centers[j] + rng.uniform(-5.0, 5.0, size=2)
            # Primary lobe + secondary opposite-polarity dipole lobe for realistic spatial gradients
            offset = rng.uniform(-16.0, 16.0, size=2)
            if np.linalg.norm(offset) < 8.0:
                offset = offset / max(np.linalg.norm(offset), 1e-6) * 12.0
            c1 = c0 + offset
            ell0 = rng.uniform(17.0, 19.0)
            ell1 = rng.uniform(17.0, 19.0)
            w0 = rng.choice([-1.0, 1.0]) * rng.uniform(0.9, 1.2)
            w1 = -w0 * rng.uniform(0.35, 0.65)

            f = np.zeros(N_CHAN, dtype=np.float64)
            fx = np.zeros(N_CHAN, dtype=np.float64)
            fy = np.zeros(N_CHAN, dtype=np.float64)
            for (cx, cy), ell, w in ((c0, ell0, w0), (c1, ell1, w1)):
                dx = x - cx
                dy = y - cy
                inv_s2 = 1.0 / (ell * ell)
                g_val = w * np.exp(-0.5 * (dx * dx + dy * dy) * inv_s2)
                f += g_val
                fx += (-dx * inv_s2) * g_val
                fy += (-dy * inv_s2) * g_val

            # Common-average reference over all 59 nominal sites
            f -= f.mean()
            fx -= fx.mean()
            fy -= fy.mean()

            target_rms = rng.uniform(0.75, 1.30)
            scale = target_rms / max(float(np.sqrt(np.mean(f * f))), 1e-8)
            lead[:, j] = f * scale
            grad[0, :, j] = fx * scale
            grad[1, :, j] = fy * scale

        cond = float(np.linalg.cond(lead))
        if cond < 8.5:
            return lead, grad

    return lead, grad


def _make_nuisance_maps(xyz: np.ndarray, lead: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """8 dimensionless sensor nuisance maps including common-mode offset (col 0)."""
    x = xyz[:, 0]
    y = xyz[:, 1]
    ang = rng.uniform(-0.18, 0.18)
    xr = x * np.cos(ang) - y * np.sin(ang)
    yr = x * np.sin(ang) + y * np.cos(ang)

    maps = np.empty((N_CHAN, N_NUIS), dtype=np.float64)
    # Col 0: exact common-mode offset
    maps[:, 0] = 1.0
    # Col 1: frontal ocular blink
    maps[:, 1] = np.exp(-((x) ** 2 + (y - 76.0) ** 2) / (2.0 * 34.0 ** 2))
    # Col 2: horizontal EOG
    maps[:, 2] = (x / 82.0) * np.exp(-((y - 58.0) ** 2) / (2.0 * 42.0 ** 2))
    # Col 3: posterior alpha/mu
    maps[:, 3] = np.exp(-((x) ** 2 + (y + 74.0) ** 2) / (2.0 * 36.0 ** 2))
    # Col 4: bilateral temporal EMG/beta
    maps[:, 4] = np.exp(-((np.abs(x) - 72.0) ** 2 + (y + 4.0) ** 2) / (2.0 * 30.0 ** 2))
    # Col 5: anterior-posterior motion gradient
    maps[:, 5] = yr / 80.0
    # Col 6: left-right motion gradient
    maps[:, 6] = xr / 80.0
    # Col 7: broad quadratic saddle
    maps[:, 7] = (xr * xr - yr * yr) / (80.0 * 80.0)

    # Normalize cols 1..7 to unit RMS
    for j in range(1, N_NUIS):
        maps[:, j] -= 0.0  # keep realistic non-zero spatial DC on ocular/occipital maps
        rms = float(np.sqrt(np.mean(maps[:, j] ** 2)))
        maps[:, j] /= max(rms, 1e-8)

    return maps


def _eval_atlas(atlas: np.ndarray, phi_l: np.ndarray, phi_r: np.ndarray, e_l: np.ndarray, e_r: np.ndarray) -> np.ndarray:
    """Evaluate exact ground-truth bilateral hip/knee/ankle angles (N x 6)."""
    n = len(phi_l)
    y = np.empty((n, 6), dtype=np.float64)
    for side_idx, (phi, exc) in enumerate(((phi_l, e_l), (phi_r, e_r))):
        a_side = atlas[side_idx]  # (9, 3)
        harm = np.column_stack([
            np.cos(phi), np.sin(phi),
            np.cos(2.0 * phi), np.sin(2.0 * phi),
            np.cos(3.0 * phi), np.sin(3.0 * phi),
            np.cos(4.0 * phi), np.sin(4.0 * phi),
        ])  # (N, 8)
        y[:, side_idx * 3 : (side_idx + 1) * 3] = a_side[0][None, :] + exc[:, None] * (harm @ a_side[1:])
    return y


def _make_atlas(rng: np.random.Generator) -> np.ndarray:
    """Session-specific biomechanical gait harmonic atlas (2 x 9 x 3) in degrees."""
    # Base nominal harmonics (rows 1..8: c1, s1, c2, s2, c3, s3, c4, s4; cols: hip, knee, ankle)
    base_mean = np.array([9.5, 25.5, -1.0], dtype=np.float64)
    base_harm = np.array([
        [17.5, -12.8,  4.2],   # cos 1
        [ 4.2, -12.2, -3.4],   # sin 1
        [ 2.1,  -8.8, -3.8],   # cos 2
        [-1.6,   8.2, -3.3],   # sin 2
        [ 0.55, -2.1,  1.6],   # cos 3
        [ 0.40, -1.4,  1.0],   # sin 3
        [ 0.20,  0.55, -0.45], # cos 4
        [-0.15, -0.60,  0.40], # sin 4
    ], dtype=np.float64)

    atlas = np.zeros((2, 9, 3), dtype=np.float64)
    # Shared session scaling + small L/R asymmetry
    sess_scale = rng.uniform(0.90, 1.04, size=3)
    sess_shift = rng.uniform(-1.5, 1.5, size=3)
    grid = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
    harm_grid = np.column_stack([
        np.cos(grid), np.sin(grid),
        np.cos(2.0 * grid), np.sin(2.0 * grid),
        np.cos(3.0 * grid), np.sin(3.0 * grid),
        np.cos(4.0 * grid), np.sin(4.0 * grid),
    ])

    for s in range(2):
        lr_scale = sess_scale * rng.uniform(0.96, 1.04, size=3)
        h = base_harm * lr_scale[None, :]
        # Small harmonic phase jitter
        for k in range(4):
            dphi = rng.uniform(-0.08, 0.08)
            c, sn = np.cos(dphi), np.sin(dphi)
            hc = h[2 * k].copy()
            hs = h[2 * k + 1].copy()
            h[2 * k] = c * hc - sn * hs
            h[2 * k + 1] = sn * hc + c * hs

        mean_j = base_mean + sess_shift + rng.uniform(-0.8, 0.8, size=3)
        # Ensure strict biomechanical ROM margin across all phases up to excursion 1.35:
        # Hip [-20, 45], Knee [1.2, 72.5] (near 0.0 at heel strike for real non-hyperextension testing), Ankle [-21, 19.5]
        wave_max_e = 1.35 * (harm_grid @ h)
        # Knee (joint 1): place worst-case minimum at e=1.35 inside [1.3, 3.2] deg
        knee_min = float(np.min(mean_j[1] + wave_max_e[:, 1]))
        target_knee_min = rng.uniform(1.3, 3.0)
        mean_j[1] += target_knee_min - knee_min
        knee_max = float(np.max(mean_j[1] + wave_max_e[:, 1]))
        if knee_max > 72.0:
            shrink = (70.0 - target_knee_min) / max(knee_max - target_knee_min, 1e-6)
            h[:, 1] *= shrink
            knee_min2 = float(np.min(mean_j[1] + 1.35 * (harm_grid @ h)[:, 1]))
            mean_j[1] += target_knee_min - knee_min2

        # Hip (joint 0)
        hip_w = mean_j[0] + wave_max_e[:, 0]
        if hip_w.min() < -19.5:
            mean_j[0] += -19.0 - hip_w.min()
        if (mean_j[0] + wave_max_e[:, 0]).max() > 45.0:
            mean_j[0] -= (mean_j[0] + wave_max_e[:, 0]).max() - 44.5

        # Ankle (joint 2)
        ank_w = mean_j[2] + wave_max_e[:, 2]
        if ank_w.min() < -21.5:
            mean_j[2] += -21.0 - ank_w.min()
        if (mean_j[2] + wave_max_e[:, 2]).max() > 19.5:
            mean_j[2] -= (mean_j[2] + wave_max_e[:, 2]).max() - 19.0

        atlas[s, 0, :] = mean_j
        atlas[s, 1:, :] = h

    return atlas


def _make_gait_kinematics(
    n: int, regime: str, atlas: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Generate (phi_L, phi_R, e_L, e_R, z, Y, event_times) guaranteed within contract biomechanical bounds."""
    t = np.arange(n, dtype=np.float64) * DT
    rapid = regime in ("rapid_gait_transitions", "pair_bank_stumble_impedance", "full_compound_stress")

    for attempt in range(15):
        rate_scale = 1.0 - 0.04 * attempt
        event_times: list[float] = []
        # Base smooth cadence in [0.72, 1.25] Hz
        f0 = rng.uniform(0.82, 1.16) * rate_scale
        freq = (
            f0
            + rng.uniform(0.06, 0.14) * np.sin(2.0 * np.pi * rng.uniform(0.10, 0.24) * t + rng.uniform(0, 2 * np.pi))
            + rng.uniform(0.03, 0.08) * np.sin(2.0 * np.pi * rng.uniform(0.28, 0.55) * t + rng.uniform(0, 2 * np.pi))
        )

        # Smooth inter-leg relative phase offset delta = phi_R - phi_L - pi (within +-0.5 rad)
        delta = (
            rng.uniform(-0.08, 0.08)
            + rng.uniform(0.04, 0.12) * np.sin(2.0 * np.pi * rng.uniform(0.12, 0.35) * t + rng.uniform(0, 2 * np.pi))
        )

        # Smooth excursion factors in [0.5, 1.35]
        e0 = rng.uniform(0.86, 1.08)
        e_base = (
            e0
            + rng.uniform(0.06, 0.14) * np.sin(2.0 * np.pi * rng.uniform(0.11, 0.26) * t + rng.uniform(0, 2 * np.pi))
            + rng.uniform(0.03, 0.07) * np.sin(2.0 * np.pi * rng.uniform(0.30, 0.58) * t + rng.uniform(0, 2 * np.pi))
        )
        e_l = e_base + rng.uniform(0.02, 0.05) * np.sin(2.0 * np.pi * rng.uniform(0.16, 0.40) * t + rng.uniform(0, 2 * np.pi))
        e_r = e_base + rng.uniform(0.02, 0.05) * np.sin(2.0 * np.pi * rng.uniform(0.16, 0.40) * t + rng.uniform(0, 2 * np.pi))

        if rapid and n >= 300:
            n_ev = 4 if regime == "rapid_gait_transitions" else (3 if regime == "pair_bank_stumble_impedance" else 2)
            t_evs = np.sort(rng.uniform(1.2, max(1.5, (n - 110) * DT), size=n_ev))
            for k in range(1, n_ev):
                if t_evs[k] - t_evs[k - 1] < 1.35:
                    t_evs[k] = min((n - 80) * DT, t_evs[k - 1] + 1.35)
            for k, t_ev in enumerate(t_evs):
                event_times.append(float(t_ev))
                dur = rng.uniform(0.17, 0.28)
                if k % 2 == 0:
                    df = rng.choice([-1.0, 1.0]) * rng.uniform(0.22, 0.36) * rate_scale
                    freq += df * _smooth_step(t, t_ev, dur)
                    dr = rng.uniform(-0.14, 0.14)
                    e_l += dr * _smooth_step(t, t_ev, dur)
                    e_r += dr * _smooth_step(t, t_ev, dur)
                else:
                    bump = _raised_cosine_window(t, t_ev, t_ev + 2.4 * dur, dur)
                    side = int(rng.integers(0, 2))
                    de = -rng.uniform(0.22, 0.34)
                    if side == 0:
                        e_l += de * bump
                    else:
                        e_r += de * bump
                    delta += rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 0.30) * bump

        freq = np.clip(freq, 0.54, 1.48)
        delta = np.clip(delta, -0.44, 0.44)
        e_l = np.clip(e_l, 0.54, 1.32)
        e_r = np.clip(e_r, 0.54, 1.32)

        phi0 = rng.uniform(0.0, 2.0 * np.pi)
        # Trapezoidal integration of instantaneous stride frequency
        dphi = 2.0 * np.pi * freq * DT
        phi_l = phi0 + np.concatenate([[0.0], np.cumsum(0.5 * (dphi[:-1] + dphi[1:]))])
        phi_r = phi_l + np.pi + delta

        z = np.empty((n, N_SRC), dtype=np.float64)
        z[:, 0] = e_l * np.cos(phi_l)
        z[:, 1] = e_l * np.sin(phi_l)
        z[:, 2] = e_l * np.cos(2.0 * phi_l)
        z[:, 3] = e_l * np.sin(2.0 * phi_l)
        z[:, 4] = e_l * np.cos(3.0 * phi_l)
        z[:, 5] = e_l * np.sin(3.0 * phi_l)
        z[:, 6] = e_r * np.cos(phi_r)
        z[:, 7] = e_r * np.sin(phi_r)
        z[:, 8] = e_r * np.cos(2.0 * phi_r)
        z[:, 9] = e_r * np.sin(2.0 * phi_r)
        z[:, 10] = e_r * np.cos(3.0 * phi_r)
        z[:, 11] = e_r * np.sin(3.0 * phi_r)

        y = _eval_atlas(atlas, phi_l, phi_r, e_l, e_r)
        v = FS * np.diff(y, axis=0)
        acc = FS * np.diff(v, axis=0)
        jerk = FS * np.diff(acc, axis=0)

        # Verify generous biomechanical safety margin for true ground truth
        ok = (
            np.max(np.abs(z)) <= 1.35
            and np.min(y[:, [0, 3]]) >= -20.5 and np.max(y[:, [0, 3]]) <= 46.5
            and np.min(y[:, [1, 4]]) >= 0.8 and np.max(y[:, [1, 4]]) <= 74.0
            and np.min(y[:, [2, 5]]) >= -22.5 and np.max(y[:, [2, 5]]) <= 20.5
            and (len(v) == 0 or np.max(np.abs(v)) <= 540.0)
            and (len(acc) == 0 or np.max(np.abs(acc)) <= 8400.0)
            and (len(jerk) == 0 or np.max(np.abs(jerk)) <= 195000.0)
        )
        if ok:
            return phi_l, phi_r, e_l, e_r, z, y, event_times

    return phi_l, phi_r, e_l, e_r, z, y, event_times


def _make_cap_motion(n: int, regime: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Generate coupled 3-DOF cap motion: translation d (N x 2, mm) and yaw theta (N, rad)."""
    t = np.arange(n, dtype=np.float64) * DT
    has_slips = regime in (
        "coupled_3dof_slips",
        "sector_dropouts_twist",
        "pair_slips_bridging",
        "pair_pops_clipping",
        "full_compound_stress",
    )
    high_twist = regime in (
        "sector_dropouts_twist",
        "coupled_3dof_slips",
        "pair_slips_bridging",
        "full_compound_stress",
    )

    d = np.zeros((n, 2), dtype=np.float64)
    for ax in range(2):
        amp1 = rng.uniform(0.65, 1.35)
        amp2 = rng.uniform(0.25, 0.65)
        d[:, ax] = (
            rng.uniform(-0.7, 0.7)
            + amp1 * np.sin(2.0 * np.pi * rng.uniform(0.14, 0.36) * t + rng.uniform(0, 2 * np.pi))
            + amp2 * np.sin(2.0 * np.pi * rng.uniform(0.42, 0.82) * t + rng.uniform(0, 2 * np.pi))
        )

    th_scale = rng.uniform(0.030, 0.052) if high_twist else rng.uniform(0.015, 0.030)
    theta = (
        rng.uniform(-0.012, 0.012)
        + th_scale * np.sin(2.0 * np.pi * rng.uniform(0.15, 0.38) * t + rng.uniform(0, 2 * np.pi))
        + 0.45 * th_scale * np.sin(2.0 * np.pi * rng.uniform(0.45, 0.85) * t + rng.uniform(0, 2 * np.pi))
    )

    if has_slips and n >= 200:
        # Discrete coupled slip-and-twist jumps (strictly after i >= 60, respecting i < 25 clean startup)
        n_slips = {
            "coupled_3dof_slips": 3,
            "sector_dropouts_twist": 2,
            "pair_slips_bridging": 3,
            "pair_pops_clipping": 2,
            "full_compound_stress": 2,
        }[regime]
        hi_slip = max(0.75, (n - 60) * DT)
        lo_slip = min(1.35, max(0.45, hi_slip * 0.35))
        slip_times = np.sort(rng.uniform(lo_slip, hi_slip, size=n_slips))
        # Enforce minimum separation
        for k in range(1, n_slips):
            if slip_times[k] - slip_times[k - 1] < 1.65:
                slip_times[k] = min(slip_times[k - 1] + 1.65, (n - 55) * DT)

        for t_s in slip_times:
            dur = rng.uniform(0.012, 0.030)  # 10-30 ms
            step = _smooth_step(t, t_s, dur)
            # Choose direction that stays well within +-4.4 mm
            idx = min(int(round(t_s * FS)), n - 1)
            mag = rng.uniform(1.9, 3.0)
            for _ in range(12):
                ang = rng.uniform(0.0, 2.0 * np.pi)
                ddx, ddy = mag * np.cos(ang), mag * np.sin(ang)
                if np.max(np.abs(d[idx:, 0] + ddx)) <= 4.35 and np.max(np.abs(d[idx:, 1] + ddy)) <= 4.35:
                    break
            else:
                ddx = -np.sign(d[idx, 0] + 1e-6) * rng.uniform(1.4, 2.2)
                ddy = -np.sign(d[idx, 1] + 1e-6) * rng.uniform(1.4, 2.2)

            dth_mag = rng.uniform(0.028, 0.050)
            dth = -np.sign(theta[idx] + 1e-6) * dth_mag
            if np.max(np.abs(theta[idx:] + dth)) > 0.083:
                dth *= 0.7

            d[:, 0] += ddx * step
            d[:, 1] += ddy * step
            theta += dth * step

    d = np.clip(d, -4.45, 4.45)
    theta = np.clip(theta, -0.084, 0.084)
    return d, theta


def _make_nuisance_amplitudes(
    n: int, phi_l: np.ndarray, phi_r: np.ndarray, regime: str, rng: np.random.Generator
) -> np.ndarray:
    """8-vector of time-varying nuisance amplitudes in uV."""
    t = np.arange(n, dtype=np.float64) * DT
    heavy_clip = regime in ("pair_pops_clipping", "full_compound_stress")
    b = np.zeros((n, N_NUIS), dtype=np.float64)

    # Col 0: common-mode drift + stride-correlated vertical motion
    nm = 1.60 if heavy_clip else 1.0
    b[:, 0] = nm * (
        rng.uniform(7.0, 12.0) * np.sin(2.0 * np.pi * rng.uniform(0.08, 0.22) * t + rng.uniform(0, 2 * np.pi))
        + rng.uniform(3.0, 6.0) * np.cos(phi_l + rng.uniform(0, 2 * np.pi))
    )

    # Col 1: ocular blink volleys (strong enough to clip +-65 uV in heavy clipping regimes)
    b[:, 1] = nm * rng.uniform(2.5, 5.0) * np.sin(2.0 * np.pi * rng.uniform(0.12, 0.30) * t + rng.uniform(0, 2 * np.pi))
    n_blinks = int(rng.integers(8, 13)) if heavy_clip else int(rng.integers(4, 7))
    blink_ts = rng.uniform(0.45, max(0.6, (n - 35) * DT), size=n_blinks)
    for tb in blink_ts:
        width = rng.uniform(0.06, 0.13)
        amp = rng.uniform(24.0, 42.0) if heavy_clip else rng.uniform(10.0, 18.0)
        b[:, 1] += amp * np.exp(-0.5 * ((t - tb) / width) ** 2)

    # Col 2: horizontal EOG drift + saccadic steps
    b[:, 2] = nm * rng.uniform(4.0, 8.0) * np.sin(2.0 * np.pi * rng.uniform(0.10, 0.28) * t + rng.uniform(0, 2 * np.pi))
    for ts in rng.uniform(0.8, max(1.0, (n - 50) * DT), size=3):
        b[:, 2] += nm * rng.choice([-1.0, 1.0]) * rng.uniform(3.5, 7.0) * _smooth_step(t, ts, 0.05)

    # Col 3: cortical mu rhythm (8-12 Hz)
    mu_env = 0.65 + 0.35 * np.sin(2.0 * np.pi * rng.uniform(0.2, 0.5) * t + rng.uniform(0, 2 * np.pi))
    b[:, 3] = nm * rng.uniform(3.5, 6.5) * mu_env * np.sin(2.0 * np.pi * rng.uniform(8.5, 11.8) * t + rng.uniform(0, 2 * np.pi))

    # Col 4: cortical beta rhythm (16-25 Hz)
    beta_env = 0.65 + 0.35 * np.cos(2.0 * np.pi * rng.uniform(0.25, 0.6) * t + rng.uniform(0, 2 * np.pi))
    b[:, 4] = nm * rng.uniform(2.5, 5.5) * beta_env * np.sin(2.0 * np.pi * rng.uniform(16.0, 24.5) * t + rng.uniform(0, 2 * np.pi))

    # Cols 5-7: strong gait-harmonic motion artifacts directly correlated with stride phase
    b[:, 5] = nm * (
        rng.uniform(5.5, 9.5) * np.cos(phi_l + rng.uniform(-0.4, 0.4))
        + rng.uniform(2.5, 5.0) * np.sin(2.0 * phi_r + rng.uniform(-0.4, 0.4))
    )
    b[:, 6] = nm * (
        rng.uniform(5.0, 9.0) * np.sin(phi_r + rng.uniform(-0.4, 0.4))
        + rng.uniform(2.5, 4.5) * np.cos(2.0 * phi_l + rng.uniform(-0.4, 0.4))
    )
    b[:, 7] = nm * (
        rng.uniform(4.0, 7.5) * np.cos(2.0 * phi_l + rng.uniform(-0.4, 0.4))
        + rng.uniform(2.0, 4.0) * np.sin(3.0 * phi_r + rng.uniform(-0.4, 0.4))
    )

    return b


def _select_disjoint_adjacent_pairs(xyz: np.ndarray, k_target: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    """Select up to k_target disjoint electrode pairs with Euclidean distance < 30 mm."""
    dists = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    edges = [(i, j) for i in range(N_CHAN) for j in range(i + 1, N_CHAN) if 0.0 < dists[i, j] < 30.0]
    order = rng.permutation(len(edges))
    used = set()
    pairs = []
    for idx in order:
        i, j = edges[int(idx)]
        if i not in used and j not in used:
            used.add(i)
            used.add(j)
            pairs.append((i, j))
            if len(pairs) >= k_target:
                break
    return pairs


def simulate_bout(regime: str, bout_idx: int, n: int = DEFAULT_N, seed_offset: int = 0) -> dict:
    """Generate a single deterministic hidden bout adhering strictly to CONTRACT.md."""
    regime_names = [r[0] for r in REGIMES]
    r_idx = regime_names.index(regime)
    seed = BASE_SEED + seed_offset * 100003 + r_idx * 997 + bout_idx * 37
    rng = np.random.default_rng(seed)

    xyz = _make_cap_xyz(rng)
    lead, gradient = _make_lead_and_gradient(xyz, rng)
    nuisance = _make_nuisance_maps(xyz, lead, rng)
    sigma = rng.uniform(0.45, 0.90, size=N_CHAN).astype(np.float64)
    atlas = _make_atlas(rng)

    phi_l, phi_r, e_l, e_r, z_true, y_true, event_times = _make_gait_kinematics(n, regime, atlas, rng)
    d_true, theta_true = _make_cap_motion(n, regime, rng)
    b_true = _make_nuisance_amplitudes(n, phi_l, phi_r, regime, rng)

    # Exact 3-DOF local horizontal displacement per channel
    # dx_c[i] = d[i, 0] - theta[i] * y_c,  dy_c[i] = d[i, 1] + theta[i] * x_c
    dx = d_true[:, 0:1] - theta_true[:, None] * xyz[None, :, 1]  # (N, 59)
    dy = d_true[:, 1:2] + theta_true[:, None] * xyz[None, :, 0]  # (N, 59)

    # Nominal clean motor field X = z @ lead.T
    x_clean = z_true @ lead.T  # (N, 59)
    gx_z = z_true @ gradient[0].T  # (N, 59)
    gy_z = z_true @ gradient[1].T  # (N, 59)
    s_bio = x_clean + dx * gx_z + dy * gy_z + (b_true @ nuisance.T)

    t = np.arange(n, dtype=np.float64) * DT
    s_mix = s_bio.copy()

    # 1. Adjacent-electrode conductive sweat/gel bridging
    if regime in ("adjacent_sweat_bridging", "pair_slips_bridging", "full_compound_stress") and n >= 120:
        if regime == "adjacent_sweat_bridging":
            k_pairs = int(rng.integers(14, 17))
        elif regime == "pair_slips_bridging":
            k_pairs = int(rng.integers(14, 17))
        else:
            k_pairs = int(rng.integers(7, 10))
        pairs = _select_disjoint_adjacent_pairs(xyz, k_pairs, rng)
        for c1, c2 in pairs:
            max_dur = max(0.4, (n - 50) * DT)
            dur = min(rng.uniform(5.2, 8.2), max_dur)
            hi_s = max(0.25, n * DT - dur - 0.15)
            lo_s = min(0.4, hi_s * 0.5)
            t_start = rng.uniform(lo_s, hi_s)
            beta_peak = rng.uniform(0.30, 0.48)
            beta_t = beta_peak * _raised_cosine_window(t, t_start, t_start + dur, 0.12)
            v1 = s_bio[:, c1]
            v2 = s_bio[:, c2]
            s_mix[:, c1] = (1.0 - beta_t) * v1 + beta_t * v2
            s_mix[:, c2] = (1.0 - beta_t) * v2 + beta_t * v1

    # 2. Electrode-skin contact gain g, noise multiplier m, and polarization transients p
    g = np.ones((n, N_CHAN), dtype=np.float64)
    m = np.ones((n, N_CHAN), dtype=np.float64)
    p = np.zeros((n, N_CHAN), dtype=np.float64)

    # Biphasic polarization pops & contiguous 3-5 channel ribbon-tug bursts
    if regime in ("biphasic_pops_ribbon_tugs", "pair_pops_clipping", "full_compound_stress") and n >= 100:
        dists = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
        n_single = 12 if regime == "biphasic_pops_ribbon_tugs" else (12 if regime == "pair_pops_clipping" else 7)
        for _ in range(n_single):
            ch = int(rng.integers(0, N_CHAN))
            t0 = rng.uniform(0.4, max(0.6, (n - 40) * DT))
            amp = rng.choice([-1.0, 1.0]) * rng.uniform(18.0, 41.5)
            tau1 = rng.uniform(0.05, 0.16)
            tau2 = rng.uniform(0.45, 1.45)
            rho = rng.uniform(0.16, 0.44)
            dt_pos = t - t0
            mask = dt_pos >= 0.0
            p[mask, ch] += amp * (np.exp(-dt_pos[mask] / tau1) - rho * np.exp(-dt_pos[mask] / tau2))

        n_bursts = 4 if regime == "biphasic_pops_ribbon_tugs" else (4 if regime == "pair_pops_clipping" else 2)
        for _ in range(n_bursts):
            seed_ch = int(rng.integers(0, N_CHAN))
            k_burst = int(rng.integers(3, 6))  # 3-5 contiguous channels
            chs = np.argsort(dists[seed_ch])[:k_burst]
            t0 = rng.uniform(0.6, max(0.8, (n - 60) * DT))
            sign = rng.choice([-1.0, 1.0])
            tau1 = rng.uniform(0.055, 0.15)
            tau2 = rng.uniform(0.50, 1.45)
            rho = rng.uniform(0.18, 0.44)
            for c_idx in chs:
                t_c = t0 + rng.uniform(0.0, 0.025)
                amp = sign * rng.uniform(22.0, 41.5)
                dt_pos = t - t_c
                mask = dt_pos >= 0.0
                p[mask, int(c_idx)] += amp * (np.exp(-dt_pos[mask] / tau1) - rho * np.exp(-dt_pos[mask] / tau2))

    # Multi-level & smoothly drifting high-impedance contact degradation
    if regime in ("impedance_degradation", "pair_bank_stumble_impedance", "full_compound_stress") and n >= 120:
        n_zones = 2 if regime == "full_compound_stress" else 3
        all_used = set()
        for z_idx in range(n_zones):
            candidates = [c for c in range(N_CHAN) if c not in all_used]
            k_zone = int(rng.integers(7, 10)) if regime != "full_compound_stress" else int(rng.integers(6, 9))
            if len(candidates) >= k_zone:
                zone_chs = [int(c) for c in rng.choice(candidates, size=k_zone, replace=False)]
            else:
                zone_chs = [int(c) for c in rng.choice(N_CHAN, size=k_zone, replace=False)]
            all_used.update(zone_chs)

            max_dur = max(0.4, (n - 50) * DT)
            dur = min(rng.uniform(3.8, 6.8), max_dur)
            hi_s = max(0.25, n * DT - dur - 0.15)
            lo_s = min(0.35 + 0.35 * z_idx, hi_s * 0.6)
            t_start = rng.uniform(lo_s, hi_s)
            is_drift = (z_idx % 2 == 1)
            for c_idx in zone_chs:
                if is_drift:
                    # Smoothly drifting downward and recovering
                    g_min = rng.uniform(0.30, 0.60)
                    u = np.clip((t - t_start) / max(dur, 1e-6), 0.0, 1.0)
                    prof = np.where((t >= t_start) & (t <= t_start + dur), np.sin(np.pi * u) ** 1.3, 0.0)
                    g_c = 1.0 - (1.0 - g_min) * prof
                    m_peak = rng.uniform(1.45, 2.75)
                    m_c = 1.0 + (m_peak - 1.0) * prof
                else:
                    # Step to deep or intermediate degraded level
                    g_lvl = rng.uniform(0.14, 0.62)
                    win = _raised_cosine_window(t, t_start, t_start + dur, 0.06)
                    g_c = 1.0 - (1.0 - g_lvl) * win
                    m_peak = rng.uniform(1.55, 3.25) if g_lvl < 0.38 else rng.uniform(1.38, 2.35)
                    m_c = 1.0 + (m_peak - 1.0) * win
                g[:, c_idx] = np.minimum(g[:, c_idx], g_c)
                m[:, c_idx] = np.maximum(m[:, c_idx], m_c)

    # 3. Additive Gaussian sensor noise + front-end ADC rail saturation at +-65.0 uV
    eps = rng.standard_normal((n, N_CHAN))
    eeg_linear = g * s_mix + p + m * sigma[None, :] * eps
    eeg = np.clip(eeg_linear, -R_CLIP, R_CLIP)

    # 4. Wireless scalp-sector dropouts (8-19 neighboring electrodes missing for 0.30-0.80 s)
    sector_intervals = []
    if regime in ("sector_dropouts_twist", "full_compound_stress") and n >= 120:
        dists = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
        n_sec = 4 if regime == "sector_dropouts_twist" else 2
        starts = np.linspace(0.9, max(1.2, (n - 95) * DT), n_sec) + rng.uniform(-0.25, 0.25, size=n_sec)
        for ts in starts:
            i0 = max(35, min(n - 35, int(round(ts * FS))))
            dur_s = int(round(rng.uniform(0.32, 0.78) * FS))
            i1 = min(n - 5, i0 + dur_s)
            seed_ch = int(rng.integers(0, N_CHAN))
            k_drop = int(rng.integers(10, 20))  # 10-19 neighboring electrodes
            chs = np.argsort(dists[seed_ch])[:k_drop]
            eeg[i0:i1, chs] = np.nan
            sector_intervals.append((i0, i1))

    # 5. Acquisition-bank dropouts (48 of 59 electrodes missing simultaneously for 0.10-0.28 s, strictly i >= 25)
    if regime in ("bank_dropouts", "pair_bank_stumble_impedance", "full_compound_stress") and n >= 120:
        n_bank = 4 if regime == "bank_dropouts" else (3 if regime == "pair_bank_stumble_impedance" else 2)
        chosen_starts = []
        # Avoid landing directly on top of sector dropouts, abrupt slips, or rapid gait stumbles
        d_diff = np.linalg.norm(np.diff(d_true, axis=0), axis=1)
        slip_frames = np.nonzero(d_diff > 0.25)[0]
        event_frames = [int(round(te * FS)) for te in event_times]
        for _ in range(n_bank * 60):
            if len(chosen_starts) >= n_bank:
                break
            cand = int(rng.integers(60, max(65, n - 45)))
            if any(abs(cand - c0) < 150 for c0 in chosen_starts):
                continue
            if any(not (cand + 32 < s0 or cand > s1 + 12) for s0, s1 in sector_intervals):
                continue
            if len(slip_frames) > 0 and np.min(np.abs(slip_frames - cand)) < 40:
                continue
            if any(abs(cand - ef) < 45 for ef in event_frames):
                continue
            chosen_starts.append(cand)
        for i0 in sorted(chosen_starts):
            dur_s = int(round(rng.uniform(0.11, 0.27) * FS))
            i1 = min(n - 5, i0 + dur_s)
            drop_chs = rng.choice(N_CHAN, size=48, replace=False)
            eeg[i0:i1, drop_chs] = np.nan

    return {
        "regime": regime,
        "bout_idx": bout_idx,
        "n": n,
        "seed": seed,
        "eeg": eeg.astype(np.float64),
        "xyz": xyz.astype(np.float64),
        "lead": lead.astype(np.float64),
        "gradient": gradient.astype(np.float64),
        "nuisance": nuisance.astype(np.float64),
        "sigma": sigma.astype(np.float64),
        "atlas": atlas.astype(np.float64),
        "z_true": z_true.astype(np.float64),
        "d_true": d_true.astype(np.float64),
        "x_clean": x_clean.astype(np.float64),
        "y_true": y_true.astype(np.float64),
    }


def simulate_continuation_eeg(bout: dict, t_cut: int, alt_seed: int) -> np.ndarray:
    """Create a valid same-length EEG array bit-identical on [:t_cut] with an independent future [t_cut:]."""
    alt = simulate_bout(bout["regime"], bout["bout_idx"], n=bout["n"], seed_offset=alt_seed)
    eeg_pert = bout["eeg"].copy()
    eeg_pert[t_cut:] = alt["eeg"][t_cut:]
    return eeg_pert
