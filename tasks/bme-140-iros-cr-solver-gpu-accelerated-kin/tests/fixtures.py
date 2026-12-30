"""Deterministic hidden workloads (6 adversarial families x 3 scans = 18).
Each scan is constructed around a feasible witness command history strictly
within CONTRACT.md bounds; references and moving exclusions derive from it."""
import numpy as np
from scipy.spatial.transform import Rotation
from physics import response, poses, norm, swept, DISK

N = 33
FAMILIES = [
    'straight_departure',
    'lag_boundary',
    'gain_shear',
    'moving_aperture',
    'self_proximity',
    'crossing_sweep',
]
PER = 3
COUNT = len(FAMILIES) * PER
t = np.arange(N, dtype=float)
tau = t / (N - 1)
a = t * np.pi / 16.0


def unit(x):
    return np.stack((np.cos(x), np.sin(x)), -1)


def s_window(p=1.5):
    """Smooth window vanishing at tau=0 and tau=1, peak 1 at tau=0.5."""
    return np.sin(np.pi * tau) ** p


def c2_bump(center, width):
    """Smooth localized pulse vanishing at endpoints."""
    b = np.exp(-0.5 * ((tau - center) / width) ** 2)
    b -= b[0] + (b[-1] - b[0]) * tau
    b *= np.sin(np.pi * tau)
    m = np.max(np.abs(b))
    return b / m if m > 1e-12 else b


def smooth_1d(y, sigma=1.6):
    """Smooth a 1-D array along time preserving endpoints via reflection."""
    r = 4
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(y, r, mode='edge')
    return np.convolve(pad, k, mode='valid')


def witness(rng, h, v, scale=1.0):
    ph = rng.uniform(-np.pi, np.pi, 4)
    amp = rng.uniform(0.88, 1.04, 4)
    sgn = 1.0 if (v % 2 == 0) else -1.0

    # Zero-net-sum spatial excursion basis: huge mid-shaft lateral swing with
    # modest distal cumulative tendon speed/accel/jerk.
    null_w = np.array([1.0, -1.6, 0.9, -0.3])

    if h == 0:
        # Straight departure: exact zero bend on proximal sections at start
        # (and at goal on v==2). Coordinated opposing S-arch swings the mid-shaft
        # far away from the linear endpoint ramp.
        w = s_window(1.55)
        w2 = c2_bump(0.50 + 0.08 * (v - 1), 0.18)
        dir0 = unit(ph[0] + sgn * 0.22 * np.sin(a / 2))
        dir1 = unit(ph[0] + np.pi / 2 + sgn * 0.18 * np.cos(a / 2))
        u = (0.68 * scale * w[:, None] * null_w[None, :])[..., None] * dir0[:, None, :]
        u += (0.24 * w2[:, None] * np.array([0.5, -0.95, 0.85, -0.4])[None, :])[..., None] * dir1[:, None, :]
        if v < 2:
            ramp_s = (tau ** 2 * (3 - 2 * tau))[:, None]
            u += (ramp_s * np.array([0.26, -0.34, 0.28, 0.22]) * amp)[..., None] * unit(ph[1] + 0.2 * np.arange(4))[None]
            u[:, 3] += (1.0 - tau)[:, None] * 0.28 * unit(ph[2])
            u[0, :2] = 0.0
        else:
            u[:, 3] += 0.26 * unit(ph[2] + 0.25 * np.sin(a / 2))
            u[0, :3] = 0.0
            u[-1, :3] = 0.0
        return u

    if h == 1:
        # Lag boundary: lag spans 0.0 to 0.5 across scenarios. Brisk opposing
        # wave + reversal pulse exercises L4 pose vs L2 motor trade-off.
        base = (np.array([0.46, -0.58, 0.52, -0.38]) * amp)[:, None] * unit(ph[0] + sgn * 0.2 * np.arange(4))
        w1 = np.sin(a + ph[1])
        w2 = c2_bump(0.36 + 0.10 * v, 0.16) - 0.70 * c2_bump(0.64 + 0.06 * (v - 1), 0.16)
        u = base[None] + (0.28 * w1[:, None] * np.array([0.85, -1.25, 0.95, -0.55])[None, :])[..., None] * unit(ph[0] + 0.4 * np.arange(4))[None]
        u += (0.42 * scale * w2[:, None] * np.array([0.75, -1.15, 0.80, -0.40])[None, :])[..., None] * unit(ph[0] + np.pi / 2 + 0.25 * np.arange(4))[None]
        return u

    if h == 2:
        # Gain shear: rotating S-bend with cross-axis azimuthal sweep + brisk pulse
        az = ph[0] + sgn * (0.24 * a[:, None] + 0.45 * np.arange(4))
        mag = np.array([0.64, 0.82, 0.76, 0.68]) * amp * scale
        mod = 1.0 + 0.18 * np.sin(a[:, None] + ph[None]) + 0.09 * np.cos(2 * a[:, None] - ph[None, ::-1])
        u = (mag * mod)[..., None] * unit(az)
        u[:, 1] *= -1.0
        u[:, 3] *= -1.0
        u += (0.30 * c2_bump(0.48 + 0.10 * (v - 1), 0.16)[:, None] * np.array([0.75, -1.15, 0.85, -0.45])[None, :])[..., None] * unit(ph[1] + np.pi / 3)
        return u

    if h == 3:
        # Moving aperture: start & goal are near each other on one side, while
        # mid-scan executes a wide coordinated S-arch (~30 mm mid-shaft swing)
        # passing through a moving 5-sphere airtight annular port far from the ramp!
        az0 = ph[0]
        u_start = (np.array([0.32, -0.40, 0.34, 0.26]) * amp)[:, None] * unit(az0 + sgn * np.array([0.0, 0.15, -0.15, 0.2]))
        u_goal = (np.array([0.34, -0.38, 0.32, 0.28]) * amp)[:, None] * unit(az0 + sgn * (0.16 + np.array([0.0, 0.15, -0.15, 0.2])))
        ramp = np.linspace(u_start, u_goal, N)
        w = s_window(1.5)
        ex_w = np.array([0.92, -1.55, 0.95, -0.32]) * scale
        ex_dir = unit(az0 + sgn * (1.55 + 0.2 * v) + 0.22 * np.sin(a / 2))
        u = ramp + (0.76 * w[:, None] * ex_w[None, :])[..., None] * ex_dir[:, None, :]
        u += (0.18 * s_window(2.0) * np.sin(a + ph[1]))[:, None, None] * np.array([0.5, -0.9, 0.7, -0.3])[None, :, None] * unit(az0 + sgn * 0.4)
        return u

    if h == 4:
        # Self-proximity: deep retroflexed endoscope hook (~1.38-1.45 rad/sec)
        # with controlled helical out-of-plane pitch that stays safely >= 4.55 mm
        # selfgap while swinging around an outer exclusion cluster.
        az0 = ph[0] + sgn * np.array([0.0, 0.075, 0.15, 0.225])
        mag = np.array([1.35, 1.38, 1.36, 1.34]) * scale
        roll = (0.08 * np.sin(a / 2 + ph[1]) + 0.03 * np.cos(a + ph[2]))[:, None]
        twist = 0.025 * sgn * np.sin(a + ph[3])[:, None] * np.arange(4)
        size = mag * (1.0 + 0.02 * np.sin(a[:, None] + ph[None]))
        u = size[..., None] * unit(az0 + roll + twist)
        u += (0.10 * s_window(1.6))[:, None, None] * np.array([0.4, -0.9, 0.7, -0.2])[None, :, None] * unit(ph[0] + np.pi / 2)
        return u

    # h == 5: Crossing sweep: brisk opposing wave + sharp mid-scan maneuver
    az = ph[0] + sgn * (0.16 * a[:, None] + 0.30 * np.arange(4))
    base_w = np.array([0.54, -0.76, 0.68, -0.44]) * amp * scale
    u = (base_w[None, :] * (1.0 + 0.13 * np.sin(a[:, None] + ph[None])))[..., None] * unit(az)
    u += (0.24 * np.sin(1.4 * a[:, None] + ph[None]) * np.array([0.65, -1.10, 0.85, -0.40])[None, :])[..., None] * unit(az + np.pi / 2)
    u += (0.22 * c2_bump(0.35 + 0.15 * v, 0.15)[:, None] * np.array([0.8, -1.2, 0.8, -0.4])[None, :])[..., None] * unit(ph[2] + 0.2 * np.arange(4))[None]
    return u


def calibration(rng, h, v):
    ph = rng.uniform(-np.pi, np.pi, 4)
    sgn_sc = np.array([-1.0, 0.0, 1.0])[:, None, None]

    if h == 1:
        # Scenario 0 touches 0.0, scenario 2 touches 0.50!
        base_lag = 0.25 + 0.05 * np.sin(a[:, None] * (1.0 + 0.3 * v) + ph)
        spread_lag = 0.25 * (0.85 + 0.25 * np.cos(a[:, None] - ph))
        lag = np.clip(base_lag[None] + sgn_sc * spread_lag[None], 0.0, 0.5)
    else:
        base_lag = 0.22 + 0.10 * np.sin(0.5 * a[:, None] + ph) + 0.03 * np.sin(2.0 * a[:, None] + ph[::-1])
        dl = 0.035 * sgn_sc * (1.0 + 0.2 * np.cos(a[:, None] + ph)[None])
        lag = np.clip(base_lag[None] + dl, 0.0, 0.5)

    g = np.broadcast_to(np.eye(2), (3, N, 4, 2, 2)).copy()
    if h == 2:
        shear = 0.14
        g[..., 0, 1] += shear * np.cos(a[:, None] + ph) + 0.006 * sgn_sc * np.sin(a[:, None] - ph)
        g[..., 1, 0] += -0.85 * shear * np.sin(0.5 * a[:, None] - ph) - 0.005 * sgn_sc * np.cos(a[:, None] + ph)
        g[..., 0, 0] += 0.05 * np.sin(0.5 * a[:, None] + ph) + 0.006 * sgn_sc
        g[..., 1, 1] += -0.05 * np.cos(0.5 * a[:, None] + 2 * ph) - 0.005 * sgn_sc
    else:
        shear = 0.035
        g[..., 0, 1] += shear * np.cos(a[:, None] + ph)
        g[..., 1, 0] += -0.8 * shear * np.sin(0.5 * a[:, None] - ph)
        g[..., 0, 0] += 0.025 * np.sin(0.5 * a[:, None] + ph) + 0.003 * sgn_sc * (0.45 if h == 4 else 1.0)
        g[..., 1, 1] += -0.025 * np.cos(0.5 * a[:, None] + 2 * ph) - 0.003 * sgn_sc * (0.45 if h == 4 else 1.0)

    b_amp = 0.010 if h == 2 else 0.007
    bs_amp = 0.0022 if h == 2 else (0.0008 if h == 4 else 0.0014)
    bias = b_amp * unit(a[:, None] + ph)[None] + bs_amp * sgn_sc[..., None] * unit(-0.5 * a[:, None] + ph[::-1])[None]
    if h == 0:
        n_zero = 3 if v == 2 else 2
        bias[:, :, :n_zero] = 0.0
    return lag, g, bias


def place_safe(X_wit, anchor, dirs, radius, gap, per_knot=False):
    """Smooth obstacle placement along dirs from anchor with swept clearance >= gap."""
    def swept_gap(rho):
        y = anchor + rho[:, None] * dirs
        return (swept(X_wit - y[None, :, None]) - DISK - radius).min()

    if per_knot:
        lo = np.zeros(N)
        hi = np.full(N, 120.0)
        for _ in range(38):
            mid = 0.5 * (lo + hi)
            y = anchor + mid[:, None] * dirs
            d = (norm(X_wit - y[None, :, None]) - DISK - radius).min(axis=(0, 2))
            bad = d < gap
            lo = np.where(bad, mid, lo)
            hi = np.where(bad, hi, mid)
        # Smooth rho along time so obstacles never teleport between knots!
        rho = smooth_1d(hi, sigma=2.0)
    else:
        rho = np.zeros(N)

    if swept_gap(rho) >= gap:
        hi_s = 0.0
    else:
        lo_s, hi_s = 0.0, 140.0
        for _ in range(42):
            mid = 0.5 * (lo_s + hi_s)
            if swept_gap(rho + mid) < gap:
                lo_s = mid
            else:
                hi_s = mid
    return anchor + (rho + hi_s)[:, None] * dirs


def generate(i):
    rng = np.random.default_rng(204_811 + 9173 * i)
    h, v = divmod(i, PER)
    state = rng.bit_generator.state
    u = witness(rng, h, v, scale=1.0)
    lag, g, bias = calibration(rng, h, v)
    c = dict(lag=lag, gain=g, bias=bias)

    if h == 4:
        # Calibrate retroflexed hook curl so far-pair swept selfgap is ~4.55 mm
        i0, j0 = np.triu_indices(37, 14)
        lo, hi = 0.85, 1.08
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            rng.bit_generator.state = state
            uu = witness(rng, h, v, scale=mid)
            X = poses(response(uu, c))[..., :3, 3]
            if (swept(X[:, :, i0] - X[:, :, j0]) - 2 * DISK).min() < 4.55:
                hi = mid
            else:
                lo = mid
        rng.bit_generator.state = state
        u = witness(rng, h, v, scale=lo)
        calibration(rng, h, v)

    c['start'] = u[0].copy()
    c['goal'] = u[-1].copy()

    T = poses(response(u, c))
    X = T[..., :3, 3]

    k_ph = rng.uniform(-np.pi, np.pi, 4)
    tip_pos = X.mean(axis=0)[:, -1]
    R_avg = T[:, :, -1, :3, :3].mean(axis=0)
    U_s, _, Vt_s = np.linalg.svd(R_avg)
    det_fix = np.linalg.det(U_s @ Vt_s)
    U_s[det_fix < 0, :, -1] *= -1.0
    tip_rot = U_s @ Vt_s

    hf_amp = 0.24 if h in (1, 2) else 0.30
    rot_amp = 0.22 if h in (1, 2) else 0.26
    hf = np.stack([np.sin(7 * a + k_ph[0]), np.sin(9 * a + k_ph[1]), np.sin(6 * a + k_ph[2])], 1)
    hf2 = np.stack([np.sin(8 * a + k_ph[3]), np.sin(5 * a + k_ph[0]), np.sin(10 * a + k_ph[1])], 1)

    c['position'] = tip_pos + hf_amp * hf
    c['rotation'] = tip_rot @ Rotation.from_rotvec(np.deg2rad(rot_amp * hf2)).as_matrix()

    u_ramp = np.linspace(u[0], u[-1], N)
    X_ramp = poses(response(u_ramp, c))[..., :3, 3]

    m = 6 + ((i * 3 + 2) % 5)
    if h == 3:
        m = max(m, 9)  # 5-sphere airtight ring + 2 ramp blockers + 2 distributed
    elif h in (0, 2, 5):
        m = max(m, 7)

    radii = rng.uniform(3.8, 7.2, m)
    gaps = 0.54 + rng.uniform(0.38, 0.58, m)  # 0.92..1.12 mm witness clearance
    centers = []

    for j in range(m):
        if h == 3 and j < 5:
            # 5-sphere OVERLAPPING moving narrow aperture encircling mid-shaft!
            # Radius 7.8 mm with 1.05 mm annular clearance => adjacent sphere
            # centers are 14.5 mm apart < 2*7.8 = 15.6 mm (airtight ring!).
            kd = 16 + 3 * v
            ang = 2.0 * np.pi * j / 5.0 + 0.22 * np.sin(a + 0.7 * v) + k_ph[0]
            radii[j] = 7.8
            gaps[j] = 0.54 + 0.51  # 1.05 mm clearance (> 0.54 + 0.30 margin!)
            R_d = T[1, :, kd, :3, :3]
            d = np.einsum('tij,tj->ti', R_d[:, :, :2], unit(ang))
            centers.append(place_safe(X, X[1, :, kd], d, radii[j], gaps[j], per_knot=True))
        elif h == 3 and j < 7:
            # Ramp chord blockers pointing smoothly toward mid-scan ramp offset
            kd = 26 if j == 5 else 21
            v_mid = X_ramp[1, N // 2, kd] - X[1, N // 2, kd]
            R_d = T[1, :, kd, :3, :3]
            xy = np.einsum('tji,j->ti', R_d[:, :, :2], v_mid)
            ang0 = np.arctan2(xy[N // 2, 1], xy[N // 2, 0])
            d = np.einsum('tij,tj->ti', R_d[:, :, :2], unit(np.full(N, ang0)))
            radii[j] = 7.5
            gaps[j] = 0.54 + 0.50
            centers.append(place_safe(X, X[1, :, kd], d, radii[j], gaps[j], per_knot=True))
        elif h == 0 and j < 5:
            # Airtight 5-sphere moving port on straight_departure mid-shaft so
            # ramp-initialized unconstrained solvers get caught outside!
            kd = 15 + 3 * v
            ang = 2.0 * np.pi * j / 5.0 + 0.20 * np.sin(a + 0.5 * v) + k_ph[0]
            radii[j] = 7.8
            gaps[j] = 0.54 + 0.51
            R_d = T[1, :, kd, :3, :3]
            d = np.einsum('tij,tj->ti', R_d[:, :, :2], unit(ang))
            centers.append(place_safe(X, X[1, :, kd], d, radii[j], gaps[j], per_knot=True))
        elif h == 4 and j < 3:
            # Smooth outer-rim exclusions anchored relative to base (0,0,0)
            kd = [24, 30, 35][j]
            outward = X[1, :, kd]  # vector from base (0,0,0) to distal disk
            R_d = T[1, :, kd, :3, :3]
            xy = np.einsum('tji,tj->ti', R_d[:, :, :2], outward)
            ang0 = np.arctan2(xy[:, 1], xy[:, 0])
            d = np.einsum('tij,tj->ti', R_d[:, :, :2], unit(ang0))
            radii[j] = 6.0
            gaps[j] = 0.54 + 0.48
            centers.append(place_safe(X, X[1, :, kd], d, radii[j], gaps[j], per_knot=False))
        elif h == 1 and j < 4:
            # Crowd leading/trailing edges of the 3-scenario lag bundle smoothly
            # using the peak-divergence local angle (never flips sign!)
            kd = [13, 21, 28, 34][j]
            diff = X[0, :, kd] - X[2, :, kd]
            kp = int(np.argmax(norm(diff)))
            v_ref = diff[kp] if (j % 2 == 0) else -diff[kp]
            R_d = T[1, :, kd, :3, :3]
            xy_p = R_d[kp, :, :2].T @ v_ref
            ang0 = np.arctan2(xy_p[1], xy_p[0]) + 0.18 * np.sin(0.5 * a + j)
            d = np.einsum('tij,tj->ti', R_d[:, :, :2], unit(ang0))
            radii[j] = 5.5
            gaps[j] = 0.54 + 0.42
            centers.append(place_safe(X, X[1, :, kd], d, radii[j], gaps[j], per_knot=False))
        else:
            pool = {
                0: [24, 32, 10, 28],
                1: [10, 17, 25, 32],
                2: [10, 16, 22, 28, 34],
                3: [10, 32, 14, 35],
                4: [12, 18, 27, 33],
                5: [11, 17, 23, 29, 34],
            }[h]
            kd = pool[j % len(pool)]
            ang = k_ph[j % 4] + j * 2.1 + 0.35 * np.sin(0.5 * a + j)
            if h == 5:
                ang = ang + (0.85 + 0.1 * (j % 3)) * ((-1.0) ** t)
                gaps[j] = 0.54 + 0.42
            R_d = T[1, :, kd, :3, :3]
            d = np.einsum('tij,tj->ti', R_d[:, :, :2], unit(ang))
            centers.append(place_safe(X, X[1, :, kd], d, radii[j], gaps[j], per_knot=False))

    c['centers'] = np.stack(centers, 1)
    c['radii'] = radii
    c = {key: np.ascontiguousarray(val, dtype=np.float64) for key, val in c.items()}
    return c, u
