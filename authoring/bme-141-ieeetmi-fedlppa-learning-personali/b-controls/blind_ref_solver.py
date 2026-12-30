"""Blind physics-aware coupled reference solver (2D smooth field/gain/crescent + coupled Gauss-Newton)."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, ndtr


def _eval_v(case, w):
    c = case["local"] + (case["remote"] - case["local"]) * w
    return case["base"][None, ...] + np.einsum("hjk,nak->hnaj", c, case["x"])


def calibrate(case):
    n_eyes, a_sec, r_len, _ = case["image"].shape
    r = np.arange(r_len, dtype=np.float64) + 0.5
    labels = case["labels"]
    obs = labels != -1
    l_cnt = float(obs.sum())
    m_cnt = float(n_eyes * a_sec * 2)

    v1 = _eval_v(case, np.ones((2, 2, 13), dtype=np.float64))
    z1 = (v1[..., None] - r) / 1.25
    pseudo = ((0.78 * expit(z1[0]) + 0.22 * expit(z1[1])) > 0.5).astype(np.float64)
    y = np.where(obs, labels.astype(np.float64), pseudo)
    weights = np.where(obs, 1.0 / l_cnt, 0.055 / m_cnt)

    delta = case["remote"] - case["local"]
    x, base = case["x"], case["base"]

    def obj_and_grad(g_flat):
        g = g_flat.reshape(2, 2, 13)
        c = case["local"] + delta * g
        v = base[None, ...] + np.einsum("hjk,nak->hnaj", c, x)
        z = (v[..., None] - r) / 1.25
        val = (
            0.5 * np.sum(weights[None, ...] * (np.logaddexp(0.0, z) - y[None, ...] * z))
            + 0.012 * np.sum((g - 0.60) ** 2)
            + 0.02 * np.mean((v[0] - v[1]) ** 2)
        )
        df_dv = np.sum(0.5 * weights[None, ...] * (expit(z) - y[None, ...]), axis=-1) / 1.25
        diff = v[0] - v[1]
        df_dv[0] += (0.04 / m_cnt) * diff
        df_dv[1] -= (0.04 / m_cnt) * diff
        grad = np.einsum("hnaj,nak->hjk", df_dv, x) * delta + 0.024 * (g - 0.60)
        return float(val), grad.ravel()

    res = minimize(
        obj_and_grad,
        np.full(52, 0.60, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, 1.0)] * 52,
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 400},
    )
    return np.clip(res.x.reshape(2, 2, 13), 0.0, 1.0).astype(np.float64)


def _compute_bounds(labels, r_len):
    n_eyes, a_sec, _, _ = labels.shape
    r = np.arange(r_len, dtype=np.float64) + 0.5
    lo = np.full((n_eyes, a_sec, 2), 1.0, dtype=np.float64)
    hi = np.full((n_eyes, a_sec, 2), r_len - 1.0, dtype=np.float64)
    in_mask = labels == 1
    out_mask = labels == 0
    if np.any(in_mask):
        lo = np.maximum(lo, np.max(np.where(in_mask, r[None, None, None, :] + 0.05 + 1e-6, -1e9), axis=-1))
    if np.any(out_mask):
        hi = np.minimum(hi, np.min(np.where(out_mask, r[None, None, None, :] - 0.05 - 1e-6, 1e9), axis=-1))
    lo[..., 0] = np.maximum(lo[..., 0], lo[..., 1] + 2.0)
    hi[..., 1] = np.minimum(hi[..., 1], hi[..., 0] - 2.0)
    return np.minimum(lo, hi), hi


def _project_eye(p_eye, lo_eye, hi_eye):
    p0 = np.clip(p_eye[:, 0], lo_eye[:, 0], hi_eye[:, 0])
    p1 = np.clip(p_eye[:, 1], lo_eye[:, 1], hi_eye[:, 1])
    viol = p0 < p1 + 2.0
    if np.any(viol):
        x1_lo = np.maximum(lo_eye[viol, 1], lo_eye[viol, 0] - 2.0)
        x1_hi = np.minimum(hi_eye[viol, 1], hi_eye[viol, 0] - 2.0)
        x1 = np.clip(0.5 * (p_eye[viol, 0] - 2.0 + p_eye[viol, 1]), x1_lo, x1_hi)
        p1[viol] = x1
        p0[viol] = x1 + 2.0
    return np.stack([p0, p1], axis=-1)


def _d2_matrix(a_sec):
    d2 = np.zeros((a_sec, a_sec), dtype=np.float64)
    idx = np.arange(a_sec)
    d2[idx, (idx - 1) % a_sec] = 1.0
    d2[idx, idx] = -2.0
    d2[idx, (idx + 1) % a_sec] = 1.0
    return d2


def _fourier_basis(a_sec, n_harm):
    theta = 2.0 * np.pi * np.arange(a_sec, dtype=np.float64) / a_sec
    cols = [np.ones(a_sec, dtype=np.float64)]
    for m in range(1, n_harm + 1):
        cols.append(np.cos(m * theta))
        cols.append(np.sin(m * theta))
    return np.stack(cols, axis=-1)  # (A, 2*n_harm + 1)


def _fit_2d_nuisance(u0, u1, t0, t1, sigma, r, ba_field, ba_gain, ba_cresc):
    """Jointly estimate smooth 2D additive fields, common smooth gain g(a,r), and smooth non-negative crescent c(a) via alternating linear LS."""
    a_sec, r_len = u0.shape
    rn = r / float(r_len) - 0.5
    br = np.stack([np.ones(r_len), rn, rn * rn - 1.0 / 12.0], axis=-1)  # (R, 3)

    # Basis for 2D smooth field per channel: outer product of ba_field (A, Kf) and br (R, 3) -> (A*R, 3*Kf)
    phi0 = ndtr((t0[:, None] - r[None, :]) / sigma[0])
    phi1 = ndtr((t1[:, None] - r[None, :]) / sigma[1])
    zc = (r[None, :] - (t0[:, None] + 4.0)) / 2.0
    cr_prof = np.exp(-0.5 * zc * zc)  # (A, R)

    # Build linear design for channel 0 and channel 1 separately for field + smooth gain*signal (+ crescent on disc)
    # Gain parameterized smoothly as g(a, r) = sum_k g_k * ba_gain(a,k) + g_r1 * rn + g_r2 * (rn^2 - 1/12) applied to phi!
    # Even cleaner: g(a, r) ≈ g_a(a) * (1 + a1*rn + a2*rn^2), solved in 2 fast alternating steps.
    # Step A: fit (g_a(a), c_a(a), field_0(a,r)) on u0 and (g_a(a), field_1(a,r)) on u1 jointly sharing g_a(a)!
    kf = ba_field.shape[1]
    kg = ba_gain.shape[1]
    kc = ba_cresc.shape[1]

    # Precompute field basis (A*R, 3*kf)
    F_bas = (ba_field[:, None, :, None] * br[None, :, None, :]).reshape(a_sec * r_len, 3 * kf)
    # Jointly solve [g_a (kg), g_r1, g_r2, c_a (kc), f0 (3*kf), f1 (3*kf)] across both channels!
    g_rad = np.ones(r_len, dtype=np.float64)
    c_ang = np.zeros(a_sec, dtype=np.float64)
    g_ang = np.ones(a_sec, dtype=np.float64)

    for _ in range(3):
        # 1. Solve for g_ang (kg), c_ang (kc), f0 (3*kf), f1 (3*kf) given g_rad
        # Signal cols for ch0: [ba_gain * (phi0 * g_rad), ba_cresc * (cr_prof * g_rad)]
        G0 = (ba_gain[:, None, :] * (phi0 * g_rad[None, :])[:, :, None]).reshape(a_sec * r_len, kg)
        C0 = (ba_cresc[:, None, :] * (cr_prof * g_rad[None, :])[:, :, None]).reshape(a_sec * r_len, kc)
        G1 = (ba_gain[:, None, :] * (phi1 * g_rad[None, :])[:, :, None]).reshape(a_sec * r_len, kg)

        n_p = kg + kc + 6 * kf
        A_mat = np.zeros((2 * a_sec * r_len, n_p), dtype=np.float64)
        # ch0 rows
        n_pix = a_sec * r_len
        A_mat[:n_pix, :kg] = G0
        A_mat[:n_pix, kg : kg + kc] = C0
        A_mat[:n_pix, kg + kc : kg + kc + 3 * kf] = F_bas
        # ch1 rows
        A_mat[n_pix:, :kg] = G1
        A_mat[n_pix:, kg + kc + 3 * kf :] = F_bas

        y_vec = np.concatenate([u0.ravel(), u1.ravel()])
        AtA = A_mat.T @ A_mat
        reg = np.full(n_p, 1e-4, dtype=np.float64)
        # Mild high-frequency regularization on gain & crescent
        reg[1:kg] = 0.08
        reg[kg : kg + kc] = 0.25
        AtA[np.arange(n_p), np.arange(n_p)] += reg
        theta = np.linalg.solve(AtA, A_mat.T @ y_vec)

        g_ang = np.clip(ba_gain @ theta[:kg], 0.20, 2.50)
        c_raw = ba_cresc @ theta[kg : kg + kc]
        # Enforce non-negative crescent smoothly (if max < 0.06, likely no crescent -> suppress to 0)
        c_ang = np.maximum(c_raw, 0.0)
        if np.max(c_ang) < 0.06:
            c_ang[:] = 0.0
        f0 = (F_bas @ theta[kg + kc : kg + kc + 3 * kf]).reshape(a_sec, r_len)
        f1 = (F_bas @ theta[kg + kc + 3 * kf :]).reshape(a_sec, r_len)

        # 2. Update radial gain g_rad = 1 + a1*rn + a2*(rn^2 - 1/12) given g_ang, c_ang, f0, f1
        s0_eff = g_ang[:, None] * (phi0 + c_ang[:, None] * cr_prof)
        s1_eff = g_ang[:, None] * phi1
        r0 = (u0 - f0) - s0_eff
        r1 = (u1 - f1) - s1_eff
        B1 = np.concatenate([(s0_eff * rn[None, :]).ravel(), (s1_eff * rn[None, :]).ravel()])
        B2 = np.concatenate(
            [(s0_eff * (rn * rn - 1.0 / 12.0)[None, :]).ravel(), (s1_eff * (rn * rn - 1.0 / 12.0)[None, :]).ravel()]
        )
        B = np.stack([B1, B2], axis=-1)
        BtB = B.T @ B + np.diag([0.5, 1.0])
        ab = np.linalg.solve(BtB, B.T @ np.concatenate([r0.ravel(), r1.ravel()]))
        g_rad = np.clip(1.0 + ab[0] * rn + ab[1] * (rn * rn - 1.0 / 12.0), 0.60, 1.40)

    gain = g_ang[:, None] * g_rad[None, :]
    return gain, c_ang, f0, f1


def refine(case, gates):
    v = _eval_v(case, gates)
    v0 = 0.78 * v[0] + 0.22 * v[1]
    n_eyes, a_sec, r_len, _ = case["image"].shape
    r = np.arange(r_len, dtype=np.float64) + 0.5
    sigma = case["sigma"]

    minv = np.linalg.inv(case["mixing"])
    unmixed = np.einsum("ij,narj->nari", minv, case["image"])

    # Noise variance per unmixed channel from 2nd radial difference (robust MAD)
    d2_r = unmixed[:, :, 2:, :2] - 2.0 * unmixed[:, :, 1:-1, :2] + unmixed[:, :, :-2, :2]
    est_var = np.median(d2_r * d2_r, axis=(0, 1, 2)) / (6.0 * 0.4549364)
    est_var = np.maximum(est_var, 2e-4)

    lo, hi = _compute_bounds(case["labels"], r_len)
    d2 = _d2_matrix(a_sec)
    l_smooth = d2.T @ d2

    # Angular bases scaled to a_sec (handles small N=1, A=16, R=32 smoke case cleanly too!)
    nh_f = min(2, max(1, a_sec // 8))
    nh_g = min(5, max(1, a_sec // 6))
    nh_c = min(3, max(1, a_sec // 8))
    ba_field = _fourier_basis(a_sec, nh_f)
    ba_gain = _fourier_basis(a_sec, nh_g)
    ba_cresc = _fourier_basis(a_sec, nh_c)

    p_out = np.empty_like(v0)

    # Scale smoothness penalty with angular grid resolution (A/96)^4 so small smoke grids work too
    grid_scale = (a_sec / 96.0) ** 4

    for n in range(n_eyes):
        u0 = unmixed[n, :, :, 0]
        u1 = unmixed[n, :, :, 1]
        p = _project_eye(v0[n], lo[n], hi[n])

        for outer in range(8):
            gain, c_ang, f0, f1 = _fit_2d_nuisance(u0, u1, p[:, 0], p[:, 1], sigma, r, ba_field, ba_gain, ba_cresc)

            # 2 inner coupled Gauss-Newton steps on (p[:, 0], p[:, 1]) holding (gain, c_ang, f0, f1) fixed
            for _ in range(2):
                z0 = (p[:, 0:1] - r[None, :]) / sigma[0]
                phi0 = ndtr(z0)
                dphi0 = np.exp(-0.5 * z0 * z0) / (np.sqrt(2.0 * np.pi) * sigma[0])
                zc = (r[None, :] - (p[:, 0:1] + 4.0)) / 2.0
                cr = np.exp(-0.5 * zc * zc)
                dcr = cr * zc / 2.0

                pred0 = gain * (phi0 + c_ang[:, None] * cr) + f0
                res0 = pred0 - u0
                j0 = gain * (dphi0 + c_ang[:, None] * dcr)

                z1 = (p[:, 1:2] - r[None, :]) / sigma[1]
                phi1 = ndtr(z1)
                dphi1 = np.exp(-0.5 * z1 * z1) / (np.sqrt(2.0 * np.pi) * sigma[1])
                pred1 = gain * phi1 + f1
                res1 = pred1 - u1
                j1 = gain * dphi1

                inv_v0 = 1.0 / est_var[0]
                inv_v1 = 1.0 / est_var[1]
                g0 = np.sum(j0 * res0, axis=1) * inv_v0
                h0 = np.sum(j0 * j0, axis=1) * inv_v0
                g1 = np.sum(j1 * res1, axis=1) * inv_v1
                h1 = np.sum(j1 * j1, axis=1) * inv_v1

                # Adaptive smoothness scaled to median Fisher information
                h_scale0 = float(np.median(h0)) + 1.0
                h_scale1 = float(np.median(h1)) + 1.0
                lam_d = 45.0 * h_scale0 * grid_scale
                # Edge-preserving Charbonnier smoothing on cup for focal notches
                d2_c = d2 @ p[:, 1]
                w_hub = 1.0 / np.sqrt(1.0 + (d2_c / 0.16) ** 2)
                l_cup = d2.T @ (w_hub[:, None] * d2)
                lam_c = 28.0 * h_scale1 * grid_scale

                # Coupled rim smoothness (penalizes spurious high-freq rim jitter without biasing shared shift!)
                lam_rim = 8.0 * min(h_scale0, h_scale1) * grid_scale

                H = np.zeros((2 * a_sec, 2 * a_sec), dtype=np.float64)
                g = np.zeros(2 * a_sec, dtype=np.float64)
                H[:a_sec, :a_sec] = np.diag(h0) + (lam_d + lam_rim) * l_smooth
                H[a_sec:, a_sec:] = np.diag(h1) + lam_c * l_cup + lam_rim * l_smooth
                H[:a_sec, a_sec:] = -lam_rim * l_smooth
                H[a_sec:, :a_sec] = -lam_rim * l_smooth
                H[np.arange(2 * a_sec), np.arange(2 * a_sec)] += 1e-3 * max(h_scale0, h_scale1)

                g[:a_sec] = g0 + lam_d * (l_smooth @ p[:, 0]) + lam_rim * (l_smooth @ (p[:, 0] - p[:, 1]))
                g[a_sec:] = g1 + lam_c * (l_cup @ p[:, 1]) - lam_rim * (l_smooth @ (p[:, 0] - p[:, 1]))

                step = -np.linalg.solve(H, g)
                ms = np.max(np.abs(step))
                if ms > 1.5:
                    step *= 1.5 / ms
                p_new = _project_eye(p + step.reshape(2, a_sec).T, lo[n], hi[n])
                if np.max(np.abs(p_new - p)) < 1e-4:
                    p = p_new
                    break
                p = p_new

        p_out[n] = p

    return (p_out - v0).astype(np.float64)
