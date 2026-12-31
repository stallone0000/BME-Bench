import math
import numpy as np
import torch
from solver.diffeo import register


def eval_phase(coords_x, coords_y, pitch_j, b_params, axis):
    z = coords_x if axis == 0 else coords_y
    b = (
        b_params['phi0']
        + b_params['gx'] * (coords_x - 47.5)
        + b_params['gy'] * (coords_y - 47.5)
    )
    for amp, wx, wy, psi in b_params['waves']:
        b = b + amp * np.sin(wx * coords_x + wy * coords_y + psi)
    return (2.0 * np.pi / float(pitch_j)) * z + b


def make_b_params(rng, target_grad):
    # Analytical upper bound on ||grad b||_2 <= target_grad < 0.048
    phi0 = float(rng.uniform(-np.pi, np.pi))
    ang = float(rng.uniform(0, 2 * np.pi))
    g_frac = float(rng.uniform(0.25, 0.55))
    gx = target_grad * g_frac * math.cos(ang)
    gy = target_grad * g_frac * math.sin(ang)
    rem = target_grad * (1.0 - g_frac)
    waves = []
    weights = rng.dirichlet([1.0, 1.0, 1.0])
    for w in weights:
        # wavelength in [45, 110] px
        wl = float(rng.uniform(45.0, 110.0))
        k_mag = 2.0 * np.pi / wl
        ka = float(rng.uniform(0, 2 * np.pi))
        wx, wy = k_mag * math.cos(ka), k_mag * math.sin(ka)
        amp = (rem * float(w)) / k_mag
        psi = float(rng.uniform(0, 2 * np.pi))
        waves.append((amp, wx, wy, psi))
    # Verify bound
    bound = math.hypot(gx, gy) + sum(abs(a) * math.hypot(wx, wy) for a, wx, wy, _ in waves)
    assert bound < 0.049, f"grad b bound too high: {bound}"
    return dict(phi0=phi0, gx=gx, gy=gy, waves=waves, bound=bound)


def compute_metrics(U_f32, u_true, mask, W_mask, pitch, b_x, b_y):
    U = np.asarray(U_f32, dtype=np.float64)
    u = np.asarray(u_true, dtype=np.float64)
    M = mask.astype(bool)
    I = np.zeros_like(M)
    I[1:-1, 1:-1] = M[1:-1, 1:-1] & M[:-2, 1:-1] & M[2:, 1:-1] & M[1:-1, :-2] & M[1:-1, 2:]

    def derivs(V):
        dVx = np.zeros_like(V)
        dVy = np.zeros_like(V)
        dVx[:, 1:-1, :] = 0.5 * (V[:, 2:, :] - V[:, :-2, :])
        dVy[1:-1, :, :] = 0.5 * (V[2:, :, :] - V[:-2, :, :])
        # J[..., row, col], row=(x,y), col=(dx,dy)
        J = np.zeros(V.shape[:2] + (2, 2), dtype=np.float64)
        J[..., 0, 0] = 1.0 + dVx[..., 0]
        J[..., 0, 1] = dVy[..., 0]
        J[..., 1, 0] = dVx[..., 1]
        J[..., 1, 1] = 1.0 + dVy[..., 1]
        detJ = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
        JTJ = np.einsum('...ki,...kj->...ij', J, J)
        E = 0.5 * (JTJ - np.eye(2, dtype=np.float64))
        return detJ, E

    detJ_U, E_U = derivs(U)
    detJ_u, E_u = derivs(u)

    wall_mm = 1.4 * float(np.mean(np.linalg.norm(U[M] - u[M], axis=-1)))
    area_err = float(np.mean(np.abs(detJ_U[I] - detJ_u[I])))
    strain_err = float(np.mean(np.linalg.norm(E_U[I] - E_u[I], ord='fro', axis=(-2, -1))))

    yy, xx = np.mgrid[:96, :96].astype(np.float64)
    qx_U = xx + U[..., 0]
    qy_U = yy + U[..., 1]
    qx_u = xx + u[..., 0]
    qy_u = yy + u[..., 1]

    M_noW = M & (~W_mask)
    th_x_U = eval_phase(qx_U[M_noW], qy_U[M_noW], pitch[0], b_x, 0)
    th_x_u = eval_phase(qx_u[M_noW], qy_u[M_noW], pitch[0], b_x, 0)
    th_y_U = eval_phase(qx_U[M_noW], qy_U[M_noW], pitch[1], b_y, 1)
    th_y_u = eval_phase(qx_u[M_noW], qy_u[M_noW], pitch[1], b_y, 1)
    m_x = 2.0 * np.abs(np.sin(0.5 * (th_x_U - th_x_u)))
    m_y = 2.0 * np.abs(np.sin(0.5 * (th_y_U - th_y_u)))
    tag_mis = float(0.5 * (np.mean(m_x) + np.mean(m_y)))

    lap = np.zeros_like(U)
    lap[1:-1, 1:-1] = (
        U[1:-1, 2:] + U[1:-1, :-2] + U[2:, 1:-1] + U[:-2, 1:-1] - 4.0 * U[1:-1, 1:-1]
    )
    rough = float(np.mean(np.linalg.norm(lap[I], axis=-1)))

    min_detJ = float(np.min(detJ_U[M]))
    max_norm = float(np.max(np.linalg.norm(U[M], axis=-1)))
    return dict(
        wall_mm=wall_mm,
        area_err=area_err,
        strain_err=strain_err,
        tag_mis=tag_mis,
        rough=rough,
        min_detJ=min_detJ,
        max_norm=max_norm,
    )


def ideal_coord_features(u_true, scale=1.0):
    # Ideal linear coordinate features encoding exact u_true to measure solver floor
    # M(q) = s * (q - 47.5), F(p) = s * (p + u(p) - 47.5)
    # Must stay in [-128, 128] -> s * 48 <= 128 -> s <= 2.5
    yy, xx = np.mgrid[:96, :96].astype(np.float32)
    qx = xx + u_true[..., 0].astype(np.float32)
    qy = yy + u_true[..., 1].astype(np.float32)
    mov_fine = np.stack([(xx - 47.5) * scale, (yy - 47.5) * scale], axis=0)
    fix_fine = np.stack([(qx - 47.5) * scale, (qy - 47.5) * scale], axis=0)
    fine = torch.from_numpy(np.stack([fix_fine, mov_fine], axis=0))
    coarse = torch.nn.functional.avg_pool2d(fine, 2)
    return [coarse, fine]


def sample_pair(rng, tx_range, rot_range, dA_range, twist_range, reg_amp, reg_sigma):
    yy, xx = np.mgrid[:96, :96].astype(np.float64)
    cx = float(rng.uniform(43.0, 53.0))
    cy = float(rng.uniform(43.0, 53.0))
    dx, dy = xx - cx, yy - cy
    ex = float(rng.uniform(0.92, 1.08))
    ey = 1.0 / ex
    r_ell = np.hypot(dx * ex, dy * ey)
    ang = np.arctan2(dy, dx)
    rin = float(rng.uniform(12.0, 15.0))
    thick = float(rng.uniform(9.5, 12.0))
    e1 = float(rng.uniform(-0.06, 0.06))
    p1 = float(rng.uniform(0, 2 * np.pi))
    r_in_ang = rin * (1.0 + e1 * np.cos(ang - p1))
    r_out_ang = (rin + thick) * (1.0 + 0.5 * e1 * np.cos(ang - p1 + 0.7))
    mask = (r_ell >= r_in_ang) & (r_ell <= r_out_ang)
    # ensure away from border
    mask[:4, :] = False
    mask[-4:, :] = False
    mask[:, :4] = False
    mask[:, -4:] = False

    r = np.hypot(dx, dy)
    r_safe = np.maximum(r, 1.0)
    # Radial thickening
    dA = float(rng.uniform(*dA_range))
    # slight area factor
    area_scale = float(rng.uniform(0.94, 1.08))
    r_new = np.sqrt(np.maximum(r**2 * area_scale + dA, 4.0))
    # Twist
    rot = float(rng.uniform(*rot_range))
    twist = float(rng.uniform(*twist_range))
    ang_new = ang + rot + twist * np.exp(-(r**2) / (2.0 * 20.0**2))
    qx = cx + r_new * np.cos(ang_new)
    qy = cy + r_new * np.sin(ang_new)
    # Translation
    tx = float(rng.uniform(*tx_range))
    ty = float(rng.uniform(*tx_range))
    ux = (qx - xx) + tx
    uy = (qy - yy) + ty
    # Regional bumps
    for _ in range(3):
        ba = float(rng.uniform(0, 2 * np.pi))
        br = float(rng.uniform(14.0, 26.0))
        bx = cx + br * math.cos(ba)
        by = cy + br * math.sin(ba)
        sig = float(rng.uniform(*reg_sigma))
        ax = float(rng.uniform(-reg_amp, reg_amp))
        ay = float(rng.uniform(-reg_amp, reg_amp))
        g = np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / (2.0 * sig**2))
        ux = ux + ax * g
        uy = uy + ay * g

    u = np.stack([ux, uy], axis=-1)
    # Dropout sector W
    w0 = float(rng.uniform(-np.pi, np.pi))
    w_half = float(rng.uniform(0.25, 0.55))
    d_ang = np.abs((ang - w0 + np.pi) % (2 * np.pi) - np.pi)
    W = mask & (d_ang <= w_half)

    pitch = np.array([rng.uniform(4.5, 8.5), rng.uniform(4.5, 8.5)], dtype=np.float32)
    bx = make_b_params(rng, 0.035)
    by = make_b_params(rng, 0.035)

    # Marks
    pts = np.argwhere(mask)[:, ::-1]  # (x, y)
    K = 20
    idx = rng.choice(len(pts), size=K, replace=False)
    sel = pts[idx]
    marks = np.zeros((K, 4), dtype=np.float32)
    marks[:, :2] = sel
    for k, (px, py) in enumerate(sel):
        marks[k, 2] = px + u[py, px, 0] + rng.normal(0, 0.2)
        marks[k, 3] = py + u[py, px, 1] + rng.normal(0, 0.2)
    # 25% gross outliers
    for k in range(K // 4):
        marks[k, 2] += rng.choice([-1, 1]) * rng.uniform(4.0, 8.0)
        marks[k, 3] += rng.choice([-1, 1]) * rng.uniform(4.0, 8.0)
    rng.shuffle(marks)

    return u, mask, W, pitch, bx, by, marks


if __name__ == '__main__':
    rng = np.random.default_rng(42)
    for scale in [0.5, 1.0, 1.25]:
        ms = []
        true_ms = []
        for _ in range(6):
            u, mask, W, pitch, bx, by, marks = sample_pair(
                rng, (-7.0, 7.0), (-0.25, 0.25), (60.0, 180.0), (-0.15, 0.15), 2.5, (15.0, 22.0)
            )
            true_m = compute_metrics(u.astype(np.float32), u, mask, W, pitch, bx, by)
            true_ms.append(true_m)
            feats = ideal_coord_features(u, scale=scale)
            U = register(feats, marks)
            m = compute_metrics(U, u, mask, W, pitch, bx, by)
            ms.append(m)
        print(f"=== scale={scale} ===")
        print(
            "TRUE  :",
            {k: round(float(np.mean([x[k] for x in true_ms])), 5) for k in ['rough', 'min_detJ', 'max_norm']},
        )
        print(
            "SOLVER:",
            {
                k: round(float(np.mean([x[k] for x in ms])), 5)
                for k in ['wall_mm', 'area_err', 'strain_err', 'tag_mis', 'rough', 'min_detJ', 'max_norm']
            },
        )
