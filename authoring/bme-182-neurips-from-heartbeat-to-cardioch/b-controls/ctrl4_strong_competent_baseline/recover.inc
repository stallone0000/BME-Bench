
    def recover(self, location, uncertainty, study):
        return _strong_baseline_recover(self, location, uncertainty, study)


import numpy as np
import phantom as _p


def _rot_z_ctrl(theta):
    c, s = np.cos(theta), np.sin(theta)
    z = np.zeros_like(c)
    return np.stack([c, -s, z, s, c, z, z, z, z + 1.0], axis=-1).reshape(*theta.shape, 3, 3)


def _localize_collar(model, study):
    """Strong optical fringe matching for collar index m and lateral u[:2]."""
    B = len(study["rhythm"])
    if float(study["tick"]) == 0.0:
        model._ctrl_m = np.zeros(B, dtype=np.int64)
        poss = _rot_z_ctrl(np.arange(-3, 4, dtype=np.float64) * np.pi / 12.0)
        motion = study["marker"] @ (poss[:, :2, :2] - np.eye(2)).transpose(0, 2, 1)
        model._ctrl_path = np.sum(study["ray"] * motion, axis=2)  # (7, 24)
        grid = np.arange(-46, 47) * 0.10
        model._ctrl_xy = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
        ph = model._ctrl_xy @ study["ray"].T * (2.0 * np.pi / study["pitch"])
        model._ctrl_tab = np.concatenate([np.cos(ph), np.sin(ph)], axis=1).astype(np.float32)

    idx = np.flatnonzero(study["unlocked"] > 0.5)
    u_opt = np.zeros((B, 2), dtype=np.float64)
    u_info = np.zeros((B, 2, 2), dtype=np.float64)
    if len(idx) == 0:
        return model._ctrl_m.copy(), u_opt, u_info

    pitch = study["pitch"]
    ray = study["ray"]
    res = study["fringe"][idx, None, :] - model._ctrl_path[None, :, :]
    arg = res.reshape(-1, 24) * (2.0 * np.pi / pitch)
    probe = np.concatenate([np.cos(arg), np.sin(arg)], axis=1).astype(np.float32)
    scores = (probe @ model._ctrl_tab.T).reshape(len(idx), 7, -1)

    for ii, b in enumerate(idx):
        best_ll = -1e18
        best_m = 0
        best_u = np.zeros(2)
        best_H = np.zeros((2, 2))
        for mi in range(7):
            top = np.argpartition(scores[ii, mi], -6)[-6:]
            for ti in top:
                u2 = model._ctrl_xy[ti].copy()
                for _ in range(3):
                    pred = ray @ u2
                    diff = ((res[ii, mi] - pred + 0.5 * pitch) % pitch) - 0.5 * pitch
                    inlier = np.exp(-0.5 * (diff / 0.048) ** 2) / (np.sqrt(2.0 * np.pi) * 0.048)
                    post = 0.915 * inlier / (0.915 * inlier + 0.085 / pitch)
                    w = post / (0.048 ** 2)
                    H2 = ray.T @ (w[:, None] * ray) + np.eye(2)
                    u2 += np.linalg.solve(H2, ray.T @ (w * diff) - u2)
                pred = ray @ u2
                diff = ((res[ii, mi] - pred + 0.5 * pitch) % pitch) - 0.5 * pitch
                mix = 0.915 * np.exp(-0.5 * (diff / 0.048) ** 2) / (np.sqrt(2.0 * np.pi) * 0.048) + 0.085 / pitch
                ll = float(np.sum(np.log(mix + 1e-30))) - 0.5 * float(np.dot(u2, u2))
                if ll > best_ll:
                    best_ll = ll
                    best_m = mi - 3
                    best_u = u2
                    best_H = H2 - np.eye(2)
        model._ctrl_m[b] = best_m
        u_opt[b] = best_u
        u_info[b] = best_H
    return model._ctrl_m.copy(), u_opt, u_info


def _strong_baseline_recover(model, location, uncertainty, study):
    """Strong 28-state EKF (x, u) with optical collar tracking and wrapped mechanical tags.

    Uses a quasi-static carrier approximation (c = u), ignoring carrier retention lag
    and eccentric cable reseating strain 1.85*(R - R_prev)@[1,0,0].
    """
    B = location.shape[0]
    cov = np.asarray(study["cov"], dtype=np.float64)
    Q_x = np.zeros((25, 25), dtype=np.float64)
    for col in range(5):
        ix = [5 * row + col for row in range(5)]
        Q_x[np.ix_(ix, ix)] = cov

    if float(study["tick"]) == 0.0:
        model._ctrl_mu = np.zeros((B, 28), dtype=np.float64)
        model._ctrl_P = np.zeros((B, 28, 28), dtype=np.float64)
        for b in range(B):
            model._ctrl_P[b, :25, :25] = Q_x
            model._ctrl_P[b, 25:28, 25:28] = np.eye(3)

    m_cur, u_opt, u_info = _localize_collar(model, study)
    r = study["rhythm"]
    d = study["drift"]
    response = study["response"]
    scale4 = _p.SCALE[:4]
    noise_s = float(study["noise"])
    bias_s = float(study["bias"])
    C_mech = (noise_s ** 2) * np.eye(64)
    for tr in range(8):
        C_mech[8 * tr : 8 * tr + 8, 8 * tr : 8 * tr + 8] += bias_s ** 2
    C_mech_inv = np.linalg.inv(C_mech)

    # First pass: electrical + optical update per rig
    mu_e = np.empty((B, 28), dtype=np.float64)
    Lam_e = np.empty((B, 28, 28), dtype=np.float64)
    eta_e = np.empty((B, 28), dtype=np.float64)

    for b in range(B):
        F_tr = np.zeros((28, 28), dtype=np.float64)
        F_tr[:25, :25] = r[b] * np.eye(25)
        F_tr[25:28, 25:28] = d[b] * np.eye(3)
        Q_tr = np.zeros((28, 28), dtype=np.float64)
        Q_tr[:25, :25] = (1.0 - r[b] ** 2) * Q_x
        Q_tr[25:28, 25:28] = (1.0 - d[b] ** 2) * np.eye(3)

        mu_p = F_tr @ model._ctrl_mu[b]
        P_p = F_tr @ model._ctrl_P[b] @ F_tr.T + Q_tr
        Lam = np.linalg.inv(P_p + 1e-9 * np.eye(28))
        eta = Lam @ mu_p

        if study["unlocked"][b] > 0.5:
            Lam[25:27, 25:27] += u_info[b]
            eta[25:27] += u_info[b] @ u_opt[b]

        theta = float(m_cur[b]) * np.pi / 12.0
        R = _rot_z_ctrl(np.array(theta))
        H_rot = _p.basis(_p.ANGLE + theta)
        # Quasi-static carrier approximation: c ≈ u -> artifact = response @ (R.T @ u)
        A_u = (response[b] @ R.T).reshape(4, 5, 3)

        # Iterative robust IRLS over 12 ECG leads
        H_list = []
        y_list = []
        v_list = []
        for l in range(12):
            if np.any(uncertainty[b, l] > 500.0):
                continue
            H_l = np.zeros((4, 28), dtype=np.float64)
            for k in range(4):
                H_l[k, 5 * k : 5 * k + 5] = H_rot[l]
                H_l[k, 25:28] = _p.H[l] @ A_u[k]
            H_list.append(H_l)
            y_list.append(location[b, l] / scale4)
            v_list.append((uncertainty[b, l] / scale4) ** 2 + 1e-6)

        mu_cur = np.linalg.solve(Lam, eta)
        if H_list:
            for it in range(3):
                Lam_it = Lam.copy()
                eta_it = eta.copy()
                for H_l, y_l, v_l in zip(H_list, y_list, v_l_list := v_list):
                    res = y_l - H_l @ mu_cur
                    z2 = float(np.sum((res ** 2) / v_l))
                    # Soft contact-fault downweighting
                    wt = 1.0 if (it == 0 and z2 < 25.0) else 1.0 / (1.0 + (z2 / 12.0) ** 2)
                    iv = wt / v_l
                    Lam_it += H_l.T @ (iv[:, None] * H_l)
                    eta_it += H_l.T @ (iv * y_l)
                mu_cur = np.linalg.solve(Lam_it, eta_it)
            Lam = Lam_it
            eta = eta_it

        Lam_e[b] = Lam
        eta_e[b] = eta
        mu_e[b] = mu_cur

    # Second pass: mechanical wrapped-tag Gauss-Newton update using Encoder.condition
    x_init = np.clip(mu_e[:, :25].reshape(B, 5, 5), -5.5, 5.5)
    clean = _p.voltage(_p.fields(x_init), study)
    _, phase = _p.encode(model, clean)
    v_phys = (24 * (study["vertex"] // 24) + (study["vertex"] + m_cur[:, None]) % 24).astype(np.int64)
    eps = 1e-3

    for b in range(B):
        st_b = {
            "radii": study["radii"],
            "vertex": v_phys[b : b + 1],
            "frame": study["frame"][b : b + 1],
            "beam": study["beam"][b : b + 1],
        }
        span = study["span"][b]
        tags = study["tags"][b]
        beam = study["beam"][b]
        s_cur = mu_e[b].copy()
        Lam_b = Lam_e[b]
        eta_b = eta_e[b]

        for _ in range(3):
            xb = np.clip(s_cur[:25].reshape(1, 5, 5), -5.5, 5.5)
            ub = s_cur[25:28]
            ideal = _p.tracks(xb, phase[b : b + 1], st_b)[0]
            pred = ideal + 1.25 * (beam @ ub)
            diff = ((tags - pred + span) % (2.0 * span)) - span
            J = np.zeros((64, 28), dtype=np.float64)
            for j in range(5):
                xp = xb.copy()
                xp[0, 4, j] += eps
                J[:, 20 + j] = (_p.tracks(xp, phase[b : b + 1], st_b)[0] - ideal) / eps
            J[:, 25:28] = 1.25 * beam
            # Robust mask for broad outliers
            in_w = 1.0 / np.maximum(1.0, (diff / (2.5 * np.sqrt(noise_s ** 2 + bias_s ** 2))) ** 2)
            W_eff = np.sqrt(in_w)[:, None] * C_mech_inv * np.sqrt(in_w)[None, :]
            H_tot = Lam_b + J.T @ W_eff @ J
            g_tot = (eta_b - Lam_b @ s_cur) + J.T @ (W_eff @ diff)
            step = np.linalg.solve(H_tot, g_tot)
            s_cur += step
            if np.max(np.abs(step)) < 1e-3:
                break

        model._ctrl_mu[b] = s_cur
        model._ctrl_P[b] = np.linalg.inv(H_tot + 1e-9 * np.eye(28))

    return np.clip(model._ctrl_mu[:, :25].reshape(B, 5, 5), -5.8, 5.8)
