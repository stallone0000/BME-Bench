"""Control 3: Decoupled contour-only robust Huber solver with static zero clocks (ignores phase & view sharing)."""

EXTENSION_CODE = r'''
class PosteriorEncoder(nn.Module):
    def forward(self, case):
        ed = np.asarray(case["ed"], dtype=np.float64)
        fields = np.asarray(case["fields"], dtype=np.float64)
        bank = np.asarray(case["bank"], dtype=np.float64)
        mean_z = np.asarray(case["mean"], dtype=np.float64)
        scale_z = np.asarray(case["scale"], dtype=np.float64)
        times = np.asarray(case["times"], dtype=np.float64)
        xyz = np.asarray(case["xyz"], dtype=np.float64)

        T = len(times)
        ed_r = ed[:, :N, :]
        disp_obs = xyz - ed_r[None]  # (T, 2, 72, 3)
        drives = sample(bank, times)  # (T, 3)
        F_r = fields[:N, :, :]  # (72, 3, 8)

        # Build linear basis for Z (24 params per chamber) + slice translation pose (3*3=9 per slice)
        # Solve per chamber with simple slice-mean subtraction and Huber IRLS
        cos_t = np.cos(2.0 * np.pi * times)
        sin_t = np.sin(2.0 * np.pi * times)
        pose_basis = np.stack([np.ones(T), cos_t, sin_t], axis=1)  # (T, 3)

        # Parameter vector: 48 for Z + 6*3*3 = 54 for slice translations = 102
        n_p = 48 + 54
        valid = np.isfinite(disp_obs[:, :, :, 0])  # (T, 2, 72)

        # Build design rows for all valid (t, c, v) points (3 rows each)
        t_idx, c_idx, v_idx = np.nonzero(valid)
        n_pts = len(t_idx)
        if n_pts < 20:
            return mean_z.copy(), np.zeros((6, 2), dtype=np.float64)

        s_idx = v_idx // A
        y = disp_obs[t_idx, c_idx, v_idx, :]  # (M, 3)
        # Precompute Z basis: F_r[v, coord, k] * drives[t, p] -> (M, 3, 24)
        F_sub = F_r[v_idx]  # (M, 3, 8)
        D_sub = drives[t_idx]  # (M, 3)
        A_z = np.einsum("mck,mp->mckp", F_sub, D_sub).reshape(n_pts, 3, 24)

        # Prior regularization
        reg_diag = np.zeros(n_p, dtype=np.float64)
        prior_w = 0.05 / np.maximum(scale_z.ravel(), 0.2) ** 2
        reg_diag[:24] = prior_w
        reg_diag[24:48] = prior_w
        reg_diag[48:] = 1e-4

        rhs_prior = np.zeros(n_p, dtype=np.float64)
        rhs_prior[:48] = reg_diag[:48] * mean_z.ravel()

        w = np.ones(n_pts, dtype=np.float64)
        theta = np.zeros(n_p, dtype=np.float64)
        theta[:48] = mean_z.ravel()

        pb_sub = pose_basis[t_idx]  # (M, 3)
        for _ in range(4):
            H = np.diag(reg_diag)
            g = rhs_prior.copy()
            # Assemble efficiently via dense matrix per chamber
            for c in (0, 1):
                m_c = (c_idx == c)
                if not np.any(m_c):
                    continue
                wc = w[m_c]
                Az_c = A_z[m_c].reshape(-1, 24)  # (3*Mc, 24)
                yc = y[m_c].reshape(-1)
                w3 = np.repeat(wc, 3)
                off = c * 24
                H[off:off+24, off:off+24] += (Az_c * w3[:, None]).T @ Az_c
                g[off:off+24] += (Az_c * w3[:, None]).T @ yc
                # Cross terms with slice pose
                sc = s_idx[m_c]
                pbc = pb_sub[m_c]
                for s in range(6):
                    ms = (sc == s)
                    if not np.any(ms):
                        continue
                    ws = wc[ms]
                    pbs = pbc[ms]  # (Ms, 3)
                    Az_s = A_z[m_c][ms]  # (Ms, 3, 24)
                    ys = y[m_c][ms]  # (Ms, 3)
                    G_p = (pbs * ws[:, None]).T @ pbs  # (3, 3)
                    for coord in range(3):
                        poff = 48 + (s * 3 + coord) * 3
                        H[poff:poff+3, poff:poff+3] += G_p
                        g[poff:poff+3] += (pbs * ws[:, None]).T @ ys[:, coord]
                        cross = (Az_s[:, coord, :] * ws[:, None]).T @ pbs  # (24, 3)
                        H[off:off+24, poff:poff+3] += cross
                        H[poff:poff+3, off:off+24] += cross.T
            theta = np.linalg.solve(H, g)
            # Compute residuals
            z_cur = theta[:48].reshape(2, 24)
            pred = np.einsum("mck,mk->mc", A_z, z_cur[c_idx])
            pose_p = theta[48:].reshape(6, 3, 3)
            pred += np.einsum("mk,mck->mc", pb_sub, pose_p[s_idx])
            res_norm = np.linalg.norm(y - pred, axis=-1)
            delta = 1.2
            w = np.where(res_norm <= delta, 1.0, delta / np.maximum(res_norm, 1e-8))

        z_hat = theta[:48].reshape(2, 8, 3)
        clocks_hat = np.zeros((6, 2), dtype=np.float64)
        return z_hat, clocks_hat
'''
